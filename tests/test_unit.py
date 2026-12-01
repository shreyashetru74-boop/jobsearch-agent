import math

import numpy as np
import pytest

from app.embeddings import HashEmbedder
from app.ingest import normalize
from app.search import fts_query, rrf
from app.tools import SearchArgs, ToolContext, execute_tool
from evals.run_evals import score_one


def test_fts_query_is_or_of_safe_tokens():
    assert fts_query("I want to build chatbots, LLM agents!") == "build | chatbots | llm | agents"
    assert fts_query("'); DROP TABLE jobs; --") == "drop | table"
    assert fts_query("the a of") == ""


def test_rrf_prefers_items_ranked_high_in_both_lists():
    fused = rrf([([1, 2, 3], 1.0), ([2, 3, 4], 1.0)])
    assert [i for i, _ in fused][:2] == [2, 3]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_weight_changes_order():
    fused = rrf([([1], 1.0), ([2], 0.5)])
    assert [i for i, _ in fused] == [1, 2]


def test_score_one_known_values():
    m = score_one(["a", "x", "b"], {"a", "b"}, 3)
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert m["recall"] == 1.0 and m["mrr"] == 1.0
    assert m["ndcg"] == pytest.approx(dcg / ideal)
    assert score_one(["x", "y"], {"a"}, 2) == {"recall": 0.0, "ndcg": 0.0, "mrr": 0.0}


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(64)
    a, b = e.embed_query("python backend"), e.embed_query("python backend")
    assert np.allclose(a, b) and np.linalg.norm(a) == pytest.approx(1.0)


def test_normalize_infers_fields_and_rejects_empty():
    j = normalize({"title": "Backend Intern", "description": "x", "location": "Remote (India)"})
    assert j["work_mode"] == "remote" and j["job_type"] == "internship" and j["external_id"].startswith("h-")
    assert normalize({"title": "", "description": "x"}) is None


def test_search_args_validation():
    with pytest.raises(Exception):
        SearchArgs(query="", limit=5)
    with pytest.raises(Exception):
        SearchArgs(query="x", limit=99)
    assert SearchArgs(query="x").limit == 5


def test_execute_tool_reports_bad_input_instead_of_raising():
    ctx = ToolContext(user_id="u" * 8, embedder=None, llm=None)
    assert "error" in execute_tool("search_jobs", {"query": ""}, ctx)
    assert "error" in execute_tool("nope", {}, ctx)
