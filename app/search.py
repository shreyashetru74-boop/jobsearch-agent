"""Retrieval: Postgres full-text (FTS), pgvector similarity, reciprocal rank fusion, optional LLM re-rank."""
from __future__ import annotations

import re
import time

import numpy as np

POOL = 50          # candidates pulled from each retriever before fusion
RERANK_TOP = 20    # how many fused candidates the LLM re-ranks
RRF_K = 60

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "have", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "that", "the", "to", "want", "with", "looking", "job", "jobs",
    "role", "roles", "find", "show", "can", "you", "please", "some", "any", "work", "working",
}

JOB_COLS = (
    "j.id, j.external_id, j.title, j.company, j.location, j.work_mode, j.job_type, "
    "j.skills, j.description, j.url"
)


def fts_query(q: str) -> str:
    """Natural language -> an OR tsquery built only from [a-z0-9] tokens (safe to pass to to_tsquery)."""
    seen: list[str] = []
    for t in re.findall(r"[a-z0-9]+", q.lower()):
        if len(t) > 1 and t not in STOPWORDS and t not in seen:
            seen.append(t)
    return " | ".join(seen)


def _like(s: str) -> str:
    return "%" + s.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"


def _where(filters: dict | None) -> tuple[str, list]:
    f = filters or {}
    clauses, params = ["j.is_active"], []
    if f.get("location"):
        clauses.append("j.location ILIKE %s")
        params.append(_like(f["location"]))
    if f.get("work_mode"):
        clauses.append("j.work_mode = %s")
        params.append(f["work_mode"])
    if f.get("job_type"):
        clauses.append("j.job_type ILIKE %s")  # "intern" matches "internship"
        params.append(_like(f["job_type"]))
    return " AND ".join(clauses), params


def fts_search(conn, query: str, k: int = POOL, filters: dict | None = None) -> list[tuple[int, float]]:
    tsq = fts_query(query)
    if not tsq:
        return []
    where, params = _where(filters)
    sql = f"""
        SELECT j.id, ts_rank_cd(j.tsv, q) AS score
        FROM jobs j, to_tsquery('english', %s) q
        WHERE j.tsv @@ q AND {where}
        ORDER BY score DESC, j.id
        LIMIT %s"""
    rows = conn.execute(sql, [tsq, *params, k]).fetchall()
    return [(r["id"], float(r["score"])) for r in rows]


def vector_search(conn, vec, k: int = POOL, filters: dict | None = None) -> list[tuple[int, float]]:
    where, params = _where(filters)
    v = np.asarray(vec, dtype=np.float32)
    sql = f"""
        SELECT j.id, 1 - (e.embedding <=> %s) AS score
        FROM job_embeddings e JOIN jobs j ON j.id = e.job_id
        WHERE {where}
        ORDER BY e.embedding <=> %s
        LIMIT %s"""
    rows = conn.execute(sql, [v, *params, v, k]).fetchall()
    return [(r["id"], float(r["score"])) for r in rows]


def rrf(ranked_lists: list[tuple[list[int], float]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. ranked_lists = [(ids_best_first, weight), ...]."""
    scores: dict[int, float] = {}
    for ids, weight in ranked_lists:
        for rank, i in enumerate(ids, start=1):
            scores[i] = scores.get(i, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def fetch_jobs(conn, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    rows = conn.execute(f"SELECT {JOB_COLS} FROM jobs j WHERE j.id = ANY(%s)", [ids]).fetchall()
    return {r["id"]: r for r in rows}


def search(
    conn,
    embedder,
    llm,
    query: str,
    *,
    method: str = "hybrid",
    filters: dict | None = None,
    k: int = 10,
    user_vec=None,
    rerank: bool = False,
) -> list[dict]:
    """method: 'fts' | 'vector' | 'hybrid'. user_vec adds a personalization list to the fusion."""
    if method == "fts":
        ranked = [i for i, _ in fts_search(conn, query, POOL, filters)]
    elif method == "vector":
        ranked = [i for i, _ in vector_search(conn, embedder.embed_query(query), POOL, filters)]
    elif method == "hybrid":
        lists = [
            ([i for i, _ in fts_search(conn, query, POOL, filters)], 1.0),
            ([i for i, _ in vector_search(conn, embedder.embed_query(query), POOL, filters)], 1.0),
        ]
        if user_vec is not None:
            lists.append(([i for i, _ in vector_search(conn, user_vec, POOL, filters)], 0.5))
        ranked = [i for i, _ in rrf(lists)]
        if rerank and ranked:
            top = ranked[:RERANK_TOP]
            rows = fetch_jobs(conn, top)
            reordered = llm.rerank(query, [rows[i] for i in top if i in rows])
            ranked = reordered + ranked[RERANK_TOP:]
    else:
        raise ValueError(f"unknown method {method!r}")

    ranked = ranked[:k]
    rows = fetch_jobs(conn, ranked)
    return [{**rows[i], "rank": n} for n, i in enumerate(ranked, start=1) if i in rows]


def timed_search(*args, **kwargs) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    out = search(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000
