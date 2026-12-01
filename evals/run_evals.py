"""Compare FTS vs vector vs hybrid vs hybrid+LLM re-rank on a labelled query set.

  python -m evals.run_evals --queries evals/queries.json

Query file format: [{"query": "...", "relevant": ["external_id", ...], "filters": {"work_mode": "remote"}}, ...]
Build your own with `python -m evals.label` (see README). Results are written to evals/results.md.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import time

from app import db
from app.config import settings
from app.embeddings import embedder_label, get_embedder
from app.llm import get_llm, llm_label
from app.search import search

METHODS = [
    ("FTS (Postgres full-text)", {"method": "fts"}),
    ("Vector (pgvector)", {"method": "vector"}),
    ("Hybrid (RRF)", {"method": "hybrid"}),
    ("Hybrid + LLM re-rank", {"method": "hybrid", "rerank": True}),
]


def score_one(ranked: list[str], relevant: set[str], k: int) -> dict:
    hits = [1 if e in relevant else 0 for e in ranked[:k]]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    first = next((i for i, h in enumerate(hits, start=1) if h), None)
    return {
        "recall": sum(hits) / len(relevant) if relevant else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
        "mrr": 1 / first if first else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="evals/queries.json")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="evals/results.md")
    ap.add_argument("--per-query", action="store_true")
    ap.add_argument("--rerank-delay", type=float, help="seconds to wait after each re-ranked query (default 4.5 with Gemini; the free tier allows ~15 requests/min)")
    ap.add_argument("--allow-fake", action="store_true", help="smoke-test the harness with hash embeddings / fake LLM")
    args = ap.parse_args()

    s = settings()
    fake_embed, fake_llm = s.embed_provider == "hash", s.llm_provider == "fake"
    if fake_embed and not args.allow_fake:
        print("Refusing to run: EMBED_PROVIDER is 'hash' (fake embeddings). Set GEMINI_API_KEY, or pass --allow-fake "
              "to test the harness only. Never publish numbers from fake embeddings.", file=sys.stderr)
        return 2

    queries = json.load(open(args.queries))
    delay = args.rerank_delay if args.rerank_delay is not None else (4.5 if not fake_llm else 0.0)
    print(f"This run makes about {len(queries) * 3} embedding calls and {len(queries)} LLM re-rank calls "
          f"(re-rank pacing: {delay}s per query).", file=sys.stderr)
    embedder, llm = get_embedder(), get_llm()
    with db.conn() as c:
        known = {r["external_id"] for r in c.execute("SELECT external_id FROM jobs WHERE is_active").fetchall()}
        n_jobs = len(known)
        missing = {e for q in queries for e in q["relevant"]} - known
        if missing:
            print(f"WARNING: {len(missing)} labelled ids are not in the index (e.g. {sorted(missing)[:3]})", file=sys.stderr)

        table = []
        for name, kw in METHODS:
            if kw.get("rerank") and fake_llm and not args.allow_fake:
                print(f"skipping '{name}': LLM_PROVIDER is fake", file=sys.stderr)
                continue
            agg = {"recall": [], "ndcg": [], "mrr": []}
            lat = []
            for q in queries:
                t0 = time.perf_counter()
                rows = search(c, embedder, llm, q["query"], k=args.k, filters=q.get("filters"), **kw)
                lat.append((time.perf_counter() - t0) * 1000)
                if kw.get("rerank") and delay:
                    time.sleep(delay)
                m = score_one([r["external_id"] for r in rows], set(q["relevant"]), args.k)
                for key, v in m.items():
                    agg[key].append(v)
                if args.per_query:
                    print(f"{name:28s} ndcg={m['ndcg']:.2f} recall={m['recall']:.2f}  {q['query'][:60]}")
            mean = lambda xs: sum(xs) / len(xs)
            table.append((name, mean(agg["recall"]), mean(agg["ndcg"]), mean(agg["mrr"]), mean(lat)))

    k = args.k
    lines = [
        f"| Method | Recall@{k} | nDCG@{k} | MRR@{k} | Avg latency (ms) |",
        "|---|---|---|---|---|",
        *[f"| {n} | {r:.3f} | {d:.3f} | {m:.3f} | {l:.0f} |" for n, r, d, m, l in table],
    ]
    header = [
        f"Eval run {datetime.date.today()}: {len(queries)} labelled queries, {n_jobs} active jobs, "
        f"embeddings `{embedder_label()}`, LLM `{llm_label()}`.",
    ]
    if fake_embed or fake_llm:
        header.append("**SMOKE TEST ONLY: fake embeddings/LLM were used. These numbers mean nothing.**")
    out = "\n\n".join(["\n".join(header), "\n".join(lines)]) + "\n"
    open(args.out, "w").write(out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
