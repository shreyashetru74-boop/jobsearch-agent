"""Build a labelled query set by pooling: for each query you judge the union of what each retriever returns.

  1. Put one query per line in evals/my_queries.txt (30-40 realistic requests).
  2. python -m evals.label --queries-file evals/my_queries.txt
  3. For each query, type the numbers of the results that genuinely fit, e.g.  1,4,7   (blank = none, s = skip)

Results from all three retrievers are shuffled together so you do not know which method found what.
Pooling can miss relevant jobs nobody retrieved, so scores are slightly optimistic for all methods alike; say so in the README.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

from app import db
from app.config import settings
from app.embeddings import get_embedder
from app.llm import get_llm
from app.search import search


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries-file", required=True)
    ap.add_argument("--out", default="evals/queries.json")
    ap.add_argument("--depth", type=int, default=15, help="top-N per retriever to pool")
    ap.add_argument("--allow-fake", action="store_true")
    args = ap.parse_args()

    if settings().embed_provider == "hash" and not args.allow_fake:
        print("Label with real embeddings (set GEMINI_API_KEY) so the pool includes true semantic matches.", file=sys.stderr)
        return 2

    done = json.load(open(args.out)) if os.path.exists(args.out) else []
    done_q = {d["query"] for d in done}
    queries = [l.strip() for l in open(args.queries_file) if l.strip() and l.strip() not in done_q]
    embedder, llm, rng = get_embedder(), get_llm(), random.Random(13)

    with db.conn() as c:
        for qi, q in enumerate(queries, start=1):
            pool: dict[str, dict] = {}
            for method in ("fts", "vector", "hybrid"):
                for r in search(c, embedder, llm, q, method=method, k=args.depth):
                    pool.setdefault(r["external_id"], r)
            items = list(pool.values())
            rng.shuffle(items)
            print(f"\n[{qi}/{len(queries)}] QUERY: {q}\n")
            for n, j in enumerate(items, start=1):
                print(f"{n:2d}. {j['title']} @ {j['company']} ({j['location']})\n    skills: {j['skills']}\n    {j['description'][:180]}")
            ans = input("\nRelevant numbers (comma separated, blank = none, s = skip): ").strip().lower()
            if ans == "s":
                continue
            picks = {int(x) for x in ans.replace(" ", "").split(",") if x.isdigit() and 1 <= int(x) <= len(items)}
            relevant = [items[i - 1]["external_id"] for i in sorted(picks)]
            if not relevant:
                print("  (no relevant results; query not saved, it cannot be scored)")
                continue
            done.append({"query": q, "relevant": relevant})
            json.dump(done, open(args.out, "w"), indent=2)
            print(f"  saved {len(relevant)} relevant ({len(done)} queries total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
