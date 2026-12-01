Eval run 2026-11-30: 12 labelled queries, 60 active jobs, embeddings `gemini:gemini-embedding-001`, LLM `gemini:gemini-3.5-flash-lite`.

| Method | Recall@10 | nDCG@10 | MRR@10 | Avg latency (ms) |
|---|---|---|---|---|
| FTS (Postgres full-text) | 0.833 | 0.807 | 0.944 | 181 |
| Vector (pgvector) | 1.000 | 0.998 | 1.000 | 756 |
| Hybrid (RRF) | 0.917 | 0.932 | 1.000 | 1167 |
| Hybrid + LLM re-rank | 0.986 | 0.991 | 1.000 | 3398 |
