# Shortlist: a conversational job-search agent

A chat agent that finds jobs by meaning, remembers what you tell it, and learns from what you save or dismiss.
Built to mirror the problem space of an AI career product: LLM agents with tools, hybrid retrieval over a changing
jobs index, personalisation, and measured quality.

## What is in it

| Piece | How |
|---|---|
| Agent | Gemini function calling, 5 tools (`search_jobs`, `get_job`, `save_job`, `dismiss_job`, `update_profile`), arguments validated with Pydantic, tool errors returned to the model instead of crashing the loop |
| Memory | Messages, sessions and user preferences live in Postgres. Preferences persist across sessions and are injected into the system prompt |
| Retrieval | Postgres full-text (FTS) + pgvector cosine search, fused with Reciprocal Rank Fusion, optional LLM re-rank of the top 20 |
| Personalisation | A user vector = preference embedding + mean(saved jobs) - 0.5 x mean(dismissed jobs), used as a third ranked list in the fusion |
| Changing index | `app.ingest` upserts by `external_id`, re-embeds only changed postings, and can deactivate postings missing from a new feed |
| Evals | `evals/run_evals.py` reports Recall@10, nDCG@10, MRR@10 and latency for FTS vs vector vs hybrid vs hybrid+re-rank; `evals/label.py` builds the labelled set by pooling |
| Ops | Dockerfile, `render.yaml`, health check, per-user rate limit, `/api/stats` with real usage numbers |

Note on naming: the lexical retriever is **Postgres full-text search** (`ts_rank_cd`), not BM25. Label it FTS in anything you publish.

```
browser ──> FastAPI ──> agent loop ──> Gemini (tools, re-rank)
                │            │
                │            └─> search_jobs ──> FTS ┐
                │                                    ├─ RRF (+ user vector) ──> top-k
                └─> Postgres + pgvector <── vector ──┘
                    jobs, job_embeddings, users, sessions, messages, interactions, feedback
```

## Setup (about 15 minutes)

You need Python 3.11+ (tested on 3.12), a Gemini API key and a Postgres with pgvector.

1. **Database (Neon).** Create a free project at neon.tech and copy the connection string (keep `sslmode=require`).
   Neon free computes suspend when idle and wake on the next query, so the first request after a pause is slower.
   Supabase also works, but its free projects pause after a week of inactivity until you resume them manually,
   which is bad for a demo link on a resume. Check each provider's current free-tier limits yourself.
2. **Gemini key** from https://aistudio.google.com/apikey.
3. ```bash
   python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env                                   # then fill in DATABASE_URL and GEMINI_API_KEY
   ```
4. **Load jobs.** Smoke-test with the bundled synthetic file first, with a handful of rows to keep API usage tiny:
   ```bash
   python -m app.ingest --csv data/sample_jobs.csv --limit 10
   ```
   Then load a real dataset (for example a jobs CSV from Kaggle). Map its columns to ours:
   ```bash
   python -m app.ingest --csv jobs.csv --limit 500 \
     --map title="Job Title" company="Company" location="Location" description="Job Description" skills="Skills" url="Job Url"
   ```
   Only `title` and `description` are required. **On the Gemini free tier, keep it to a few hundred postings:**
   embeddings are capped per day (about 1,000 at the time of writing; check your AI Studio rate-limit page, and note
   that every embedded job text appears to count), and you also need budget for labelling, evals and chat. Ingest
   pauses 30 s between batches of 50 to respect the per-minute limit (`--pause` changes it). Re-running resumes with
   only the postings that are not embedded yet, so you can load more on later days. Storage is not the constraint:
   a 768-dimension vector is about 3 KB. Re-run with `--deactivate-missing` to simulate a feed where old postings disappear.
5. **Run.** `uvicorn app.main:app --reload` then open http://localhost:8000.
   `GET /health` shows the job count and which providers are active (it must say `gemini`, not `fake`/`hash`).

No Neon yet? `docker compose up --build` starts a local pgvector Postgres plus the app.

## Free-tier quotas (check your own dashboard, they change)

Limits are per model. With `gemini-3.5-flash-lite` at 15 requests/min and 500/day, a chat turn costs about 3 to 4 LLM
calls (tool call, re-rank, final reply, sometimes a second tool step) and 1 to 2 embedding calls, so roughly 125 to 165
turns a day. `gemini-3.8-flash` had only 20 requests/day on the same dashboard, which is why it is suitable only as an
optional fallback (`GEMINI_FALLBACK_MODEL`). Set `RERANK=0` to cut one LLM call per turn while testing. 429 errors are
not retried (that only burns quota); the app tries the fallback model if you set one, otherwise it tells you the limit was hit.
`GEMINI_THINKING_LEVEL` (default `medium`) keeps the agent from stopping early on multi-step tool use.

## Real evaluation (do this before putting numbers anywhere)

1. Write 30-40 realistic requests, one per line, in `evals/my_queries.txt` (vary them: skills, vague intent, locations).
2. Label them by pooling (needs the real Gemini embedder):
   ```bash
   python -m evals.label --queries-file evals/my_queries.txt
   ```
   You see the shuffled union of what FTS, vector and hybrid return and type the numbers that genuinely fit.
   Queries with no relevant result are not saved.
3. Run the comparison:
   ```bash
   python -m evals.run_evals --queries evals/queries.json
   ```
   It makes about 3 embedding calls and 1 LLM call per query and paces the re-ranking (~4.5 s per query) to stay
   under 15 requests/min, so 40 queries take a few minutes. This writes `evals/results.md`. Paste that table into this README, whichever method wins. It refuses to run with
   fake embeddings. `--per-query` shows where each method fails, which is the good interview material.

Be upfront about the limits: pooling can miss relevant jobs nobody retrieved, 30-40 queries is a small sample, and you
labelled them yourself. `evals/queries.sample.json` belongs to the synthetic sample data and only exists to test the harness.

## Getting real users

Share the deployed link with 15-30 people. Each assistant reply has Helpful / Not helpful buttons and each job has
Save / Not for me. `GET /api/stats` returns users who chatted, sessions, saves, dismissals and the feedback ratio.
Report only what that endpoint says. The rate limit (`RATE_LIMIT_PER_HOUR`, default 40 per user) protects your Gemini quota.

## Deploy on Render

Push to GitHub, create a Web Service from the repo (Docker runtime, `render.yaml` is included), and set `DATABASE_URL`
and `GEMINI_API_KEY` as environment variables. Render's free web services may sleep when idle, so the first load can be slow:
say so in the README. Run ingestion from your own machine against the same Neon database.

## Tests

```bash
export TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/jobs_test   # a throwaway pgvector database
pytest -q
```
Unit tests need nothing. Integration tests **wipe** `TEST_DATABASE_URL` and refuse to run if it equals `DATABASE_URL`.
Tests use the fake LLM and hash embeddings, so they check the plumbing (SQL, fusion, personalisation, API, memory),
not model quality.

## What was and was not verified

Verified before this was packaged, on Postgres 16 with pgvector 0.6.0: schema creation, idempotent ingest and re-embedding of
changed rows only, FTS/vector/hybrid search with filters, personalisation, the agent loop with a stand-in LLM, all API
endpoints, rate limiting, the eval harness and labelling tool, server start-up, and construction of the Gemini SDK objects
(tool declarations, message conversion, embed config) without making calls.

**Not verified** (needs your keys or accounts): real Gemini calls (embeddings, the tool-calling loop, the re-rank JSON mode),
Neon connectivity and cold starts, the Docker build, the Render deploy, the Remotive feed in `--source remotive`, and the UI in a
browser (it was only confirmed to be served). Expect to fix small things on first run. Likely ones:
- **A model name is retired or renamed** (404 from Gemini): set `GEMINI_MODEL` / `GEMINI_EMBED_MODEL` in `.env`.
- **429 rate limits** during large ingests: the embedder retries with backoff, but use `--limit` and run in batches.
- **Changing `EMBED_DIM` later** means recreating the embedding tables, because the vector column size is fixed at creation.

## Resume bullets, once you have real numbers

> Built a conversational job-search agent (Gemini tool calling, FastAPI, Postgres + pgvector) with hybrid retrieval
> (full-text + embeddings, rank fusion) over **[N]** postings; on **[Q]** hand-labelled queries, hybrid reached
> nDCG@10 of **[X]** vs **[Y]** for full-text alone.

> Designed the schema for jobs, embeddings, sessions and user interactions; the agent persists context and preferences
> and personalises ranking from saves and dismissals. Dockerised and deployed on Render; **[N]** users, **[X]%** of rated replies helpful.

Fill the brackets from `evals/results.md` and `/api/stats`. If hybrid does not beat the baselines, say what you found instead.

## Layout

```
app/        main.py (API) agent.py tools.py search.py profile.py llm.py embeddings.py ingest.py db.py schema.sql static/index.html
evals/      run_evals.py label.py queries.sample.json
data/       sample_jobs.csv (synthetic; regenerate with scripts/make_sample_data.py)
tests/      unit + integration
```
