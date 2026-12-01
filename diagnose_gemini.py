"""Finds which step of a chat request is slow or failing.   Run:  python diagnose_gemini.py
(from the project folder, virtual environment active, .env filled in). Takes under a minute."""
import os
import time

GOOGLE_KEY_IN_OS_ENV = "GOOGLE_API_KEY" in os.environ  # checked before the app removes it

from app import db  # noqa: E402
from app.config import settings  # noqa: E402
from app.embeddings import embedder_label, get_embedder  # noqa: E402
from app.llm import get_llm, llm_label  # noqa: E402
from app.search import fts_search, search, vector_search  # noqa: E402
from app.tools import TOOL_SPECS  # noqa: E402

s = settings()
print(f"LLM: {llm_label()}   Embeddings: {embedder_label()}   timeout per Gemini request: {s.gemini_timeout:.0f}s")
if GOOGLE_KEY_IN_OS_ENV:
    print("NOTE: GOOGLE_API_KEY is set in your Windows environment. The app now ignores it, but remove it to be safe.")
if s.llm_provider != "gemini" or s.embed_provider != "gemini":
    raise SystemExit("Fake providers are active: check GEMINI_API_KEY in .env (and that it is saved).")

llm, emb = get_llm(), get_embedder()
results = {}


def step(name, fn):
    t0 = time.perf_counter()
    try:
        out = fn()
        print(f"PASS  {name:34s} {time.perf_counter() - t0:5.1f}s   {out if isinstance(out, str) else ''}")
        results[name] = True
        return out
    except Exception as e:
        print(f"FAIL  {name:34s} {time.perf_counter() - t0:5.1f}s   {type(e).__name__}: {str(e)[:500]}")
        results[name] = False
        return None


def db_counts():
    with db.conn() as c:
        j = c.execute("SELECT count(*) AS n FROM jobs WHERE is_active").fetchone()["n"]
        e = c.execute("SELECT count(*) AS n FROM job_embeddings").fetchone()["n"]
    return f"{j} active jobs, {e} embedded"


qvec = step("1. Database reachable", db_counts)
vec = step("2. Embed a query (Gemini)", lambda: (emb.embed_query("python backend internship"), "ok")[1])
qv = emb.embed_query("python backend internship") if results.get("2. Embed a query (Gemini)") else None


def retrieval():
    with db.conn() as c:
        a = len(fts_search(c, "python backend internship", 10))
        b = len(vector_search(c, qv, 10)) if qv is not None else -1
    return f"fts hits={a}, vector hits={b}"


step("3. Database search (FTS + vector)", retrieval)
step("4. Gemini plain text", lambda: llm.generate("Reply with one word.", [{"role": "user", "text": "Say OK"}], []).text or "(empty)")

system = "You are a job assistant. Use tools to search jobs and remember the user's profile."
user_msg = {"role": "user", "text": "I know Python and FastAPI and want a backend internship"}
turn = step("5. Gemini with tools (asks for tools?)", lambda: llm.generate(system, [user_msg], TOOL_SPECS))
if turn is not None:
    print("      model asked for:", [c["name"] for c in turn.tool_calls] or "(no tool call, plain text)")


def round_trip():
    msgs = [user_msg, {"role": "assistant", "text": turn.text, "tool_calls": turn.tool_calls, "raw": turn.raw}]
    with db.conn() as c:
        jobs = search(c, emb, llm, "python backend internship", method="hybrid", k=3)
    fake = []
    for call in turn.tool_calls:
        if call["name"] == "search_jobs":
            fake.append({"name": call["name"], "result": {"jobs": [{"id": j["id"], "title": j["title"], "company": j["company"]} for j in jobs]}})
        else:
            fake.append({"name": call["name"], "result": {"ok": True}})
    msgs.append({"role": "tool", "results": fake})
    out = llm.generate(system, msgs, TOOL_SPECS)
    return (out.text or f"(tool calls again: {[c['name'] for c in out.tool_calls]})")[:160].replace("\n", " ")


if turn is not None and turn.tool_calls:
    step("6. Tool results back to Gemini", round_trip)


def rerank():
    with db.conn() as c:
        jobs = search(c, emb, llm, "python backend internship", method="hybrid", k=5)
    order = llm.rerank("python backend internship", jobs)
    if not getattr(llm, "last_rerank_ok", True):
        raise RuntimeError("re-rank call failed and the original order was used (see the warning lines above)")
    return f"order {order}"


step("7. LLM re-rank (JSON mode)", rerank)

bad = [k for k, ok in results.items() if not ok]
print("\nAll steps passed. If chat still hangs, send me the uvicorn terminal output." if not bad else f"\nFailed: {', '.join(bad)}. Send me the FAIL lines above.")
