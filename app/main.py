"""FastAPI app: chat agent, job interactions, feedback, stats and a tiny web UI."""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, profile
from .agent import SessionError, run_turn
from .config import settings
from .embeddings import embedder_label, get_embedder
from .llm import get_llm, llm_label
from .search import fetch_jobs, search

STATIC = Path(__file__).with_name("static")
USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_schema()
    db.get_pool()
    yield
    db.reset_pool()


app = FastAPI(title="Job search agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_hits: dict[str, deque] = defaultdict(deque)


def _check_user(user_id: str) -> str:
    if not USER_ID_RE.match(user_id):
        raise HTTPException(422, "user_id must be 8-64 characters: letters, digits, _ or -")
    return user_id


def _rate_limit(user_id: str) -> None:
    """Protects your Gemini quota when the link is public. In-memory, so it resets on restart."""
    limit, now = settings().rate_limit_per_hour, time.time()
    q = _hits[user_id]
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, f"Limit of {limit} messages per hour reached. Please try again later.")
    q.append(now)


class ChatIn(BaseModel):
    user_id: str
    session_id: str | None = None
    message: str = Field(min_length=1, max_length=1000)


class InteractIn(BaseModel):
    user_id: str
    job_id: int
    action: str = Field(pattern="^(view|save|dismiss)$")


class FeedbackIn(BaseModel):
    user_id: str
    message_id: int
    rating: int = Field(ge=-1, le=1)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    with db.conn() as c:
        jobs = c.execute("SELECT count(*) AS n FROM jobs WHERE is_active").fetchone()["n"]
        embedded = c.execute("SELECT count(*) AS n FROM job_embeddings").fetchone()["n"]
    return {"ok": True, "jobs": jobs, "embedded": embedded, "llm": llm_label(), "embeddings": embedder_label()}


@app.post("/api/chat")
def chat(body: ChatIn):
    _check_user(body.user_id)
    _rate_limit(body.user_id)
    try:
        return run_turn(body.user_id, body.session_id, body.message.strip(), get_llm(), get_embedder())
    except SessionError:
        raise HTTPException(404, "Unknown session")
    except RuntimeError as e:
        raise HTTPException(502, f"Model unavailable: {e}")


@app.post("/api/interact")
def interact(body: InteractIn):
    _check_user(body.user_id)
    with db.conn() as c:
        if body.job_id not in fetch_jobs(c, [body.job_id]):
            raise HTTPException(404, "Unknown job")
        profile.record_interaction(c, body.user_id, body.job_id, body.action)
    return {"ok": True}


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    _check_user(body.user_id)
    with db.conn() as c:
        owner = c.execute(
            """SELECT s.user_id FROM messages m JOIN sessions s ON s.id = m.session_id
               WHERE m.id = %s AND m.role = 'assistant'""",
            [body.message_id],
        ).fetchone()
        if not owner or owner["user_id"] != body.user_id:
            raise HTTPException(404, "Unknown message")
        if body.rating == 0:
            c.execute("DELETE FROM feedback WHERE message_id = %s AND user_id = %s", [body.message_id, body.user_id])
        else:
            c.execute(
                """INSERT INTO feedback (message_id, user_id, rating) VALUES (%s, %s, %s)
                   ON CONFLICT (message_id, user_id) DO UPDATE SET rating = EXCLUDED.rating, created_at = now()""",
                [body.message_id, body.user_id, body.rating],
            )
    return {"ok": True}


@app.get("/api/profile")
def get_profile(user_id: str):
    _check_user(user_id)
    with db.conn() as c:
        return {"preferences": profile.get_preferences(c, user_id)}


@app.get("/api/search")
def api_search(q: str = Query(min_length=1, max_length=300), method: str = "hybrid", k: int = Query(10, ge=1, le=25)):
    """Direct retrieval endpoint (no LLM, no personalisation). Handy for debugging and demos."""
    if method not in ("fts", "vector", "hybrid"):
        raise HTTPException(422, "method must be fts, vector or hybrid")
    with db.conn() as c:
        rows = search(c, get_embedder(), get_llm(), q, method=method, k=k)
    return {"method": method, "results": [{**r, "description": r["description"][:200]} for r in rows]}


@app.get("/api/stats")
def stats():
    """Real usage numbers for your README/resume. Counts only people who actually sent a message."""
    with db.conn() as c:
        one = lambda sql: c.execute(sql).fetchone()["n"]
        up = one("SELECT count(*) AS n FROM feedback WHERE rating = 1")
        down = one("SELECT count(*) AS n FROM feedback WHERE rating = -1")
        return {
            "users_who_chatted": one("SELECT count(DISTINCT s.user_id) AS n FROM sessions s JOIN messages m ON m.session_id = s.id"),
            "sessions": one("SELECT count(*) AS n FROM sessions"),
            "user_messages": one("SELECT count(*) AS n FROM messages WHERE role = 'user'"),
            "saves": one("SELECT count(*) AS n FROM interactions WHERE action = 'save'"),
            "dismissals": one("SELECT count(*) AS n FROM interactions WHERE action = 'dismiss'"),
            "feedback_up": up,
            "feedback_down": down,
            "pct_useful": round(100 * up / (up + down), 1) if up + down else None,
        }
