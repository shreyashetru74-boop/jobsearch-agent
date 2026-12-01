"""One chat turn: load memory -> let the model call tools -> persist -> return reply + job cards."""
from __future__ import annotations

import json
import logging
import time

from . import db, profile
from .tools import TOOL_SPECS, ToolContext, execute_tool

MAX_STEPS = 5
BUDGET_SECONDS = 90  # stop calling the model after this long and answer with what we have
log = logging.getLogger("uvicorn.error")
HISTORY_MESSAGES = 12

SYSTEM = """You are a career assistant that helps students and early-career people find jobs by conversation.

Rules:
- To suggest jobs, ALWAYS call search_jobs. Never invent jobs, companies or details; only use tool results.
- When the user states durable facts about themselves (skills, target roles, locations, work mode, level), call update_profile.
- If the user likes a job, call save_job; if they reject one, call dismiss_job. Job ids come from search results.
- Refer to jobs by title and company. Keep replies short and concrete: say why each job fits this person.
- If a search returns nothing, say so and suggest how to broaden it. Ask at most one clarifying question.

What you already know about this user (from earlier conversations):
{prefs}
"""


class SessionError(Exception):
    pass


def _load_history(c, session_id: str) -> list[dict]:
    rows = c.execute(
        "SELECT role, content FROM messages WHERE session_id = %s ORDER BY id DESC LIMIT %s",
        [session_id, HISTORY_MESSAGES],
    ).fetchall()
    return [
        {"role": "user", "text": r["content"]} if r["role"] == "user"
        else {"role": "assistant", "text": r["content"], "tool_calls": [], "raw": None}
        for r in reversed(rows)
    ]


def run_turn(user_id: str, session_id: str | None, message: str, llm, embedder) -> dict:
    with db.conn() as c:
        profile.ensure_user(c, user_id)
        if session_id:
            owner = c.execute("SELECT user_id FROM sessions WHERE id = %s", [session_id]).fetchone()
            if not owner or owner["user_id"] != user_id:
                raise SessionError("Unknown session")
        else:
            session_id = str(c.execute("INSERT INTO sessions (user_id) VALUES (%s) RETURNING id", [user_id]).fetchone()["id"])
        history = _load_history(c, session_id)
        prefs = profile.get_preferences(c, user_id)

    system = SYSTEM.format(prefs=json.dumps(prefs) if prefs else "Nothing yet.")
    messages = history + [{"role": "user", "text": message}]
    ctx = ToolContext(user_id=user_id, embedder=embedder, llm=llm)
    trace: list[dict] = []
    reply = ""

    t_start = time.perf_counter()
    for step in range(1, MAX_STEPS + 1):
        if time.perf_counter() - t_start > BUDGET_SECONDS:
            log.warning("chat turn exceeded %ss budget; stopping", BUDGET_SECONDS)
            reply = "That took too long. Please try again, or try a simpler request."
            break
        turn = llm.generate(system, messages, TOOL_SPECS)
        log.info("agent step %d: %s", step, [c["name"] for c in turn.tool_calls] or "final answer")
        if not turn.tool_calls:
            reply = (turn.text or "").strip()
            break
        messages.append({"role": "assistant", "text": turn.text, "tool_calls": turn.tool_calls, "raw": turn.raw})
        results = []
        for call in turn.tool_calls:
            t_tool = time.perf_counter()
            result = execute_tool(call["name"], call["args"], ctx)
            log.info("tool %s %s in %.1fs", call["name"],
                     "ok" if "error" not in result else "ERROR " + str(result["error"])[:200], time.perf_counter() - t_tool)
            trace.append({"tool": call["name"], "args": call["args"], "ok": "error" not in result})
            results.append({"name": call["name"], "result": result})
        messages.append({"role": "tool", "results": results})
    if not reply:
        reply = "I ran into trouble finishing that. Could you try rephrasing?"

    job_ids = [j["id"] for j in ctx.last_jobs]
    with db.conn() as c:
        c.execute("INSERT INTO messages (session_id, role, content) VALUES (%s, 'user', %s)", [session_id, message])
        mid = c.execute(
            "INSERT INTO messages (session_id, role, content, job_ids) VALUES (%s, 'assistant', %s, %s) RETURNING id",
            [session_id, reply, job_ids],
        ).fetchone()["id"]

    cards = [{**j, "description": (j["description"] or "")[:320]} for j in ctx.last_jobs]
    return {"session_id": session_id, "message_id": mid, "reply": reply, "jobs": cards, "tool_trace": trace}
