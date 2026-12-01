"""Agent tools: schemas the model sees + the executor that validates arguments and runs them."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from . import db, profile
from .config import settings
from .search import fetch_jobs, search

log = logging.getLogger("uvicorn.error")

TOOL_SPECS = [
    {
        "name": "search_jobs",
        "description": (
            "Search the live jobs index by meaning and keywords. Call this whenever the user wants job "
            "suggestions. Results are personalised to the user's saved preferences and past saves/dismissals."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What the user wants, in natural language"},
                "location": {"type": "string", "description": "City or region filter, only if the user asked for one"},
                "work_mode": {"type": "string", "enum": ["remote", "hybrid", "onsite"]},
                "job_type": {"type": "string", "description": "e.g. internship or full-time, only if requested"},
                "limit": {"type": "integer", "description": "Number of results, 1-10 (default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_job",
        "description": "Get the full details of one job by its id (from a previous search).",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}}, "required": ["job_id"]},
    },
    {
        "name": "save_job",
        "description": "Save a job the user said they like or want to keep.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}}, "required": ["job_id"]},
    },
    {
        "name": "dismiss_job",
        "description": "Mark a job as not interesting when the user rejects it, so similar jobs rank lower.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}}, "required": ["job_id"]},
    },
    {
        "name": "update_profile",
        "description": (
            "Remember durable facts the user states about what they want (skills, target roles, locations, "
            "work mode, experience level). Call it when the user shares such facts, even in passing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skills": {"type": "array", "items": {"type": "string"}},
                "target_roles": {"type": "array", "items": {"type": "string"}},
                "locations": {"type": "array", "items": {"type": "string"}},
                "work_mode": {"type": "string", "enum": ["remote", "hybrid", "onsite"]},
                "experience_level": {"type": "string", "description": "e.g. student, fresher, 2 years"},
                "notes": {"type": "string", "description": "Other stable preferences, one short sentence"},
            },
        },
    },
]


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    location: str | None = None
    work_mode: Literal["remote", "hybrid", "onsite"] | None = None
    job_type: str | None = None
    limit: int = Field(5, ge=1, le=10)


class JobIdArgs(BaseModel):
    job_id: int


class ProfileArgs(BaseModel):
    skills: list[str] = []
    target_roles: list[str] = []
    locations: list[str] = []
    work_mode: Literal["remote", "hybrid", "onsite"] | None = None
    experience_level: str | None = None
    notes: str | None = None


@dataclass
class ToolContext:
    user_id: str
    embedder: object
    llm: object
    last_jobs: list[dict] = field(default_factory=list)  # full rows from the latest search, for UI cards


def _compact(j: dict) -> dict:
    return {
        "id": j["id"], "title": j["title"], "company": j["company"], "location": j["location"],
        "work_mode": j["work_mode"], "job_type": j["job_type"], "skills": j["skills"],
        "summary": (j["description"] or "")[:240], "url": j["url"],
    }


def execute_tool(name: str, args: dict, ctx: ToolContext) -> dict:
    """Always returns a JSON-serialisable dict; validation or runtime problems come back as {'error': ...}."""
    try:
        if name == "search_jobs":
            a = SearchArgs(**args)
            filters = {"location": a.location, "work_mode": a.work_mode, "job_type": a.job_type}
            with db.conn() as c:
                uvec = profile.user_vector(c, ctx.user_id)
                rows = search(
                    c, ctx.embedder, ctx.llm, a.query, method="hybrid", filters=filters,
                    k=a.limit, user_vec=uvec, rerank=settings().rerank,
                )
            ctx.last_jobs = rows
            if not rows:
                return {"jobs": [], "note": "No matches. Suggest broader wording or dropping filters."}
            return {"jobs": [_compact(r) for r in rows], "personalised": uvec is not None}

        if name in ("get_job", "save_job", "dismiss_job"):
            a = JobIdArgs(**args)
            with db.conn() as c:
                job = fetch_jobs(c, [a.job_id]).get(a.job_id)
                if not job:
                    return {"error": f"No job with id {a.job_id}"}
                action = {"get_job": "view", "save_job": "save", "dismiss_job": "dismiss"}[name]
                profile.record_interaction(c, ctx.user_id, a.job_id, action)
            if name == "get_job":
                return {**_compact(job), "description": (job["description"] or "")[:1500]}
            return {"ok": True, "job_id": a.job_id, "action": action}

        if name == "update_profile":
            a = ProfileArgs(**args)
            with db.conn() as c:
                prefs = profile.merge_preferences(c, ctx.embedder, ctx.user_id, a.model_dump())
            return {"ok": True, "preferences": prefs}

        return {"error": f"Unknown tool {name}"}
    except ValidationError as e:
        return {"error": f"Invalid arguments: {e.errors()[0]['msg']}"}
    except Exception as e:  # keep the agent loop alive; the model can explain or retry
        log.warning("tool %s crashed: %s: %s", name, type(e).__name__, str(e)[:300])
        return {"error": f"{type(e).__name__}: {e}"}
