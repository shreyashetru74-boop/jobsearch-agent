"""User preferences, interactions and the personalization vector."""
from __future__ import annotations

import json

import numpy as np

LIST_FIELDS = ("skills", "target_roles", "locations")
SCALAR_FIELDS = ("work_mode", "experience_level", "notes")


def ensure_user(conn, user_id: str) -> None:
    conn.execute("INSERT INTO users (user_id) VALUES (%s) ON CONFLICT DO NOTHING", [user_id])


def get_preferences(conn, user_id: str) -> dict:
    row = conn.execute("SELECT preferences FROM users WHERE user_id = %s", [user_id]).fetchone()
    return row["preferences"] if row else {}


def preference_text(prefs: dict) -> str:
    bits = []
    if prefs.get("target_roles"):
        bits.append("Looking for roles: " + ", ".join(prefs["target_roles"]))
    if prefs.get("skills"):
        bits.append("Skills: " + ", ".join(prefs["skills"]))
    if prefs.get("experience_level"):
        bits.append("Experience level: " + prefs["experience_level"])
    if prefs.get("work_mode"):
        bits.append("Work mode: " + prefs["work_mode"])
    if prefs.get("locations"):
        bits.append("Locations: " + ", ".join(prefs["locations"]))
    if prefs.get("notes"):
        bits.append(prefs["notes"])
    return ". ".join(bits)


def merge_preferences(conn, embedder, user_id: str, updates: dict) -> dict:
    """Union list fields, overwrite scalar fields, then refresh the stored preference embedding."""
    ensure_user(conn, user_id)
    prefs = dict(get_preferences(conn, user_id))
    for f in LIST_FIELDS:
        new = [str(x).strip() for x in (updates.get(f) or []) if str(x).strip()]
        if new:
            have = prefs.get(f, [])
            prefs[f] = have + [x for x in new if x.lower() not in {h.lower() for h in have}]
    for f in SCALAR_FIELDS:
        if updates.get(f):
            prefs[f] = str(updates[f]).strip()
    text = preference_text(prefs)
    emb = embedder.embed_query(text) if text else None
    conn.execute(
        "UPDATE users SET preferences = %s::jsonb, pref_embedding = %s, updated_at = now() WHERE user_id = %s",
        [json.dumps(prefs), emb, user_id],
    )
    return prefs


def record_interaction(conn, user_id: str, job_id: int, action: str) -> None:
    ensure_user(conn, user_id)
    conn.execute(
        "INSERT INTO interactions (user_id, job_id, action) VALUES (%s, %s, %s)", [user_id, job_id, action]
    )


def _as_np(v) -> np.ndarray:
    """pgvector may hand back a Vector object or an ndarray depending on version; normalise to float32 ndarray."""
    return (v.to_numpy() if hasattr(v, "to_numpy") else np.asarray(v)).astype(np.float32)


def _mean(vectors: list) -> np.ndarray | None:
    return np.mean(np.stack(vectors), axis=0) if vectors else None


def user_vector(conn, user_id: str) -> np.ndarray | None:
    """preference embedding + mean(saved jobs) - 0.5 * mean(dismissed jobs); latest action per job wins."""
    row = conn.execute("SELECT pref_embedding FROM users WHERE user_id = %s", [user_id]).fetchone()
    pref = None if not row or row["pref_embedding"] is None else _as_np(row["pref_embedding"])

    acts = conn.execute(
        """SELECT DISTINCT ON (job_id) job_id, action FROM interactions
           WHERE user_id = %s AND action IN ('save','dismiss')
           ORDER BY job_id, created_at DESC, id DESC""",
        [user_id],
    ).fetchall()
    saved_ids = [a["job_id"] for a in acts if a["action"] == "save"]
    dismissed_ids = [a["job_id"] for a in acts if a["action"] == "dismiss"]

    def embs(ids: list[int]) -> list:
        if not ids:
            return []
        rows = conn.execute("SELECT embedding FROM job_embeddings WHERE job_id = ANY(%s)", [ids]).fetchall()
        return [_as_np(r["embedding"]) for r in rows]

    saved, dismissed = _mean(embs(saved_ids)), _mean(embs(dismissed_ids))
    parts = [(pref, 1.0), (saved, 1.0), (dismissed, -0.5)]
    vec = None
    for v, w in parts:
        if v is not None:
            vec = w * v if vec is None else vec + w * v
    if vec is None:
        return None
    n = np.linalg.norm(vec)
    return None if n == 0 else (vec / n).astype(np.float32)
