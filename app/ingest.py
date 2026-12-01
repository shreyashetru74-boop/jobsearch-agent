"""Load jobs into Postgres and embed whatever is new or changed.

  python -m app.ingest --csv data/sample_jobs.csv
  python -m app.ingest --csv my_jobs.csv --map title="Job Title" company="Company Name" description="Job Description"
  python -m app.ingest --csv my_jobs.csv --deactivate-missing     # postings absent from the file stop appearing
  python -m app.ingest --source remotive                           # optional live feed (see README)

Re-running is safe: rows are upserted by external_id and only changed postings are re-embedded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import re
import sys
import time

from . import db
from .config import settings
from .embeddings import embedder_label, get_embedder, job_text

FIELDS = ["external_id", "title", "company", "location", "work_mode", "job_type", "skills", "description", "url"]


def _clean(s: object) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def normalize(raw: dict) -> dict | None:
    job = {f: _clean(raw.get(f)) for f in FIELDS}
    if not job["title"] or not job["description"]:
        return None
    blob = f"{job['title']} {job['location']}".lower()
    mode = job["work_mode"].lower()
    if mode not in ("onsite", "remote", "hybrid"):
        mode = "remote" if "remote" in blob else "hybrid" if "hybrid" in blob else "onsite"
    job["work_mode"] = mode
    jt = job["job_type"].lower()
    job["job_type"] = "internship" if "intern" in job["title"].lower() else (jt or "full-time")
    if not job["external_id"]:
        job["external_id"] = "h-" + hashlib.sha1(
            f"{job['title']}|{job['company']}|{job['location']}|{job['url']}".encode()
        ).hexdigest()[:16]
    job["content_hash"] = hashlib.sha1(
        "\n".join(job[f] for f in ("title", "company", "location", "work_mode", "job_type", "skills", "description")).encode()
    ).hexdigest()
    return job


def read_csv(path: str, mapping: dict[str, str]) -> list[dict]:
    jobs, skipped = [], 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw = {field: row.get(mapping.get(field, field), "") for field in FIELDS}
            job = normalize(raw)
            if job:
                jobs.append(job)
            else:
                skipped += 1
    if skipped:
        print(f"skipped {skipped} rows without title/description")
    return jobs


def fetch_remotive(limit: int = 200) -> list[dict]:
    """Optional live feed from Remotive's public API. Not exercised by the test-suite."""
    import httpx

    data = httpx.get("https://remotive.com/api/remote-jobs", params={"limit": limit}, timeout=30).json()
    jobs = []
    for r in data.get("jobs", []):
        desc = html.unescape(re.sub(r"<[^>]+>", " ", r.get("description", "")))
        job = normalize({
            "external_id": f"remotive-{r.get('id')}", "title": r.get("title"), "company": r.get("company_name"),
            "location": r.get("candidate_required_location") or "Remote", "work_mode": "remote",
            "job_type": (r.get("job_type") or "full-time").replace("_", "-"),
            "skills": ", ".join(r.get("tags") or []), "description": desc, "url": r.get("url"),
        })
        if job:
            jobs.append(job)
    return jobs


def upsert(conn, jobs: list[dict], deactivate_missing: bool) -> tuple[int, int]:
    new = changed = 0
    for j in jobs:
        row = conn.execute(
            """INSERT INTO jobs (external_id, title, company, location, work_mode, job_type, skills, description, url, content_hash)
               VALUES (%(external_id)s, %(title)s, %(company)s, %(location)s, %(work_mode)s, %(job_type)s, %(skills)s,
                       %(description)s, %(url)s, %(content_hash)s)
               ON CONFLICT (external_id) DO UPDATE SET
                 title = EXCLUDED.title, company = EXCLUDED.company, location = EXCLUDED.location,
                 work_mode = EXCLUDED.work_mode, job_type = EXCLUDED.job_type, skills = EXCLUDED.skills,
                 description = EXCLUDED.description, url = EXCLUDED.url, content_hash = EXCLUDED.content_hash,
                 is_active = TRUE, updated_at = now()
               WHERE jobs.content_hash IS DISTINCT FROM EXCLUDED.content_hash OR NOT jobs.is_active
               RETURNING (xmax = 0) AS inserted""",
            j,
        ).fetchone()
        if row is None:  # identical posting already indexed
            continue
        new += bool(row["inserted"])
        changed += not row["inserted"]
    if deactivate_missing:
        conn.execute(
            "UPDATE jobs SET is_active = FALSE, updated_at = now() WHERE NOT (external_id = ANY(%s)) AND is_active",
            [[j["external_id"] for j in jobs]],
        )
    return new, changed


def embed_pending(conn, embedder, label: str, batch: int = 50, pause: float = 0.0) -> int:
    rows = conn.execute(
        """SELECT j.id, j.title, j.company, j.location, j.work_mode, j.job_type, j.skills, j.description, j.content_hash
           FROM jobs j LEFT JOIN job_embeddings e ON e.job_id = j.id
           WHERE j.is_active AND (e.job_id IS NULL OR e.content_hash <> j.content_hash OR e.model <> %s)""",
        [label],
    ).fetchall()
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        vecs = embedder.embed_documents([job_text(r) for r in chunk])
        for r, v in zip(chunk, vecs):
            conn.execute(
                """INSERT INTO job_embeddings (job_id, embedding, model, content_hash) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (job_id) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,
                     content_hash = EXCLUDED.content_hash, created_at = now()""",
                [r["id"], v, label, r["content_hash"]],
            )
        print(f"embedded {min(i + batch, len(rows))}/{len(rows)}")
        if pause and i + batch < len(rows):
            time.sleep(pause)  # stay under the free-tier embedding rate limit
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    ap.add_argument("--source", choices=["remotive"])
    ap.add_argument("--map", nargs="*", default=[], metavar="field=Column", help="map our fields to your CSV columns")
    ap.add_argument("--deactivate-missing", action="store_true")
    ap.add_argument("--pause", type=float, help="seconds to wait between embedding batches (default 30 with Gemini, to respect free-tier limits)")
    ap.add_argument("--limit", type=int, help="only load the first N rows (handy for a cheap first run)")
    args = ap.parse_args()
    if not args.csv and not args.source:
        ap.error("give --csv or --source")

    mapping = dict(m.split("=", 1) for m in args.map)
    jobs = read_csv(args.csv, mapping) if args.csv else fetch_remotive()
    if args.limit:
        jobs = jobs[: args.limit]
    s = settings()
    if s.embed_provider == "hash":
        print("WARNING: EMBED_PROVIDER=hash, embeddings are fake. Fine for smoke tests, useless for real results.", file=sys.stderr)

    db.init_schema()
    label = embedder_label()
    with db.conn() as c:
        new, changed = upsert(c, jobs, args.deactivate_missing)
        pause = args.pause if args.pause is not None else (30.0 if s.embed_provider == "gemini" else 0.0)
        n = embed_pending(c, get_embedder(), label, pause=pause)
        total = c.execute("SELECT count(*) AS n FROM jobs WHERE is_active").fetchone()["n"]
    print(f"{new} new, {changed} updated, {n} embedded with {label}. Active jobs in index: {total}")


if __name__ == "__main__":
    main()
