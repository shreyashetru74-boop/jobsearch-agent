"""Tests run with fake providers (no API key needed). Integration tests need TEST_DATABASE_URL (a Postgres with
pgvector) and WIPE that database, so it must never be your real one."""
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()
_real_url = os.getenv("DATABASE_URL", "")
TEST_URL = os.getenv("TEST_DATABASE_URL", "")
os.environ.update(LLM_PROVIDER="fake", EMBED_PROVIDER="hash", GEMINI_API_KEY="")
if TEST_URL:
    if TEST_URL == _real_url:
        pytest.exit("TEST_DATABASE_URL equals DATABASE_URL; refusing to wipe your real database.", returncode=2)
    os.environ["DATABASE_URL"] = TEST_URL

ROOT = Path(__file__).resolve().parent.parent
needs_db = pytest.mark.skipif(not TEST_URL, reason="set TEST_DATABASE_URL to run integration tests")


@pytest.fixture(scope="session")
def database():
    from app import db, ingest
    from app.embeddings import embedder_label, get_embedder

    db.init_schema()
    with db.conn() as c:
        c.execute("TRUNCATE feedback, messages, sessions, interactions, job_embeddings, jobs, users RESTART IDENTITY CASCADE")
        jobs = ingest.read_csv(str(ROOT / "data" / "sample_jobs.csv"), {})
        ingest.upsert(c, jobs, deactivate_missing=False)
        ingest.embed_pending(c, get_embedder(), embedder_label())
    yield db
    db.reset_pool()
