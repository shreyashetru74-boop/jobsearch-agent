import pytest
from fastapi.testclient import TestClient

from tests.conftest import needs_db

pytestmark = needs_db

FRONTEND = {f"sample-{n:03d}" for n in range(25, 31)}


def test_search_methods_and_filters(database):
    from app.embeddings import get_embedder
    from app.llm import get_llm
    from app.search import search

    e, l = get_embedder(), get_llm()
    with database.conn() as c:
        for m in ("fts", "vector", "hybrid"):
            rows = search(c, e, l, "react typescript web interfaces", method=m, k=5)
            assert rows and len({r["id"] for r in rows}) == len(rows)
        top = search(c, e, l, "react typescript web interfaces", method="hybrid", k=3)
        assert {r["external_id"] for r in top} <= FRONTEND
        rows = search(c, e, l, "engineer", method="hybrid", filters={"work_mode": "remote", "job_type": "intern"}, k=20)
        assert rows and all(r["work_mode"] == "remote" and r["job_type"] == "internship" for r in rows)


def test_ingest_is_idempotent_and_deactivates_missing(database):
    from app import ingest
    from tests.conftest import ROOT

    jobs = ingest.read_csv(str(ROOT / "data" / "sample_jobs.csv"), {})
    with database.conn() as c:
        assert ingest.upsert(c, jobs, False) == (0, 0)
        ingest.upsert(c, jobs[:50], deactivate_missing=True)
        assert c.execute("SELECT count(*) AS n FROM jobs WHERE is_active").fetchone()["n"] == 50
        edited = [dict(j) for j in jobs]
        edited[0]["title"] = "Principal LLM Agent Engineer"
        edited[0]["content_hash"] = "changed"
        new, changed = ingest.upsert(c, edited, False)
        assert (new, changed) == (0, 11)  # 10 reactivated + 1 edited
        from app.embeddings import embedder_label, get_embedder
        assert ingest.embed_pending(c, get_embedder(), embedder_label()) == 1  # only the edited posting re-embeds
        ingest.upsert(c, jobs, False)
        ingest.embed_pending(c, get_embedder(), embedder_label())


def test_saves_personalise_ranking(database):
    from app import profile
    from app.embeddings import get_embedder
    from app.llm import get_llm
    from app.search import search

    e, l, uid = get_embedder(), get_llm(), "personalise-user-1"
    with database.conn() as c:
        profile.ensure_user(c, uid)
        assert profile.user_vector(c, uid) is None
        before = search(c, e, l, "engineer developer", method="hybrid", k=10)
        ids = c.execute("SELECT id FROM jobs WHERE external_id = ANY(%s)", [["sample-025", "sample-026", "sample-027"]]).fetchall()
        for r in ids:
            profile.record_interaction(c, uid, r["id"], "save")
        uvec = profile.user_vector(c, uid)
        assert uvec is not None
        after = search(c, e, l, "engineer developer", method="hybrid", k=10, user_vec=uvec)
        n = lambda rows: sum(r["external_id"] in FRONTEND for r in rows)
        assert n(after) > n(before)


def test_chat_flow_memory_feedback_and_stats(database):
    from app.main import app

    with TestClient(app) as client:
        uid = "chat-user-0001"
        r = client.post("/api/chat", json={"user_id": uid, "message": "I know python, fastapi. show me backend roles"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["jobs"] and "Here are the best matches" in body["reply"]
        assert [t["tool"] for t in body["tool_trace"]] == ["update_profile", "search_jobs"]
        sid = body["session_id"]

        assert client.get("/api/profile", params={"user_id": uid}).json()["preferences"]["skills"] == ["python", "fastapi"]
        r2 = client.post("/api/chat", json={"user_id": uid, "session_id": sid, "message": "devops with kubernetes"})
        assert r2.json()["session_id"] == sid

        # memory survives a brand-new session
        r3 = client.post("/api/chat", json={"user_id": uid, "message": "any mobile roles?"})
        assert r3.json()["session_id"] != sid
        assert client.get("/api/profile", params={"user_id": uid}).json()["preferences"]["skills"] == ["python", "fastapi"]

        job_id = body["jobs"][0]["id"]
        assert client.post("/api/interact", json={"user_id": uid, "job_id": job_id, "action": "save"}).status_code == 200
        assert client.post("/api/interact", json={"user_id": uid, "job_id": 10**9, "action": "save"}).status_code == 404
        assert client.post("/api/feedback", json={"user_id": uid, "message_id": body["message_id"], "rating": 1}).status_code == 200
        assert client.post("/api/feedback", json={"user_id": "someone-else-1", "message_id": body["message_id"], "rating": 1}).status_code == 404

        s = client.get("/api/stats").json()
        assert s["users_who_chatted"] >= 1 and s["saves"] >= 1 and s["feedback_up"] == 1 and s["pct_useful"] == 100.0
        assert client.get("/health").json()["jobs"] == 60
        assert client.get("/api/search", params={"q": "react", "method": "fts"}).json()["results"]


def test_api_validation_and_ownership(database):
    from app.main import app

    with TestClient(app) as client:
        assert client.post("/api/chat", json={"user_id": "x", "message": "hi"}).status_code == 422
        assert client.post("/api/chat", json={"user_id": "valid-user-01", "message": ""}).status_code == 422
        bad = client.post("/api/chat", json={"user_id": "valid-user-01", "session_id": "00000000-0000-0000-0000-000000000000", "message": "hi"})
        assert bad.status_code == 404
        assert client.get("/").status_code == 200


def test_rate_limit(database, monkeypatch):
    from app.main import app

    monkeypatch.setenv("RATE_LIMIT_PER_HOUR", "2")
    with TestClient(app) as client:
        codes = [client.post("/api/chat", json={"user_id": "ratelimit-user", "message": "python"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
