"""Retry, fallback-model and thinking-level behaviour, using a scripted stand-in for the Gemini client."""
import json

import httpx
import pytest
from google.genai import errors, types

from app import retry
from app.llm import GeminiLLM
from app.retry import CallError, call_with_retry


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)


def api_error(code, msg="x"):
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"message": msg}})


class Script:
    """Pops one outcome per call (an exception to raise or a value to return) and records (model, config)."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append((model, config))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def make(monkeypatch, outcomes, fallback="fb-model", thinking="medium"):
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", fallback)
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", thinking)
    llm = GeminiLLM("dummy", "main-model")
    llm.client = Script(outcomes)
    return llm


CFG = types.GenerateContentConfig(temperature=0.3)


def test_404_fails_fast_and_429_is_not_retried_by_default():
    calls = []

    def f(code):
        def inner():
            calls.append(code)
            raise api_error(code, "nope")
        return inner

    with pytest.raises(CallError):
        call_with_retry(f(404), "x", 3)
    with pytest.raises(CallError, match="quota"):
        call_with_retry(f(429), "x", 3)
    assert calls == [404, 429]


def test_429_retries_when_opted_in_and_503_and_timeouts_retry():
    seq = [api_error(429), api_error(503), httpx.ReadTimeout("t"), "done"]

    def f():
        v = seq.pop(0)
        if isinstance(v, Exception):
            raise v
        return v

    assert call_with_retry(f, "x", 4, retry_429=True) == "done"


def test_503_twice_then_fallback_model_answers(monkeypatch):
    llm = make(monkeypatch, [api_error(503), api_error(503), "ok-from-fallback"])
    assert llm._call("t", contents="hi", cfg=CFG, attempts=2) == "ok-from-fallback"
    assert [m for m, _ in llm.client.calls] == ["main-model", "main-model", "fb-model"]


def test_429_skips_straight_to_fallback(monkeypatch):
    llm = make(monkeypatch, [api_error(429), "ok-from-fallback"])
    assert llm._call("t", contents="hi", cfg=CFG) == "ok-from-fallback"
    assert [m for m, _ in llm.client.calls] == ["main-model", "fb-model"]


def test_no_fallback_configured_raises_clear_error(monkeypatch):
    llm = make(monkeypatch, [api_error(429)], fallback="")
    with pytest.raises(CallError, match="quota"):
        llm._call("t", contents="hi", cfg=CFG)
    assert len(llm.client.calls) == 1


def test_bad_request_does_not_fall_back(monkeypatch):
    llm = make(monkeypatch, [api_error(400, "invalid argument")])
    with pytest.raises(CallError):
        llm._call("t", contents="hi", cfg=CFG)
    assert len(llm.client.calls) == 1


def test_thinking_level_applied_then_dropped_if_rejected(monkeypatch):
    llm = make(monkeypatch, [api_error(400, "thinking level not supported"), "ok"])
    assert llm._call("t", contents="hi", cfg=CFG, thinking=True) == "ok"
    (m1, c1), (m2, c2) = llm.client.calls
    assert m1 == m2 == "main-model"
    assert c1.thinking_config.thinking_level == types.ThinkingLevel.MEDIUM and c2.thinking_config is None
    llm.client.outcomes = ["again"]
    llm._call("t", contents="hi", cfg=CFG, thinking=True)
    assert llm.client.calls[-1][1].thinking_config is None  # remembered, no second rejection


def test_rerank_never_falls_back_and_reports_failure(monkeypatch):
    llm = make(monkeypatch, [api_error(503)])
    jobs = [{"id": i, "title": "t", "company": "c", "location": "l", "skills": "s", "description": "d"} for i in (3, 1, 2)]
    assert llm.rerank("q", jobs) == [3, 1, 2] and llm.last_rerank_ok is False
    assert [m for m, _ in llm.client.calls] == ["main-model"]


def test_rerank_success_reorders_and_keeps_dropped_ids(monkeypatch):
    class Resp:
        text = json.dumps({"ranked_ids": [2, 99, 3]})

    llm = make(monkeypatch, [Resp()])
    jobs = [{"id": i, "title": "t", "company": "c", "location": "l", "skills": "s", "description": "d"} for i in (1, 2, 3)]
    assert llm.rerank("q", jobs) == [2, 3, 1] and llm.last_rerank_ok is True
