"""LLM providers behind one small interface.

Internal message format (provider-agnostic):
  {"role": "user", "text": str}
  {"role": "assistant", "text": str | None, "tool_calls": [{"name", "args"}], "raw": provider_object | None}
  {"role": "tool", "results": [{"name", "result": dict}]}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .config import settings
from .retry import CallError, call_with_retry, log


@dataclass
class Turn:
    text: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    raw: object | None = None


def _rerank_prompt(query: str, jobs: list[dict]) -> str:
    lines = [
        f"[{j['id']}] {j['title']} | {j['company']} | {j['location']} | skills: {j['skills']} | "
        f"{(j['description'] or '')[:300]}"
        for j in jobs
    ]
    return (
        "You rank job postings for relevance to a job seeker's request. Judge by meaning, not keyword overlap. "
        "Return every id exactly once, most relevant first.\n\n"
        f"Request: {query}\n\nPostings:\n" + "\n".join(lines)
    )


def _apply_order(ids_in_order: list, jobs: list[dict]) -> list[int]:
    valid = [j["id"] for j in jobs]
    out: list[int] = []
    for i in ids_in_order:
        if isinstance(i, int) and i in valid and i not in out:
            out.append(i)
    return out + [i for i in valid if i not in out]  # anything the model dropped keeps its old order


class GeminiLLM:
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        from google import genai
        from google.genai import types

        self.client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(settings().gemini_timeout * 1000))
        )
        self.model = model
        self._thinking_ok: dict[str, bool] = {}

    def _models(self, fallback: bool) -> list[str]:
        fb = settings().gemini_fallback_model
        return [self.model] + ([fb] if fallback and fb and fb != self.model else [])

    def _call(self, what: str, *, contents, cfg, attempts: int = 2, fallback: bool = True, thinking: bool = False):
        """Try the main model, then (optionally) the fallback model. Quotas are per model, so a fallback model has
        its own budget. Thinking level is applied to agent turns only and dropped if the API rejects it."""
        from google.genai import types

        level = settings().thinking_level if thinking else ""
        last: CallError | None = None
        for model in self._models(fallback):
            use_level = level and self._thinking_ok.get(model, True)
            for with_thinking in ([True, False] if use_level else [False]):
                c = cfg
                if with_thinking:
                    try:
                        c = cfg.model_copy(update={"thinking_config": types.ThinkingConfig(thinking_level=level)})
                    except Exception:
                        self._thinking_ok[model] = False
                        continue
                try:
                    return call_with_retry(
                        lambda: self.client.models.generate_content(model=model, contents=contents, config=c),
                        f"{what} [{model}]", attempts,
                    )
                except CallError as e:
                    last = e
                    if with_thinking and e.code == 400 and "think" in str(e).lower():
                        log.warning("%s rejected thinking_level=%s; retrying without it", model, level)
                        self._thinking_ok[model] = False
                        continue
                    break
            if last is not None and last.code in (400, 401, 403):
                raise last  # a request/key problem: a different model will not help
            log.warning("%s failed on %s (code=%s)%s", what, model, getattr(last, "code", None),
                        "; trying fallback model" if model != self._models(fallback)[-1] else "")
        assert last is not None
        raise last

    @staticmethod
    def _contents(messages: list[dict]):
        from google.genai import types

        out = []
        for m in messages:
            if m["role"] == "user":
                out.append(types.Content(role="user", parts=[types.Part.from_text(text=m["text"])]))
            elif m["role"] == "assistant":
                if m.get("raw") is not None:
                    out.append(m["raw"])  # keep the model's own content (preserves thought signatures)
                else:
                    out.append(types.Content(role="model", parts=[types.Part.from_text(text=m["text"] or " ")]))
            else:
                parts = [
                    types.Part.from_function_response(name=r["name"], response={"result": r["result"]})
                    for r in m["results"]
                ]
                out.append(types.Content(role="user", parts=parts))
        return out

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        from google.genai import types

        decls = [
            types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
            for t in tools
        ]
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.3,
        )
        resp = self._call("Gemini generate", contents=self._contents(messages), cfg=cfg, thinking=True)
        if not resp.candidates or not resp.candidates[0].content or not resp.candidates[0].content.parts:
            return Turn(text="I couldn't produce an answer to that. Could you rephrase?")
        content = resp.candidates[0].content
        text = "".join(p.text for p in content.parts if p.text and not getattr(p, "thought", False))
        calls = [
            {"name": p.function_call.name, "args": dict(p.function_call.args or {})}
            for p in content.parts
            if p.function_call
        ]
        return Turn(text=text or None, tool_calls=calls, raw=content)

    def rerank(self, query: str, jobs: list[dict]) -> list[int]:
        from google.genai import types

        self.last_rerank_ok = True
        if len(jobs) < 2:
            return [j["id"] for j in jobs]
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema={
                "type": "object",
                "properties": {"ranked_ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["ranked_ids"],
            },
            temperature=0,
            http_options=types.HttpOptions(timeout=15000),  # re-ranking is optional; never let it stall a request
        )
        try:
            resp = self._call("Gemini re-rank", contents=_rerank_prompt(query, jobs), cfg=cfg, attempts=1, fallback=False)
            self.last_rerank_ok = True
            ids = json.loads(resp.text)["ranked_ids"]
        except Exception:
            self.last_rerank_ok = False
            ids = []  # fall back to the fused order
        return _apply_order(ids, jobs)


class FakeLLM:
    """Deterministic stand-in so the agent loop, DB and API can be tested without an API key."""

    name = "fake"

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        last = messages[-1]
        if last["role"] == "user":
            text = last["text"]
            calls = [{"name": "search_jobs", "args": {"query": text, "limit": 5}}]
            m = re.search(r"\b(?:i know|my skills are)\s+([a-z0-9 ,+#]+)", text.lower())
            if m:
                skills = [s.strip() for s in re.split(r",| and ", m.group(1)) if s.strip()]
                calls.insert(0, {"name": "update_profile", "args": {"skills": skills}})
            return Turn(tool_calls=calls)
        # last message holds tool results: summarise the search hits
        for r in last["results"]:
            if r["name"] == "search_jobs":
                jobs = r["result"].get("jobs", [])
                if not jobs:
                    return Turn(text="I found nothing matching that. Try broader terms or fewer filters.")
                lines = [f"- {j['title']} at {j['company']} ({j['location']}) [id {j['id']}]" for j in jobs]
                return Turn(text="Here are the best matches I found:\n" + "\n".join(lines))
        return Turn(text="Done.")

    def rerank(self, query: str, jobs: list[dict]) -> list[int]:
        return [j["id"] for j in jobs]


@lru_cache(maxsize=4)
def _build(provider: str, api_key: str, model: str):
    if provider == "gemini":
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set")
        return GeminiLLM(api_key, model)
    return FakeLLM()


def get_llm():
    s = settings()
    return _build(s.llm_provider, s.gemini_api_key, s.gemini_model)


def llm_label() -> str:
    s = settings()
    return f"gemini:{s.gemini_model}" if s.llm_provider == "gemini" else "fake"
