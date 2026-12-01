"""Embedding providers. 'gemini' for real use, 'hash' for offline smoke tests only."""
import hashlib
import re
from functools import lru_cache

import numpy as np

from .config import settings
from .retry import call_with_retry


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n == 0 else v / n


def job_text(job: dict) -> str:
    """The text that gets embedded for a job posting."""
    parts = [
        f"{job['title']} at {job.get('company', '')}".strip(),
        f"Location: {job.get('location', '')}. Work mode: {job.get('work_mode', '')}. Type: {job.get('job_type', '')}.",
        f"Skills: {job.get('skills', '')}" if job.get("skills") else "",
        (job.get("description") or "")[:2000],
    ]
    return "\n".join(p for p in parts if p)


class HashEmbedder:
    """Deterministic bag-of-words hashing. Lexical only: useless for judging semantic search quality."""

    name = "hash"

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalize(v)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class GeminiEmbedder:
    name = "gemini"

    def __init__(self, api_key: str, model: str, dim: int):
        from google import genai
        from google.genai import types

        self.client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(settings().gemini_timeout * 1000))
        )
        self.model = model
        self.dim = dim

    def _embed(self, texts: list[str], task_type: str) -> list[np.ndarray]:
        from google.genai import types

        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        resp = call_with_retry(
            lambda: self.client.models.embed_content(model=self.model, contents=texts, config=cfg),
            f"Gemini embeddings ({len(texts)} texts)",
            attempts=4, retry_429=True, base_delay=15.0,  # embedding limits are per minute: wait, then retry
        )
        return [_normalize(np.asarray(e.values, dtype=np.float32)) for e in resp.embeddings]

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), 50):
            out.extend(self._embed(texts[i : i + 50], "RETRIEVAL_DOCUMENT"))
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


@lru_cache(maxsize=4)
def _build(provider: str, api_key: str, model: str, dim: int):
    if provider == "gemini":
        if not api_key:
            raise RuntimeError("EMBED_PROVIDER=gemini but GEMINI_API_KEY is not set")
        return GeminiEmbedder(api_key, model, dim)
    return HashEmbedder(dim)


def get_embedder():
    s = settings()
    return _build(s.embed_provider, s.gemini_api_key, s.gemini_embed_model, s.embed_dim)


def embedder_label() -> str:
    s = settings()
    return f"gemini:{s.gemini_embed_model}" if s.embed_provider == "gemini" else "hash"
