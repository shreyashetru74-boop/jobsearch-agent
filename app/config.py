import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # does not override variables already set in the environment
# The Google SDK prefers GOOGLE_API_KEY over GEMINI_API_KEY when both exist, which can silently
# send requests with a different (old/limited) key. Our key wins.
if os.getenv("GEMINI_API_KEY", "").strip():
    os.environ.pop("GOOGLE_API_KEY", None)


@dataclass(frozen=True)
class Settings:
    database_url: str
    gemini_api_key: str
    gemini_model: str
    gemini_embed_model: str
    embed_dim: int
    llm_provider: str      # "gemini" | "fake"
    embed_provider: str    # "gemini" | "hash"
    rerank: bool
    rate_limit_per_hour: int
    gemini_timeout: float  # seconds per Gemini request
    gemini_fallback_model: str  # tried when the main model is overloaded or out of quota ('' = none)
    thinking_level: str  # for agent turns: minimal|low|medium|high ('' = model default)


def settings() -> Settings:
    """Read settings from the environment on every call (tests change env vars)."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return Settings(
        database_url=os.getenv("DATABASE_URL", "").strip(),
        gemini_api_key=key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        embed_dim=int(os.getenv("EMBED_DIM", "768")),
        llm_provider=os.getenv("LLM_PROVIDER") or ("gemini" if key else "fake"),
        embed_provider=os.getenv("EMBED_PROVIDER") or ("gemini" if key else "hash"),
        rerank=os.getenv("RERANK", "1") not in ("0", "false", "False", ""),
        rate_limit_per_hour=int(os.getenv("RATE_LIMIT_PER_HOUR", "40")),
        gemini_timeout=float(os.getenv("GEMINI_TIMEOUT_SECONDS", "25")),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "").strip(),
        thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "medium").strip().upper(),
    )
