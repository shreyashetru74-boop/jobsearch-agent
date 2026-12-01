"""Retry helper: fails fast on permanent errors and quota errors, logs every failure to the uvicorn terminal."""
import logging
import time

import httpx

log = logging.getLogger("uvicorn.error")  # appears in the terminal running uvicorn
RETRYABLE_CODES = {500, 502, 503, 504}


class CallError(RuntimeError):
    """A failed Gemini call. .code is the HTTP status (None for network errors)."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def _friendly(what: str, code: int | None, detail: str) -> str:
    if code == 429:
        return f"{what}: quota or rate limit reached (429). Wait a minute, or for the daily reset, or switch model. {detail}"
    if code in (503, 504):
        return f"{what}: Google's model is overloaded or timed out ({code}). {detail}"
    return f"{what} failed: {detail}"


def call_with_retry(fn, what: str, attempts: int = 3, retry_429: bool = False, base_delay: float = 1.0):
    """429 is NOT retried by default (retrying a quota error only burns more quota); embeddings opt in with
    retry_429=True and a longer base_delay because their limit is per minute."""
    delay = base_delay
    for i in range(1, attempts + 1):
        t0 = time.perf_counter()
        try:
            out = fn()
            log.info("%s ok in %.1fs", what, time.perf_counter() - t0)
            return out
        except Exception as e:
            code = getattr(e, "code", None)
            retryable = (
                code in RETRYABLE_CODES
                or (code == 429 and retry_429)
                or (code is None and isinstance(e, (httpx.HTTPError, OSError)))
            )
            detail = str(e)[:300]
            log.warning("%s failed (attempt %d/%d, %.1fs, code=%s, retry=%s): %s",
                        what, i, attempts, time.perf_counter() - t0, code, retryable, detail)
            if not retryable or i == attempts:
                raise CallError(_friendly(what, code, detail), code) from e
            time.sleep(delay)
            delay *= 2
