from contextlib import contextmanager
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import settings

_pool: ConnectionPool | None = None
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def init_schema(url: str | None = None, dim: int | None = None) -> None:
    """Create the extension, tables and indexes if they do not exist."""
    s = settings()
    url = url or s.database_url
    dim = dim or s.embed_dim
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    sql = SCHEMA_PATH.read_text().replace("{{DIM}}", str(int(dim)))
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(sql)


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)
    conn.execute("SET hnsw.ef_search = 100")  # better recall when filters are applied


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        url = settings().database_url
        if not url:
            raise RuntimeError("DATABASE_URL is not set")
        _pool = ConnectionPool(
            url,
            min_size=1,
            max_size=5,
            open=False,
            timeout=30,
            max_idle=120,
            # Re-validates connections so Neon's scale-to-zero suspend does not leave dead sockets.
            check=ConnectionPool.check_connection,
            configure=_configure,
            kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": None},
        )
        _pool.open(wait=True, timeout=60)
    return _pool


def reset_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def conn():
    with get_pool().connection() as c:
        yield c
