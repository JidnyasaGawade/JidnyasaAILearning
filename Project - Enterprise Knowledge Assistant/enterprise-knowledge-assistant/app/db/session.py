"""SQLAlchemy engine/session management, plus the connectivity check that
backs the /health endpoint's dependency report.
"""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    # One pooled engine per process — never a connection per request.
    return create_engine(settings.database_url, pool_pre_ping=True, connect_args=_connect_args())


def _connect_args() -> dict:
    # Fail fast when Postgres is unreachable instead of hanging the health check.
    if get_settings().database_url.startswith("postgresql"):
        return {"connect_timeout": 3}
    return {}


@lru_cache
def get_session_factory() -> sessionmaker:
    return sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped DB session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def init_db() -> None:
    """Creates tables that don't exist yet. Small teaching project: no
    Alembic migrations — add them before the schema starts changing in prod.
    """
    from app.db.models import Base

    Base.metadata.create_all(get_engine())
