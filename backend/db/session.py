"""SQLAlchemy 2.0 engine & session management (SQLite WAL + PostgreSQL ready)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import settings
from backend.db.models import Base


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create SQLAlchemy engine with SQLite WAL/FK pragmas or PostgreSQL pooling."""
    url = database_url or settings.resolved_database_url
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30.0} if is_sqlite else {}

    engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=15000;")
            cursor.close()

    return engine


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Optional[Engine] = None) -> None:
    """Create all tables and indexes if they do not exist, upgrading legacy v1 schema if found."""
    settings.ensure_directories()
    eng = target_engine or engine
    insp = inspect(eng)
    if insp.has_table("datasets"):
        cols = {c["name"] for c in insp.get_columns("datasets")}
        if "created_at" not in cols:
            Base.metadata.drop_all(bind=eng)
            with eng.begin() as conn:
                for legacy_tbl in ("readings", "forecasts", "recommendations", "anomalies", "building_series", "datasets"):
                    conn.execute(text(f"DROP TABLE IF EXISTS {legacy_tbl}"))
    Base.metadata.create_all(bind=eng)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_session_factory() -> sessionmaker:
    """FastAPI dependency returning the configured sessionmaker for background jobs."""
    return SessionLocal


@contextmanager
def db_session_scope(session_factory: sessionmaker = SessionLocal) -> Generator[Session, None, None]:
    """Context manager for background threads and scripts."""
    db = session_factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
