"""SQLAlchemy 2.0 engine, session management, and idempotent startup schema sync."""

import logging
from pathlib import Path
from typing import Any, Generator

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, event, inspect, text
from sqlalchemy.exc import IllegalStateChangeError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import BACKEND_ROOT, settings

logger = logging.getLogger(__name__)


def sanitize_db_text(value: str | None) -> str:
    """Strip PostgreSQL-illegal NUL (0x00) bytes from text before DB persistence or logging."""
    if not value:
        return ""
    return value.replace("\x00", "")


def sanitize_db_value(value: Any) -> Any:
    """Recursively strip NUL (0x00) bytes from strings, lists, tuples, and dicts."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [sanitize_db_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(sanitize_db_value(v) for v in value)
    if isinstance(value, dict):
        return {sanitize_db_value(k): sanitize_db_value(v) for k, v in value.items()}
    return value


def create_db_engine(db_url: str | None = None):
    url = db_url or settings.effective_database_url
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        eng = create_engine(url, **kwargs)

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _conn_record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

        return eng
    kwargs["pool_recycle"] = 240
    return create_engine(url, **kwargs)


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _default_sql_for_column(col: Any, dialect_name: str) -> str:
    """Return a safe SQL DEFAULT clause for non-nullable columns added to existing tables."""
    default_arg = col.default.arg if (col.default is not None and not callable(col.default.arg)) else None
    if isinstance(col.type, Boolean):
        val = bool(default_arg) if default_arg is not None else False
        if dialect_name == "sqlite":
            return f"DEFAULT {1 if val else 0}"
        return f"DEFAULT {'TRUE' if val else 'FALSE'}"
    if isinstance(col.type, Integer):
        val = int(default_arg) if default_arg is not None else 0
        return f"DEFAULT {val}"
    if isinstance(col.type, Float):
        val = float(default_arg) if default_arg is not None else 0.0
        return f"DEFAULT {val}"
    if isinstance(col.type, DateTime):
        return "DEFAULT CURRENT_TIMESTAMP"
    if isinstance(col.type, (String, Text)):
        val = str(default_arg or "").replace("'", "''")
        return f"DEFAULT '{val}'"
    return ""


def ensure_schema_columns(target_engine: Any = None) -> list[str]:
    """Create missing tables and idempotently add any missing columns across all ORM models."""
    from app.models.entities import Base

    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)

    dialect_name = eng.dialect.name
    preparer = eng.dialect.identifier_preparer
    pending_alters: list[tuple[str, str]] = []

    with eng.connect() as insp_conn:
        inspector = inspect(insp_conn)
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            existing_cols = {c["name"] for c in inspector.get_columns(table.name)}
            for col in table.columns:
                if col.name in existing_cols:
                    continue
                col_type = col.type.compile(dialect=eng.dialect)
                table_q = preparer.quote(table.name)
                col_q = preparer.quote(col.name)
                if_not_exists = "IF NOT EXISTS " if dialect_name == "postgresql" else ""

                if col.nullable:
                    stmt = f"ALTER TABLE {table_q} ADD COLUMN {if_not_exists}{col_q} {col_type}"
                else:
                    default_clause = _default_sql_for_column(col, dialect_name)
                    if default_clause:
                        stmt = f"ALTER TABLE {table_q} ADD COLUMN {if_not_exists}{col_q} {col_type} NOT NULL {default_clause}"
                    else:
                        stmt = f"ALTER TABLE {table_q} ADD COLUMN {if_not_exists}{col_q} {col_type}"
                pending_alters.append((f"{table.name}.{col.name}", stmt))

    added: list[str] = []
    if pending_alters:
        with eng.begin() as conn:
            for label, stmt in pending_alters:
                conn.execute(text(stmt))
                logger.info("[SCHEMA_SYNC] Added missing column %s", label)
                added.append(label)

    return added


def init_db_with_fallback(target_engine: Any = None) -> tuple[Any, bool]:
    """Run startup schema sync, falling back to local SQLite only when DEMO_LOCAL_MODE and LOCAL_DB_FALLBACK are enabled."""
    global engine
    eng = target_engine or engine
    try:
        ensure_schema_columns(eng)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return eng, False
    except OperationalError as exc:
        if settings.DEMO_LOCAL_MODE and settings.LOCAL_DB_FALLBACK and eng.dialect.name != "sqlite":
            sqlite_cfg = Path(settings.LOCAL_SQLITE_PATH or "ai_dub.db")
            sqlite_path = sqlite_cfg if sqlite_cfg.is_absolute() else (BACKEND_ROOT / sqlite_cfg)
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"
            logger.warning(
                "[DB_FALLBACK] PostgreSQL unreachable (%s); falling back to local SQLite %s",
                type(exc).__name__,
                sqlite_path,
            )
            print(
                f"[DB_FALLBACK] PostgreSQL unreachable ({type(exc).__name__}); falling back to local SQLite {sqlite_path}",
                flush=True,
            )
            sqlite_engine = create_db_engine(sqlite_url)
            ensure_schema_columns(sqlite_engine)
            engine = sqlite_engine
            SessionLocal.configure(bind=sqlite_engine)
            return sqlite_engine, True
        raise


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        try:
            db.close()
        except IllegalStateChangeError:
            pass
        except Exception:
            pass
