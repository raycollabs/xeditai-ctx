import argparse

from .memory import DimensionMismatch, MemoryVectorStore, NotFound
from .postgres import PostgresContextStore
from .sqlite import SessionStore, SqliteContextStore

ContextStore = SqliteContextStore | PostgresContextStore


def add_store_arguments(parser: argparse.ArgumentParser) -> None:
    # Sample: Register --session-db, --pg-dsn, --tenant-id, and --principal-id flags on CLI parser.
    parser.add_argument('--session-db', default=None)
    parser.add_argument('--pg-dsn', default=None)
    parser.add_argument('--tenant-id', default='default')
    parser.add_argument('--principal-id', default='default')


def open_context_store(
    session_db: str | None = None,
    *,
    pg_dsn: str | None = None,
    tenant_id: str = 'default',
    principal_id: str = 'default',
    redact_on_write: bool | None = None,
) -> ContextStore:
    # Sample: Pass pg_dsn to open PostgresContextStore, or omit it to open SqliteContextStore.
    if pg_dsn:
        redact = True if redact_on_write is None else redact_on_write
        return PostgresContextStore(
            pg_dsn,
            tenant_id=tenant_id,
            principal_id=principal_id,
            redact_on_write=redact,
        )
    redact = False if redact_on_write is None else redact_on_write
    return SqliteContextStore(session_db, redact_on_write=redact)


__all__ = [
    'ContextStore',
    'DimensionMismatch',
    'MemoryVectorStore',
    'NotFound',
    'PostgresContextStore',
    'SessionStore',
    'SqliteContextStore',
    'add_store_arguments',
    'open_context_store',
]
