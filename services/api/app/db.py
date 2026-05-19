"""Postgres-backed chat history.

Every completed /v1/chat/completions request lands as one row in `chats`,
along with the Langfuse trace id so a row in this table cross-references
1:1 with a Langfuse trace.

Design notes:

- Defensive by design: the chat endpoint must never fail because the audit
  DB is down. `init()` and `record()` log on error and continue.
- One small pool, no ORM. Two queries: insert + recent listing.
"""
from __future__ import annotations

import logging

import asyncpg

from app.config import settings

log = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None

_DDL = """
CREATE TABLE IF NOT EXISTS chats (
    id            BIGSERIAL    PRIMARY KEY,
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    user_message  TEXT         NOT NULL,
    answer        TEXT         NOT NULL,
    refused       BOOLEAN      NOT NULL DEFAULT FALSE,
    refusal_reason TEXT,
    trace_id      TEXT,
    model         TEXT
);
CREATE INDEX IF NOT EXISTS chats_created_at_idx ON chats (created_at DESC);
"""


async def init() -> None:
    """Open the pool and ensure the table exists. Safe to call multiple times."""
    global _pool
    if _pool is not None:
        return
    try:
        _pool = await asyncpg.create_pool(
            settings.chat_db_url, min_size=1, max_size=5
        )
        async with _pool.acquire() as conn:
            await conn.execute(_DDL)
        log.info("chat-db pool initialized")
    except Exception:
        log.exception("chat-db init failed; chat history disabled")
        _pool = None


async def close() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def record(
    *,
    user_message: str,
    answer: str,
    refused: bool,
    refusal_reason: str | None,
    trace_id: str | None,
    model: str | None,
) -> None:
    """Insert one chat row. Failures are logged, never raised."""
    if _pool is None:
        return
    try:
        async with _pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO chats "
                "(user_message, answer, refused, refusal_reason, trace_id, model) "
                "VALUES ($1, $2, $3, $4, $5, $6)",
                user_message,
                answer,
                refused,
                refusal_reason,
                trace_id,
                model,
            )
    except Exception:
        log.exception("chat-db record failed; dropping row")


async def recent(limit: int = 20) -> list[dict]:
    """Return up to `limit` most-recent chats, newest first."""
    if _pool is None:
        return []
    async with _pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, created_at, user_message, answer, refused, "
            "refusal_reason, trace_id, model "
            "FROM chats ORDER BY created_at DESC LIMIT $1",
            limit,
        )
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"].isoformat(),
            "user_message": r["user_message"],
            "answer": r["answer"],
            "refused": r["refused"],
            "refusal_reason": r["refusal_reason"],
            "trace_id": r["trace_id"],
            "model": r["model"],
        }
        for r in rows
    ]
