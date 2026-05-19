"""Langfuse setup.

We use the low-level Langfuse client and wrap each agent step / tool call in
an explicit span. Gemma does not produce token-count metadata, so we record
input/output text only — no usage numbers.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from langfuse import Langfuse

from app.config import settings

_client: Langfuse | None = None


def get_client() -> Langfuse:
    global _client
    if _client is None:
        _client = Langfuse(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
        )
    return _client


def new_trace(name: str, user_input: str):
    return get_client().trace(name=name, input=user_input)


@contextmanager
def span(trace, name: str, input_data: Any = None):
    s = trace.span(name=name, input=input_data)
    try:
        yield s
    finally:
        s.end()
