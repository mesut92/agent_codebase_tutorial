"""Shared fixtures.

Both kinds of tests in this suite assume the docker-compose stack is already
running on localhost. Each fixture pings its target service and `skip`s the
whole test if it can't reach it, so running pytest with the stack down
yields skips rather than failures.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

API_URL = os.environ.get("API_URL", "http://localhost:8000")
MCP_URL = os.environ.get("MCP_URL", "http://localhost:8001/mcp")


@pytest.fixture
async def api_url() -> str:
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{API_URL}/health")
            r.raise_for_status()
    except Exception as e:
        pytest.skip(f"api service not reachable at {API_URL}: {e}")
    return API_URL


@pytest.fixture
async def http(api_url: str):
    # Long timeout — guardrail + orchestrator + specialist + synthesis is a
    # 4-call chain and Gemini free-tier latency stacks up.
    async with httpx.AsyncClient(base_url=api_url, timeout=240.0) as c:
        yield c


@asynccontextmanager
async def _mcp_session():
    async with streamablehttp_client(MCP_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


@pytest.fixture
async def mcp_session():
    try:
        async with _mcp_session() as session:
            yield session
    except Exception as e:
        msg = str(e)
        # streamablehttp_client uses anyio cancel scopes that may surface
        # "Attempted to exit cancel scope in a different task..." during
        # fixture teardown. The connection is closed cleanly regardless;
        # silently swallow that one error and treat everything else as
        # "server unreachable → skip the test".
        if "cancel scope" in msg or "different task" in msg:
            return
        pytest.skip(f"mcp server not reachable at {MCP_URL}: {e}")


@pytest.fixture
def call_tool(mcp_session):
    """Bound helper: `await call_tool(name, args)` returns the tool's text."""
    async def _call(name: str, args: dict) -> str:
        result = await mcp_session.call_tool(name, arguments=args)
        return "\n".join(
            getattr(c, "text", "") for c in result.content if getattr(c, "text", None)
        )
    return _call
