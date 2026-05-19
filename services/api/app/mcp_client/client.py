"""Convenience wrapper around the MCP Streamable-HTTP client.

Every tool call opens a fresh session. That's not the most efficient pattern
but it keeps the tutorial code easy to follow — there is no hidden state
between calls, and Langfuse spans stay self-contained.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.config import settings


@asynccontextmanager
async def _session():
    async with streamablehttp_client(settings.mcp_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def list_tools() -> list[dict[str, Any]]:
    """Return the tool catalogue advertised by the MCP server."""
    async with _session() as session:
        result = await session.list_tools()
        return [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": t.inputSchema,
            }
            for t in result.tools
        ]


async def call_tool(name: str, arguments: dict[str, Any]) -> str:
    """Invoke a tool and return its textual output."""
    async with _session() as session:
        result = await session.call_tool(name, arguments=arguments)
        chunks: list[str] = []
        for item in result.content:
            text = getattr(item, "text", None)
            if text:
                chunks.append(text)
        return "\n".join(chunks)
