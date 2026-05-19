"""FastMCP server entrypoint.

Registers four tools:
    calculator   — safe arithmetic evaluator
    web_search   — DuckDuckGo HTML scraper
    rag_search   — semantic search over the Qdrant knowledge base
    rag_ingest   — add a new document to the knowledge base

Served over Streamable HTTP at /mcp.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from mcp.server.fastmcp import FastMCP

import json

from app.config import settings
from app.rag.ingest import ingest_directory
from app.rag.vector_store import (
    ensure_collection,
    ingest_document,
    search,
    status,
    upsert,
)
from app.tools.calculator import calculate
from app.tools.web_search import web_search as do_web_search

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

mcp = FastMCP(
    "tutorial-tools",
    host=settings.host,
    port=settings.port,
)


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression and return the result.

    Supports + - * / % ** // and parentheses. No variables, no function calls.
    """
    return calculate(expression)


@mcp.tool()
async def web_search(query: str, limit: int = 5) -> str:
    """Search the public web (DuckDuckGo) and return the top results."""
    return await do_web_search(query, limit=limit)


@mcp.tool()
async def rag_search(query: str, limit: int = 4) -> str:
    """Semantic search over the local knowledge base.

    Returns up to `limit` chunks formatted as `[source] snippet`.
    """
    hits = await search(query, limit=limit)
    if not hits:
        return "(no matches in the knowledge base)"
    return "\n\n".join(f"[{h.source} | score={h.score:.3f}]\n{h.text}" for h in hits)


@mcp.tool()
async def rag_ingest(text: str, source: str = "user-supplied") -> str:
    """Add a new chunk of text to the knowledge base. Returns the point id."""
    point_id = await upsert(text, source=source)
    return f"stored {point_id} ({len(text)} chars) from source={source}"


@mcp.tool()
async def rag_ingest_document(text: str, source: str) -> str:
    """Chunk a long document and add every chunk to the knowledge base.

    Used by the API service's /admin/ingest-pdf endpoint after it has
    extracted text from an uploaded PDF.
    """
    n = await ingest_document(text, source=source)
    return f"ingested {n} chunks from source={source}"


@mcp.tool()
async def qdrant_status() -> str:
    """Report Qdrant health and the size of the knowledge base.

    Returns a JSON document with the active collection name, point and
    vector counts, segment count, and the optimizer status.
    """
    return json.dumps(await status(), indent=2, default=str)


async def _startup() -> None:
    # ensure_collection is local to Qdrant — must succeed.
    await ensure_collection()
    # Seeding hits the embedding API and can fail (quota, network, etc.).
    # We log and continue so the non-RAG tools stay available.
    try:
        n = await ingest_directory(Path("/app/data/sample_docs"))
        if n:
            log.info("Seeded Qdrant with %d chunks from sample_docs/", n)
    except Exception:
        log.exception(
            "Sample-doc ingest failed; RAG tools will return empty results "
            "until you call rag_ingest_document or fix the upstream issue."
        )


def main() -> None:
    asyncio.run(_startup())
    # `streamable-http` exposes the server at /mcp on the configured host:port.
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
