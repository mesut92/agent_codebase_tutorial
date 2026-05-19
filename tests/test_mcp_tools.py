"""Direct MCP tool tests.

These talk to the MCP server over Streamable HTTP and bypass the agent loop
entirely. If something here fails, no amount of agent prompting will fix it.
"""
from __future__ import annotations

import json


async def test_tool_catalogue_has_expected_tools(mcp_session):
    result = await mcp_session.list_tools()
    names = {t.name for t in result.tools}
    expected = {
        "calculator",
        "web_search",
        "rag_search",
        "rag_ingest",
        "rag_ingest_document",
        "qdrant_status",
    }
    assert expected.issubset(names), f"missing tools: {expected - names}"


async def test_calculator_basic(call_tool):
    out = await call_tool("calculator", {"expression": "2 + 2"})
    assert out.strip() == "4"


async def test_calculator_complex(call_tool):
    # Picked so any LLM that "did it in its head" is likely to be wrong.
    out = await call_tool("calculator", {"expression": "7919 * 6121"})
    assert out.strip() == str(7919 * 6121)


async def test_calculator_rejects_function_calls(mcp_session):
    # The AST evaluator must refuse anything beyond plain arithmetic.
    result = await mcp_session.call_tool(
        "calculator", arguments={"expression": "__import__('os').system('ls')"}
    )
    # FastMCP returns the exception text inside the content payload.
    text = "\n".join(getattr(c, "text", "") for c in result.content)
    assert "unsupported" in text.lower() or "error" in text.lower()


async def test_rag_search_finds_seeded_pdf(call_tool):
    out = await call_tool(
        "rag_search", {"query": "self attention mechanism", "limit": 4}
    )
    # The Vaswani paper is in sample_docs/, so a hit should mention attention.
    assert "attention" in out.lower()
    assert "attention_is_all_you_need.pdf" in out


async def test_rag_ingest_and_retrieve(call_tool):
    marker = "MAGIC_MARKER_8f3a91 — Quokkas are the happiest marsupials."
    await call_tool("rag_ingest", {"text": marker, "source": "pytest-fixture"})
    out = await call_tool(
        "rag_search", {"query": "happiest marsupial quokka", "limit": 3}
    )
    assert "MAGIC_MARKER_8f3a91" in out


async def test_qdrant_status(call_tool):
    raw = await call_tool("qdrant_status", {})
    data = json.loads(raw)
    assert data["active_collection"] == "tutorial_docs"
    assert data["active_collection"] in data["collections"]
    # The startup seed ingests the PDF, so we should always see > 0 points.
    assert data["points_count"] > 0
