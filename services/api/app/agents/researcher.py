"""Researcher agent — answers factual questions using RAG and web search."""
from __future__ import annotations

from typing import Any

from app.agents.base import Agent

SYSTEM = (
    "You are the Researcher. You answer factual questions by gathering "
    "evidence from the knowledge base (rag_search) and, when the knowledge "
    "base is insufficient, from the web (web_search). Cite sources inline."
)


def build(tool_catalogue: list[dict[str, Any]]) -> Agent:
    return Agent(
        name="researcher",
        system_prompt=SYSTEM,
        allowed_tools=["rag_search", "web_search"],
        tool_catalogue=tool_catalogue,
    )
