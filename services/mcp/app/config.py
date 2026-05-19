"""Environment-driven settings for the MCP server."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    qdrant_url: str
    qdrant_collection: str
    ollama_url: str
    embedding_model: str
    host: str
    port: int


def load_settings() -> Settings:
    return Settings(
        qdrant_url=os.environ.get("QDRANT_URL", "http://qdrant:6333"),
        qdrant_collection=os.environ.get("QDRANT_COLLECTION", "tutorial_docs"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://ollama:11434"),
        embedding_model=os.environ.get("EMBEDDING_MODEL", "bge-m3"),
        host=os.environ.get("MCP_HOST", "0.0.0.0"),
        port=int(os.environ.get("MCP_PORT", "8001")),
    )


settings = load_settings()
