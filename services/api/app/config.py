"""Runtime configuration read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemma_model: str
    mcp_url: str
    langfuse_host: str
    langfuse_public_key: str
    langfuse_secret_key: str
    chat_db_url: str


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.environ["GEMINI_API_KEY"],
        gemma_model=os.environ.get("GEMMA_MODEL", "gemma-3-27b-it"),
        mcp_url=os.environ.get("MCP_URL", "http://mcp:8001/mcp"),
        langfuse_host=os.environ.get("LANGFUSE_HOST", "http://langfuse:3000"),
        langfuse_public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
        langfuse_secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
        chat_db_url=os.environ.get(
            "CHAT_DB_URL", "postgres://chat:chat@chat-db:5432/chat"
        ),
    )


settings = load_settings()
