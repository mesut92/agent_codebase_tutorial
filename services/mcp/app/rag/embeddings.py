"""Embedding helper backed by an Ollama-served bge-m3 model.

We use Ollama's modern /api/embed endpoint, which accepts a string or list of
strings and returns `embeddings: [[...]]`. bge-m3 produces 1024-dim dense
vectors.
"""
from __future__ import annotations

import httpx

from app.config import settings

# bge-m3 dense output is 1024-dimensional.
EMBED_DIM = 1024


async def embed(text: str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    """Return a single embedding vector for `text`.

    `task_type` is accepted for API compatibility with the previous Gemini
    client; bge-m3 does not distinguish query vs document at the model level,
    so the parameter is ignored.
    """
    url = f"{settings.ollama_url}/api/embed"
    body = {"model": settings.embedding_model, "input": text}
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.post(url, json=body)
        r.raise_for_status()
        data = r.json()
    return data["embeddings"][0]
