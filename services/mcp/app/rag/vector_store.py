"""Qdrant wrapper used by the rag_* MCP tools."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from app.config import settings
from app.rag.embeddings import EMBED_DIM, embed

_client: AsyncQdrantClient | None = None


def _get_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        _client = AsyncQdrantClient(url=settings.qdrant_url)
    return _client


async def ensure_collection() -> None:
    client = _get_client()
    existing = {c.name for c in (await client.get_collections()).collections}
    if settings.qdrant_collection in existing:
        return
    await client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qm.VectorParams(size=EMBED_DIM, distance=qm.Distance.COSINE),
    )


@dataclass
class Hit:
    score: float
    text: str
    source: str


async def upsert(text: str, source: str) -> str:
    await ensure_collection()
    vector = await embed(text, task_type="RETRIEVAL_DOCUMENT")
    point_id = str(uuid.uuid4())
    await _get_client().upsert(
        collection_name=settings.qdrant_collection,
        points=[
            qm.PointStruct(
                id=point_id,
                vector=vector,
                payload={"text": text, "source": source},
            )
        ],
    )
    return point_id


async def search(query: str, *, limit: int = 4) -> list[Hit]:
    await ensure_collection()
    vector = await embed(query, task_type="RETRIEVAL_QUERY")
    results = await _get_client().search(
        collection_name=settings.qdrant_collection,
        query_vector=vector,
        limit=limit,
    )
    return [
        Hit(
            score=r.score,
            text=(r.payload or {}).get("text", ""),
            source=(r.payload or {}).get("source", "unknown"),
        )
        for r in results
    ]


# Chunking parameters mirror app.rag.ingest so behaviour is identical whether
# a document arrives via the startup seed or the /admin/ingest-pdf endpoint.
_CHUNK_CHARS = 800
_CHUNK_OVERLAP = 100


def _chunk(text: str) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + _CHUNK_CHARS, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - _CHUNK_OVERLAP
    return chunks


async def ingest_document(text: str, source: str) -> int:
    """Chunk a long document and upsert each chunk. Returns chunk count."""
    if not text.strip():
        return 0
    n = 0
    for chunk in _chunk(text):
        await upsert(chunk, source=source)
        n += 1
    return n


async def status() -> dict:
    """Return collection-level health/size info for monitoring."""
    client = _get_client()
    collections = [c.name for c in (await client.get_collections()).collections]
    out: dict = {
        "qdrant_url": settings.qdrant_url,
        "collections": collections,
        "active_collection": settings.qdrant_collection,
    }
    if settings.qdrant_collection in collections:
        info = await client.get_collection(settings.qdrant_collection)
        out.update(
            {
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
                "indexed_vectors_count": info.indexed_vectors_count,
                "segments_count": info.segments_count,
                "status": str(info.status),
                "optimizer_status": str(info.optimizer_status),
            }
        )
    return out
