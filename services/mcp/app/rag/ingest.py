"""Ingest helper.

On server startup we walk /app/data/sample_docs and push each chunked file
into Qdrant so the rag_search tool has something to return out of the box.

Supported file types: .md (read as plain UTF-8) and .pdf (text extracted
page-by-page via pypdf).
"""
from __future__ import annotations

import logging
from pathlib import Path

from pypdf import PdfReader

from app.rag.vector_store import upsert

log = logging.getLogger(__name__)

# Naive fixed-size chunking. Good enough for tutorial-scale documents.
CHUNK_CHARS = 800
CHUNK_OVERLAP = 100


def _chunk(text: str) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def _read(file: Path) -> str:
    if file.suffix.lower() == ".pdf":
        reader = PdfReader(str(file))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    return file.read_text(encoding="utf-8")


async def ingest_directory(path: Path) -> int:
    if not path.exists():
        log.info("No sample doc directory at %s; skipping ingest", path)
        return 0
    n = 0
    for file in sorted(path.iterdir()):
        if file.suffix.lower() not in {".md", ".pdf"}:
            continue
        text = _read(file)
        if not text.strip():
            log.warning("Skipping %s — no extractable text", file.name)
            continue
        for chunk in _chunk(text):
            await upsert(chunk, source=file.name)
            n += 1
        log.info("Ingested %s", file.name)
    return n
