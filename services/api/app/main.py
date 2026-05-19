"""FastAPI entrypoint.

Exposes an OpenAI-compatible /v1 surface (just enough for Open WebUI):
    GET  /v1/models            — list a single virtual model
    POST /v1/chat/completions  — run the multi-agent orchestrator

There is no streaming. Open WebUI falls back to a single response when the
`stream: true` flag is not honored.
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from pypdf import PdfReader

from app.agents import guardrail, orchestrator
from app import db
from app.config import settings
from app.mcp_client.client import call_tool, list_tools
from app.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from app.tracing import get_client, new_trace, span


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Initialise the chat-history pool on startup, close it on shutdown.
    await db.init()
    yield
    await db.close()


app = FastAPI(title="Multi-Agent Tutorial API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
async def models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": "multi-agent",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "tutorial",
            }
        ],
    }


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(req: ChatCompletionRequest) -> ChatCompletionResponse:
    user_message = next(
        (m.content for m in reversed(req.messages) if m.role == "user"),
        "",
    )

    trace = new_trace("chat_completion", user_message)
    refused = False
    refusal_reason: str | None = None
    try:
        # 1. Guardrail — short-circuit out-of-domain questions before they
        #    can spend an orchestrator + specialist + tool round trip.
        with span(trace, "guardrail", input_data=user_message) as gs:
            allowed, refusal = await guardrail.check(user_message)
            gs.update(output={"allowed": allowed, "refusal": refusal})

        if not allowed:
            answer = refusal
            refused = True
            refusal_reason = refusal
        else:
            tool_catalogue = await list_tools()
            answer = await orchestrator.run(user_message, tool_catalogue, trace)
        trace.update(output=answer)
    finally:
        get_client().flush()

    # Persist to chat-db. Failures are swallowed inside db.record(), so this
    # cannot fail the user-facing chat endpoint.
    await db.record(
        user_message=user_message,
        answer=answer,
        refused=refused,
        refusal_reason=refusal_reason,
        trace_id=getattr(trace, "id", None),
        model=req.model or settings.gemma_model,
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=req.model or settings.gemma_model,
        choices=[ChatChoice(message=ChatMessage(role="assistant", content=answer))],
    )


@app.get("/history")
async def history(limit: int = 20) -> dict:
    """Return the most recent chats. Useful for auditing what the assistant
    has been asked and how the guardrail decided. Cross-reference `trace_id`
    in Langfuse for the full span tree."""
    limit = max(1, min(limit, 100))
    return {"chats": await db.recent(limit)}


@app.post("/admin/ingest-pdf")
async def ingest_pdf(file: UploadFile = File(...)) -> dict:
    """Extract text from an uploaded PDF and push it through the MCP RAG tool.

    Chunking lives on the MCP side (`rag_ingest_document`) so that the same
    chunker handles both startup-seeded files and uploads.

    Try it from the host with:
        curl -F file=@paper.pdf http://localhost:8000/admin/ingest-pdf
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="expected a .pdf upload")

    raw = await file.read()
    try:
        reader = PdfReader(BytesIO(raw))
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"could not parse PDF: {e}")

    if not text.strip():
        raise HTTPException(status_code=422, detail="no extractable text in PDF")

    result = await call_tool(
        "rag_ingest_document",
        {"text": text, "source": file.filename},
    )
    return {
        "filename": file.filename,
        "pages": len(reader.pages),
        "characters": len(text),
        "mcp_result": result,
    }
