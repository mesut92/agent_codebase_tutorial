# Multi-Agent Tutorial

> **Building your own agent project?**
> Read [`HELP_to_BUILD_an_AGENT_SYSTEM.md`](./HELP_to_BUILD_an_AGENT_SYSTEM.md)
> first. It captures the architectural rules, common tasks, and every
> gotcha paid for while putting this stack together — drop it next to
> Claude (or any AI assistant) and they'll extend the codebase without
> breaking the design.

A small, fully containerised multi-agent system intended as a teaching
example. The pieces correspond one-to-one to `plan.txt`:

| Concern                  | Component                                          |
| ------------------------ | -------------------------------------------------- |
| Backend                  | FastAPI service (`services/api`)                   |
| UI                       | Open WebUI                                         |
| Tool hosting             | MCP server (`services/mcp`) over Streamable HTTP   |
| RAG                      | Qdrant + bge-m3 (Ollama) embeddings as MCP tools   |
| LLM                      | Gemma served by the Gemini API                     |
| Observability            | Langfuse (+ Postgres)                              |
| Chat history             | Postgres (`chat-db`), one row per request          |
| Orchestration            | docker-compose                                     |

## Architecture

```
                    ┌──────────────┐
              chat  │  Open WebUI  │  :3000
                    └──────┬───────┘
                           │ OpenAI-compatible
                           ▼
                    ┌──────────────┐         ┌─────────────────────┐
                    │   FastAPI    │ traces  │      Langfuse       │ :3001
                    │   (api)      ├────────►│   (+ Postgres)      │
                    │  :8000       │         └─────────────────────┘
                    └──────┬───────┘
                           │ MCP (Streamable HTTP)
                           ▼
                    ┌──────────────┐         ┌─────────────────────┐
                    │  MCP server  │  RAG    │       Qdrant        │ :6333
                    │   :8001      ├────────►│   tutorial_docs     │
                    └──────────────┘         └─────────────────────┘
                           │
                           ▼  Gemma / embeddings
                  Gemini API (ai.google.dev)
```

## Quick start

1. Create your `.env` from the template and add a Gemini API key (get one at
   <https://aistudio.google.com/app/apikey>):

   ```bash
   cp .env.example .env
   $EDITOR .env
   ```

2. Bring everything up:

   ```bash
   docker compose up --build
   ```

3. Open the UIs:

   - **Open WebUI** — <http://localhost:3000> — pick the `multi-agent` model
     and chat.
   - **Langfuse** — <http://localhost:3001> — log in with the credentials
     from `.env`; every chat shows up as a trace with nested agent and tool
     spans.
   - **Qdrant dashboard** — <http://localhost:6333/dashboard>.

## How a single request flows

1. Open WebUI POSTs `/v1/chat/completions` to the FastAPI service.
2. The FastAPI service opens a Langfuse trace and asks the **Orchestrator**
   to plan. The orchestrator returns a small JSON plan of subtasks routed to
   the **Researcher** or **Coder**.
3. Each specialist runs a ReAct-style loop: think → choose a tool → call MCP
   → observe → repeat. Tools live on the MCP server.
4. The orchestrator synthesises the specialists' results into a final
   answer. The full trace lands in Langfuse.

## Layout

```
.
├── docker-compose.yml         # all services
├── .env.example
├── services/
│   ├── api/                   # FastAPI + agents + MCP client
│   │   └── app/
│   │       ├── main.py        # /v1/chat/completions
│   │       ├── agents/        # orchestrator + researcher + coder
│   │       ├── llm/gemma.py   # Gemini API wrapper
│   │       ├── mcp_client/    # MCP Streamable-HTTP client
│   │       └── tracing.py     # Langfuse setup
│   └── mcp/                   # MCP tool server
│       └── app/
│           ├── server.py      # registers tools, runs FastMCP
│           ├── tools/         # calculator, web_search
│           ├── rag/           # Qdrant + Gemini embeddings
│           └── data/sample_docs/   # seeded into Qdrant at startup
```

## Ingesting your own PDFs

The API service exposes an upload endpoint that extracts text from a PDF and
hands it to the MCP `rag_ingest_document` tool, which chunks and upserts into
Qdrant:

```bash
curl -F file=@paper.pdf http://localhost:8000/admin/ingest-pdf
```

The response reports how many pages were read and how many chunks landed in
the vector store.

## Monitoring Qdrant

The MCP server exposes a `qdrant_status` tool that returns the current
collection size, segment count, and optimizer state. Call it directly over
MCP, or add it to an agent's `allowed_tools` so the user can ask the chat
"how many documents are in the knowledge base?". Raw shape:

```bash
curl http://localhost:6333/collections/tutorial_docs   # Qdrant native
# — or, through the agent stack, just ask the chat to call qdrant_status.
```

## Chat history

Every completed `/v1/chat/completions` request is persisted to a dedicated
Postgres (`chat-db`, not the Langfuse DB) as one row in the `chats` table:
user message, final answer, whether the guardrail refused it, and the
Langfuse `trace_id` so a chat row cross-references 1:1 with a trace.

```bash
curl http://localhost:8000/history?limit=10 | jq
```

The write is fire-and-forget inside `db.record()` — if `chat-db` is down
the user-facing chat endpoint still works, only the audit row is dropped
(with a log line). The connection pool lives in `services/api/app/db.py`
and is opened in the FastAPI lifespan handler.

## Guardrails

Before the orchestrator runs, every `/v1/chat/completions` request passes
through a domain gate (`services/api/app/agents/guardrail.py`). The gate
sends one classifier call to Gemma asking "is this in-domain?" — if not,
the assistant returns a refusal and never spins up a tool call.

The domain description lives in the `GUARDRAIL_DOMAIN` environment variable
(falling back to a sensible default that matches the seeded knowledge
base). Scope each deployment by overriding it in `.env`:

```bash
GUARDRAIL_DOMAIN="The assistant only answers questions about Postgres internals."
```

The gate is **fail-open**: if Gemma errors or returns junk, the request
falls through to the orchestrator. The decision lands in Langfuse as a
`guardrail` span, so any silent over- or under-blocking is visible in the
trace.

Other guardrails baked into the codebase:

| Mechanism                 | Where                                         |
| ------------------------- | --------------------------------------------- |
| `max_steps = 6` on the ReAct loop | `services/api/app/agents/base.py`     |
| Per-agent `allowed_tools` | `agents/researcher.py`, `agents/coder.py`     |
| Strict JSON parsing       | `agents/base.py`                              |
| AST-sandboxed calculator  | `services/mcp/app/tools/calculator.py`        |
| Bounded retry on Gemini 5xx | `services/api/app/llm/gemma.py`             |
| Pydantic schemas at the edges | `services/api/app/schemas.py`, `main.py`  |

## Adding a tool

1. Drop a new module in `services/mcp/app/tools/`.
2. Register it with a `@mcp.tool()` decorator inside
   `services/mcp/app/server.py`.
3. Rebuild the MCP container; the orchestrator picks it up automatically
   the next request — no API changes needed.

## Adding an agent

1. Copy `services/api/app/agents/researcher.py` and adjust `SYSTEM` plus
   `allowed_tools`.
2. Register the new builder inside the `builders` map in
   `services/api/app/agents/orchestrator.py`.
3. Mention the new role in the orchestrator's planning prompt so it knows
   when to route to it.

## Notes

- **Gemma + function calling.** Gemma on the Gemini API does not implement
  native function-calling, so the agents emit tool calls as JSON objects and
  the loop in `agents/base.py` parses them. If you switch to a Gemini model,
  you can wire in native tool calls.
- **Langfuse v2** is used to keep the stack small. v3 needs ClickHouse,
  Redis, and S3; v2 only needs Postgres.
- **Streaming** is not implemented. Open WebUI tolerates non-streaming
  responses just fine.
```
