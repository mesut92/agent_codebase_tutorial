# CLAUDE.md

Context for Claude (or any AI assistant) when extending this multi-agent
codebase or using it as a template for a new agent project. Read this
before making non-trivial changes.

## What this project is

A working multi-agent system, deliberately small enough to fit in one
person's head. FastAPI orchestrator + MCP tool server + Qdrant (RAG) +
Ollama (embeddings) + Langfuse (tracing) + Postgres (chat history) + Open
WebUI (chat front-end), wired together by one `docker-compose.yml`.

The point of the codebase is the architecture, not the LLM. Every design
decision is in service of "swap any one piece without rewriting the others".

## How to run

```bash
cp .env.example .env       # add GEMINI_API_KEY
docker compose up --build
```

Then:
- Chat:        http://localhost:3000 (Open WebUI, model = `multi-agent`)
- Traces:      http://localhost:3000 → Langfuse
- Qdrant UI:   http://localhost:6333/dashboard
- History:     `curl http://localhost:8000/history?limit=10 | jq`
- Tests:       `pip install -r tests/requirements.txt && pytest`

## Architecture in one paragraph

A user message hits FastAPI's OpenAI-compatible `/v1/chat/completions`. It
passes through a one-call **guardrail** that classifies in-domain vs out.
If allowed, the **Orchestrator** plans a small JSON subtask list and
dispatches each subtask to a specialist (**Researcher** or **Coder**).
Specialists run a ReAct loop: think → pick a tool → call MCP → observe.
Tools (`calculator`, `web_search`, `rag_search`, `rag_ingest`,
`rag_ingest_document`, `qdrant_status`) live on a FastMCP server reached
over Streamable HTTP. RAG embeddings come from a local `bge-m3` via Ollama
and land in Qdrant. Every step (guardrail, plan, agent, tool, synthesis)
is a Langfuse span. The final answer + Langfuse trace id is written to
`chat-db` (Postgres) before returning.

## Layout

```
services/
├── api/                          # FastAPI multi-agent service
│   └── app/
│       ├── agents/
│       │   ├── base.py           # ReAct loop, JSON-protocol tool calls
│       │   ├── orchestrator.py   # plans, never calls tools
│       │   ├── researcher.py     # rag_search + web_search
│       │   ├── coder.py          # calculator only
│       │   └── guardrail.py      # one Gemma call before the orchestrator
│       ├── llm/gemma.py          # Gemini-API wrapper with 5xx retry
│       ├── mcp_client/client.py  # Streamable-HTTP MCP client
│       ├── db.py                 # Postgres pool + chats table
│       ├── tracing.py            # Langfuse setup
│       ├── schemas.py            # /v1 request/response Pydantic models
│       └── main.py               # /health, /v1/*, /admin/ingest-pdf, /history
└── mcp/                          # FastMCP tool server
    └── app/
        ├── server.py             # registers tools with @mcp.tool()
        ├── tools/                # calculator, web_search
        ├── rag/                  # qdrant + bge-m3 embeddings + ingest
        ├── config.py
        └── data/sample_docs/     # seeded into Qdrant on startup
tests/
  test_mcp_tools.py               # direct tool calls (fast, no LLM)
  test_agents.py                  # e2e prompts through /v1, marked `e2e`
  conftest.py                     # fixtures that auto-skip if stack is down
docker-compose.yml                # everything
```

## Core rules

These are the rules the codebase enforces. Break one and the design
starts to leak.

1. **One agent, one file, one role.** New agent → new module in
   `agents/`. The Orchestrator only plans and synthesizes; it never
   calls a tool. Each specialist owns a small `allowed_tools` list.
2. **Tools live behind MCP, not Python imports.** The agent service
   never imports a tool module. It calls MCP. New capability → new
   `@mcp.tool()` registration on the MCP server. The agent picks it up
   from `list_tools()` at request time.
3. **RAG is just another tool.** There is no special RAG path.
   `rag_search` and `rag_ingest_document` are MCP tools alongside
   `calculator`. Same protocol, same trace, same allowlist.
4. **Every dependency is a container.** Vector DB, embedding model, LLM
   gateway, observability, chat history, UI — each is its own service in
   `docker-compose.yml`. If you reach for a Python library where a
   container exists, ask why.
5. **Wrap every step in a Langfuse span.** Guardrail, plan, agent step,
   tool call, synthesis. If a behaviour is not in a span, it cannot be
   debugged after the fact.
6. **Guardrail before orchestrator, fail-open.** The domain gate is one
   small Gemma call. If it errors or returns junk, the request falls
   through to the orchestrator. The decision is traced; over- or
   under-blocking shows up in Langfuse.
7. **Tests run against the live stack, no mocks.** MCP-direct suite for
   tool correctness; agent e2e suite with prompts engineered so the
   right answer is unreachable without the right tool path.
8. **Audit writes never block the chat.** `db.record()` swallows
   exceptions. A chat-db outage costs you history rows, not chat
   availability.

## Common tasks

### Add a new tool

1. Create `services/mcp/app/tools/<tool>.py` with a plain async function.
2. Register it in `services/mcp/app/server.py`:
   ```python
   @mcp.tool()
   async def my_tool(query: str) -> str:
       """One-line description; the model reads this verbatim."""
       return await ...
   ```
3. Decide which agent(s) get access — add the tool name to the
   specialist's `allowed_tools` in `services/api/app/agents/<agent>.py`.
4. Rebuild only the mcp service: `docker compose up -d --build mcp`.
   The api picks up the new tool on the next request via `list_tools()`.

### Add a new agent

1. Copy `agents/researcher.py` to `agents/<name>.py`, adjust `SYSTEM` and
   `allowed_tools`.
2. Register the builder in `agents/orchestrator.py`'s `builders` map.
3. Mention the new role in `PLAN_SYSTEM` so the orchestrator knows when
   to route to it.
4. Rebuild api: `docker compose up -d --build api`.

### Tighten the domain

Override `GUARDRAIL_DOMAIN` in `.env`. Example:

```
GUARDRAIL_DOMAIN="The assistant only answers questions about PostgreSQL internals and the seeded changelog."
```

The default is in `services/api/app/agents/guardrail.py` if you want to
read it.

### Ingest a new PDF

```bash
curl -F file=@paper.pdf http://localhost:8000/admin/ingest-pdf
```

The API extracts text with `pypdf`, hands it to MCP `rag_ingest_document`,
which chunks and upserts into Qdrant. The same chunker is used for the
startup seed in `services/mcp/data/sample_docs/`.

### Inspect what's been asked

```bash
curl 'http://localhost:8000/history?limit=20' | jq
```

Each row carries the Langfuse `trace_id` — paste it into the Langfuse UI
to see the full span tree (guardrail decision, agent plan, tool calls,
synthesis).

## Gotchas (lessons paid for)

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: mcp.client.streamable_http` | `mcp` pinned too low | Use `mcp>=1.13` |
| `pydantic conflicting deps` on `pip install` | `mcp 1.13` needs `pydantic>=2.11` | Pin `pydantic==2.11.x` |
| `uvicorn conflicting deps` | `mcp 1.13` needs `uvicorn>=0.31.1` | Pin `uvicorn>=0.32` |
| MCP crash-loop on startup | Ollama still pulling bge-m3 on first boot | `ingest_directory` is wrapped in try/except in `server.py`; restart MCP once `ollama-pull` exits |
| Qdrant 4xx on upsert after embed-model change | Collection dim mismatch | `docker compose down -v` to wipe `qdrant_data`, restart |
| Gemma returns reasoning + answer concatenated | Gemma 4 emits a part with `thought: true` plus an answer part | `gemma.py` filters out `thought: true` parts |
| Random `500 INTERNAL` from Gemini | Transient upstream | `gemma.py` retries 5xx with backoff (3 attempts) |
| Gemma 500 on long prompts when `systemInstruction` is set | Gemma on the Gemini API doesn't reliably honor `systemInstruction` | Merge system text into the first user message (already done in `_to_gemini_contents`) |
| API key leaks in error logs | `httpx.raise_for_status` includes the request URL with `?key=...` | We never call `raise_for_status` directly in `gemma.py`; we raise a clean `RuntimeError` with the response body only |
| chat-db init failed in api logs | api raced chat-db startup | `db.init()` is fail-open; restart api once chat-db is `pg_isready` |
| pytest collection error: "no module named 'tests'" | `tests/` is not a package | Don't import across test files; use fixtures instead |
| pytest-asyncio ScopeMismatch | `scope="session"` on an async fixture | Drop the scope (function-scoped is fine for these tests) |

## Don't do this

- Don't import a tool module from agent code. Tools belong on the MCP
  server, behind the protocol.
- Don't add a `systemInstruction` field to Gemma calls — merge into the
  user message instead.
- Don't fail-close the guardrail on transient errors. The chat must keep
  working when the gate flakes; visibility is in the Langfuse span.
- Don't mock the MCP server in tests. The whole point of MCP is the
  wire; mocks would hide every interesting bug.
- Don't make chat persistence synchronous-critical. If `chat-db` goes
  down, the chat endpoint must still return 200.
- Don't add features to `agents/base.py` that only one agent needs.
  Specialise in the specialist file.
- Don't tag tools with cute names like `super_search_v2`. The agent reads
  the description as instructions — be literal.
- Don't share databases between apps. `langfuse-db` is for Langfuse;
  `chat-db` is for our chats. Don't merge them.

## When in doubt

- "Should this be a new agent or a tool?" — almost always a tool. Agents
  are expensive (multiple LLM calls); tools are cheap.
- "Where do I trace this?" — wrap it in `span(trace, "name")` in
  `tracing.py`. If it's not in a span, you can't debug it.
- "Should I retry?" — only on 5xx. Never on 4xx; 4xx means the request
  itself is wrong and retrying just delays the real fix.
- "Can I add a Python library for X instead of a container?" — if X has
  state or talks to the network, prefer a container.

## Out of scope for this codebase

This is a teaching repo, not a production deployment. If you're
productionising, you'll want:

- Real auth on `/admin/*` and `/history`
- Rate limits per user (token + request)
- Prompt-injection defences (the guardrail catches topic, not
  jailbreaks)
- Cost caps (`max_steps` is a loop bound, not a $-budget)
- Langfuse v3 with ClickHouse/Redis for serious volume
- Postgres with HA / point-in-time recovery for `chat-db`
- Secrets in a manager (Vault, AWS SSM), not `.env`

When extending toward production, add these one at a time. Don't try to
"productionise the whole thing" in one PR — the discipline is in keeping
each change visible.
