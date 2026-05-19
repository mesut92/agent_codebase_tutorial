# Tests

Two suites, both targeting the **already-running** docker-compose stack:

| File                  | What it proves                                                 | Marker  |
| --------------------- | -------------------------------------------------------------- | ------- |
| `test_mcp_tools.py`   | Each MCP tool works in isolation (calculator, RAG, monitoring) | —       |
| `test_agents.py`      | Prompts route to the right specialist + tool end-to-end        | `e2e`   |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r tests/requirements.txt
docker compose up -d --build       # stack must be healthy first
```

## Running

```bash
pytest                       # everything
pytest -m "not e2e"          # just MCP tool tests (fast, no LLM)
pytest -m e2e                # just agent prompts (slower, billable Gemini)
pytest tests/test_agents.py::test_arithmetic_prompt_invokes_calculator -v
```

Tests skip themselves with a clear message if the API or MCP server isn't
reachable, so a red CI run means a real failure — not a missing stack.

## How the e2e tests verify tool use

The agent loop is non-deterministic, so we can't just assert "the agent
called X". Instead each prompt is rigged so the answer is only producible by
the right tool path:

- **`test_arithmetic_prompt_invokes_calculator`** — asks for `7919 * 6121`.
  Gemma will not produce `48,479,399` reliably without the calculator tool.
- **`test_paper_question_invokes_rag`** — asks about a paper that lives only
  in the seeded PDF; the word "transformer" appearing in the answer means
  RAG retrieval and the Researcher agent both did their job.
- **`test_mixed_prompt_uses_both_specialists`** — combines a fact lookup
  with arithmetic so the Orchestrator has to split the work.

For a more direct view of which tools fired, open the corresponding trace
in Langfuse (<http://localhost:3001>) right after a test runs — every
`tool.<name>` span is logged.
