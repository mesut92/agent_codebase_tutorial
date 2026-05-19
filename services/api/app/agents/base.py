"""Base ReAct-style agent.

Gemma on the Gemini API does not implement native function calling, so we
emulate it with a strict JSON protocol. On each turn the agent must reply
with exactly one of:

    {"thought": "...", "action": {"tool": "<name>", "args": {...}}}
    {"thought": "...", "final": "<answer>"}

Any other output is fed back to the model as an error so it can retry.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.llm.gemma import complete
from app.mcp_client.client import call_tool
from app.tracing import span

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _parse(reply: str) -> dict[str, Any]:
    """Pull the first JSON object out of the model reply."""
    match = _JSON_BLOCK.search(reply)
    if not match:
        raise ValueError("no JSON object found in reply")
    return json.loads(match.group(0))


@dataclass
class Agent:
    name: str
    system_prompt: str
    allowed_tools: list[str]
    tool_catalogue: list[dict[str, Any]]
    max_steps: int = 6
    history: list[dict[str, str]] = field(default_factory=list)

    def _tools_block(self) -> str:
        visible = [t for t in self.tool_catalogue if t["name"] in self.allowed_tools]
        lines = []
        for t in visible:
            schema = json.dumps(t["input_schema"])
            lines.append(f"- {t['name']}: {t['description']} | args schema: {schema}")
        return "\n".join(lines) if lines else "(no tools available)"

    def _build_messages(self, task: str) -> list[dict[str, str]]:
        system = (
            f"{self.system_prompt}\n\n"
            "You operate in a strict loop. Each turn, reply with ONE JSON object:\n"
            '  {"thought": "...", "action": {"tool": "<name>", "args": {...}}}\n'
            "or, when finished:\n"
            '  {"thought": "...", "final": "<answer>"}\n\n'
            f"Tools you may call:\n{self._tools_block()}\n\n"
            "Rules: emit only the JSON object — no prose, no markdown fences."
        )
        msgs = [{"role": "system", "content": system}]
        msgs.append({"role": "user", "content": task})
        msgs.extend(self.history)
        return msgs

    async def run(self, task: str, trace) -> str:
        """Run the ReAct loop until the agent emits a `final` answer."""
        self.history = []
        for step in range(self.max_steps):
            with span(trace, f"{self.name}.step.{step}") as s:
                reply = await complete(self._build_messages(task))
                s.update(output=reply)

            try:
                parsed = _parse(reply)
            except (ValueError, json.JSONDecodeError) as e:
                self.history.append({"role": "assistant", "content": reply})
                self.history.append(
                    {"role": "user", "content": f"Parse error: {e}. Reply with one JSON object only."}
                )
                continue

            if "final" in parsed:
                return str(parsed["final"])

            action = parsed.get("action") or {}
            tool = action.get("tool")
            args = action.get("args") or {}
            if tool not in self.allowed_tools:
                self.history.append({"role": "assistant", "content": reply})
                self.history.append(
                    {"role": "user", "content": f"Tool '{tool}' is not allowed. Allowed: {self.allowed_tools}"}
                )
                continue

            with span(trace, f"tool.{tool}", input_data=args) as s:
                observation = await call_tool(tool, args)
                s.update(output=observation)

            self.history.append({"role": "assistant", "content": reply})
            self.history.append({"role": "user", "content": f"Observation:\n{observation}"})

        return "Step budget exhausted before reaching a final answer."
