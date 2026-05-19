"""Orchestrator — plans the work and dispatches subtasks to specialist agents.

The orchestrator itself does not call tools. It produces a routing decision
in JSON, the specialist agents do the actual tool use, and the orchestrator
composes a final answer from their results.
"""
from __future__ import annotations

import json
from typing import Any

from app.agents import coder, researcher
from app.agents.base import _parse
from app.llm.gemma import complete
from app.tracing import span

PLAN_SYSTEM = (
    "You are the Orchestrator of a multi-agent system. The user asks a "
    "question; you break it into subtasks and route each to a specialist:\n"
    "  - researcher: factual / knowledge / web lookup\n"
    "  - coder: arithmetic / numeric computation\n\n"
    "Reply with ONE JSON object only:\n"
    '  {"plan": [{"agent": "researcher"|"coder", "task": "..."}], '
    '"final_prompt": "How to combine the subtask answers"}\n'
    "Keep the plan minimal — usually 1 or 2 subtasks."
)

SYNTH_SYSTEM = (
    "You are the Orchestrator composing the final user-facing answer from "
    "subtask results. Be direct and concise."
)


async def run(user_message: str, tool_catalogue: list[dict[str, Any]], trace) -> str:
    # Step 1 — planning.
    with span(trace, "orchestrator.plan") as s:
        plan_reply = await complete(
            [
                {"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": user_message},
            ]
        )
        s.update(output=plan_reply)

    try:
        plan = _parse(plan_reply)
    except (ValueError, json.JSONDecodeError):
        # Fall back to a single researcher pass.
        plan = {
            "plan": [{"agent": "researcher", "task": user_message}],
            "final_prompt": "Answer the user using the subtask result.",
        }

    # Step 2 — dispatch.
    builders = {"researcher": researcher.build, "coder": coder.build}
    results: list[dict[str, str]] = []
    for item in plan.get("plan", []):
        agent_name = item.get("agent")
        task = item.get("task", "")
        builder = builders.get(agent_name)
        if builder is None:
            results.append({"agent": agent_name or "?", "task": task, "result": "(unknown agent)"})
            continue
        with span(trace, f"agent.{agent_name}", input_data=task) as s:
            agent = builder(tool_catalogue)
            answer = await agent.run(task, trace)
            s.update(output=answer)
        results.append({"agent": agent_name, "task": task, "result": answer})

    # Step 3 — synthesis.
    synth_user = (
        f"Original question:\n{user_message}\n\n"
        f"Subtask results:\n{json.dumps(results, indent=2)}\n\n"
        f"Instruction: {plan.get('final_prompt', 'Compose the final answer.')}"
    )
    with span(trace, "orchestrator.synthesize") as s:
        final = await complete(
            [
                {"role": "system", "content": SYNTH_SYSTEM},
                {"role": "user", "content": synth_user},
            ]
        )
        s.update(output=final)
    return final.strip()
