"""Coder agent — handles arithmetic and small computations."""
from __future__ import annotations

from typing import Any

from app.agents.base import Agent

SYSTEM = (
    "You are the Coder. You handle anything numeric or computational — "
    "use the calculator tool for arithmetic instead of doing it in your head."
)


def build(tool_catalogue: list[dict[str, Any]]) -> Agent:
    return Agent(
        name="coder",
        system_prompt=SYSTEM,
        allowed_tools=["calculator"],
        tool_catalogue=tool_catalogue,
    )
