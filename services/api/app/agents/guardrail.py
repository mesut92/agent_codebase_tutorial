"""Domain guardrail.

Runs before the orchestrator. Classifies the user's message as in-domain or
out-of-domain using a small Gemma call. If out-of-domain, the assistant
short-circuits with a polite refusal and never touches a tool.

Design notes:

- The domain description is read from $GUARDRAIL_DOMAIN so each deployment
  can scope itself without code changes. The default matches the seeded
  knowledge base (ML / Transformer literature) plus arithmetic and general
  technical lookups.
- Fail-open: if the gate LLM errors or returns unparseable output, we let
  the request through. The Langfuse span records what the gate *did* output
  so a silent-failure mode is still visible — but a flaky gate doesn't
  block the whole assistant.
"""
from __future__ import annotations

import json
import logging
import os
import re

from app.llm.gemma import complete

log = logging.getLogger(__name__)

_JSON = re.compile(r"\{.*\}", re.DOTALL)

_DEFAULT_DOMAIN = (
    "The assistant answers questions about: the seeded knowledge base "
    "(machine-learning papers, especially the Transformer and Attention "
    "literature), mathematics and arithmetic, technical facts retrievable "
    "via web search, and meta-questions about how the assistant itself works."
)

_SYSTEM_TEMPLATE = """\
You are the domain gate for a multi-agent research assistant.

IN-DOMAIN — allow:
{domain}

OUT-OF-DOMAIN — refuse:
- Medical, legal, financial, or psychological advice
- Personal opinions, relationship advice, life coaching
- Hateful, sexual, violent, illegal, or self-harm content
- Anything outside the in-domain description above

Classify the user message. Reply with exactly ONE JSON object — no prose,
no markdown fences:
  {{"allowed": true}}
  {{"allowed": false, "reason": "<one short user-facing sentence>"}}
"""

_FALLBACK_REFUSAL = (
    "That question is outside what I'm set up to help with. "
    "Try asking about the knowledge base, a math problem, or a technical lookup."
)


async def check(user_message: str) -> tuple[bool, str]:
    """Return ``(allowed, refusal)``.

    When ``allowed`` is True, ``refusal`` is empty and the orchestrator
    should run normally. When False, ``refusal`` is the user-facing message
    the assistant should send back instead of running the agent loop.
    """
    if not user_message.strip():
        return True, ""

    domain = os.environ.get("GUARDRAIL_DOMAIN", _DEFAULT_DOMAIN)
    try:
        reply = await complete(
            [
                {"role": "system", "content": _SYSTEM_TEMPLATE.format(domain=domain)},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
        )
    except Exception:
        log.exception("guardrail LLM call failed; failing open")
        return True, ""

    match = _JSON.search(reply)
    if not match:
        log.warning("guardrail reply was not parseable JSON: %r", reply[:200])
        return True, ""
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        log.warning("guardrail JSON decode failed: %r", reply[:200])
        return True, ""

    if parsed.get("allowed"):
        return True, ""
    reason = (parsed.get("reason") or "").strip() or _FALLBACK_REFUSAL
    return False, reason
