"""Thin client for Gemma models served through the Gemini API.

See https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api — Gemma models
share the Gemini :generateContent endpoint and message format.

Gemma does *not* support the Gemini function-calling schema, so this client
only does plain text completions. Tool calling in this tutorial is driven by
prompting the model to emit a structured JSON block (see `agents/base.py`).
"""
from __future__ import annotations

import asyncio

import httpx

from app.config import settings

_BASE = "https://generativelanguage.googleapis.com/v1beta"


def _to_gemini_contents(messages: list[dict]) -> list[dict]:
    """Map OpenAI-style messages onto the Gemini `contents` array.

    Gemma on the Gemini API does not reliably honor `systemInstruction`
    (some model variants 500 on it), so we merge any system messages into
    the first user message instead.
    """
    system_text: list[str] = []
    contents: list[dict] = []
    for m in messages:
        role = m["role"]
        text = m["content"]
        if role == "system":
            system_text.append(text)
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": text}]})
        else:
            contents.append({"role": "user", "parts": [{"text": text}]})
    if system_text and contents:
        prefix = "\n\n".join(system_text) + "\n\n"
        first_user = next((c for c in contents if c["role"] == "user"), None)
        if first_user is not None:
            first_user["parts"][0]["text"] = prefix + first_user["parts"][0]["text"]
    return contents


async def complete(
    messages: list[dict],
    *,
    temperature: float = 0.2,
    model: str | None = None,
) -> str:
    """Call Gemma on the Gemini API and return the assistant text."""
    model = model or settings.gemma_model
    body: dict = {
        "contents": _to_gemini_contents(messages),
        "generationConfig": {"temperature": temperature},
    }

    url = f"{_BASE}/models/{model}:generateContent"
    # Gemini occasionally returns a 500 "INTERNAL" on long prompts; the same
    # request retried after a short delay usually succeeds. We retry 5xx only.
    last_status = 0
    last_text = ""
    async with httpx.AsyncClient(timeout=60.0) as client:
        for attempt in range(3):
            r = await client.post(
                url,
                params={"key": settings.gemini_api_key},
                json=body,
            )
            if r.status_code < 400:
                data = r.json()
                break
            last_status, last_text = r.status_code, r.text
            if r.status_code < 500:
                break  # client error — retry won't help
            await asyncio.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(
                f"Gemini {last_status} from model {model} after retries: {last_text[:500]}"
            )
        if r.status_code >= 400:
            raise RuntimeError(
                f"Gemini {r.status_code} from model {model}: {r.text[:500]}"
            )

    candidates = data.get("candidates", [])
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    # Gemma 4 emits a reasoning part with `thought: true` plus the answer
    # part. We only want the answer — keep parts where `thought` is falsy.
    answer_parts = [p.get("text", "") for p in parts if not p.get("thought")]
    if answer_parts:
        return "".join(answer_parts)
    # Fallback: some older Gemma variants don't tag thoughts at all.
    return "".join(p.get("text", "") for p in parts)
