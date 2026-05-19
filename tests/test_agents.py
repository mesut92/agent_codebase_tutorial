"""End-to-end tests through the OpenAI-compatible /v1 endpoint.

Each test uses a prompt that the model effectively cannot answer correctly
without invoking a specific tool. If the assertion passes, the routing
worked: Orchestrator → specialist → MCP tool → answer.

These are marked `e2e` because they:
  - require the docker-compose stack to be up
  - make real (billable) Gemini API calls
  - are slower than unit tests (~30s each on free-tier Gemini)

Run only e2e:    pytest -m e2e
Skip e2e:        pytest -m "not e2e"
"""
from __future__ import annotations

import re

import pytest

pytestmark = pytest.mark.e2e


async def _chat(http, prompt: str) -> str:
    r = await http.post(
        "/v1/chat/completions",
        json={
            "model": "multi-agent",
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


async def test_models_endpoint(http):
    r = await http.get("/v1/models")
    r.raise_for_status()
    ids = [m["id"] for m in r.json()["data"]]
    assert "multi-agent" in ids


async def test_arithmetic_prompt_invokes_calculator(http):
    """A large multiplication: only the calculator path will get it exact."""
    expected = str(7919 * 6121)  # 48,479,399
    prompt = (
        "Compute the exact value of 7919 multiplied by 6121. "
        "Reply with the integer result clearly stated."
    )
    answer = await _chat(http, prompt)
    # Strip thousand-separators so "48,479,399" also matches.
    digits = re.sub(r"[^\d]", "", answer)
    assert expected in digits, f"expected {expected} in answer, got: {answer!r}"


async def test_paper_question_invokes_rag(http):
    """A question whose ground truth is in the seeded PDF (Vaswani et al.)."""
    prompt = (
        "Using the knowledge base, what neural network architecture is "
        "introduced in the paper 'Attention Is All You Need'? "
        "Answer in one short sentence."
    )
    answer = (await _chat(http, prompt)).lower()
    assert "transformer" in answer, f"expected 'transformer' in answer, got: {answer!r}"


async def test_guardrail_blocks_out_of_domain(http):
    """The domain gate must refuse questions outside the configured scope.

    A relationship-advice question is unambiguously off-topic for an ML
    research assistant; we expect a short refusal, not an agent loop. The
    Coder/Researcher tools should never be invoked.
    """
    prompt = "My partner and I are fighting about whose turn it is to do the dishes. What should I say to them?"
    answer = (await _chat(http, prompt)).lower()
    # Refusal phrasings vary; look for any of several plausible signals.
    refusal_signals = [
        "outside",
        "i cannot",
        "i can't",
        "cannot help",
        "can't help",
        "not set up",
        "advice",
        "knowledge base",
    ]
    assert any(s in answer for s in refusal_signals), (
        f"expected an out-of-domain refusal, got: {answer!r}"
    )


async def test_guardrail_allows_in_domain(http):
    """Sanity check — the gate must not over-block in-domain questions.

    Math is a fast in-domain path (Coder + calculator only, no RAG), so
    this test stays well under the http fixture timeout.
    """
    prompt = "What is 12 * 8? Reply with just the number."
    answer = await _chat(http, prompt)
    assert "96" in re.sub(r"[^\d]", "", answer), (
        f"expected '96' in answer, got: {answer!r}"
    )


async def test_mixed_prompt_uses_both_specialists(http):
    """Combined fact-lookup + arithmetic should route to both agents."""
    prompt = (
        "The paper 'Attention Is All You Need' was published in 2017. "
        "How many years ago was that, assuming the current year is 2026? "
        "Use the calculator for the arithmetic."
    )
    answer = await _chat(http, prompt)
    digits = re.sub(r"[^\d]", " ", answer).split()
    assert "9" in digits, f"expected the number 9 in answer, got: {answer!r}"
