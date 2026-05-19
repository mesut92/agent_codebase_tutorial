"""Tiny web-search tool using the DuckDuckGo HTML endpoint.

This is intentionally minimal — just enough to demonstrate that an agent can
reach out beyond the knowledge base. For a production system, swap in a
proper search API (Tavily, Brave, SerpAPI, etc.).
"""
from __future__ import annotations

import html
import re

import httpx

_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<url>[^"]+)"[^>]*>(?P<title>.+?)</a>'
    r'.*?<a[^>]+class="result__snippet"[^>]*>(?P<snippet>.+?)</a>',
    re.DOTALL,
)
_TAGS = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    return html.unescape(_TAGS.sub("", text)).strip()


async def web_search(query: str, *, limit: int = 5) -> str:
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        r = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (tutorial-mcp)"},
        )
        r.raise_for_status()

    hits = []
    for match in _RESULT_RE.finditer(r.text):
        hits.append(
            f"- {_clean(match.group('title'))}\n  {match.group('url')}\n  {_clean(match.group('snippet'))}"
        )
        if len(hits) >= limit:
            break

    return "\n".join(hits) if hits else "(no results)"
