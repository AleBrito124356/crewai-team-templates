"""Shared custom tools.

Only one lives here: a keyless web search built on DuckDuckGo's HTML
endpoint, used by the content-team and market-research crews. It is
deliberately dependency-light - requests plus BeautifulSoup - so the repo
runs without a search API key. For production crews, swap in a paid search
API: HTML scraping is best-effort and DuckDuckGo may rate-limit bursts.

Crew-specific tools (file reading for code-docs, page fetching for
seo-audit) live next to the crew that owns them in crews/<name>/crew.py.
"""

from typing import Type
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

_DDG_URL = "https://html.duckduckgo.com/html/"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _resolve_ddg_link(href: str) -> str:
    """DuckDuckGo wraps result URLs in a redirect; unwrap the real target."""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return unquote(target)
    return href


class DuckDuckGoSearchInput(BaseModel):
    """Arguments for the web_search tool."""

    query: str = Field(..., description="Plain-language web search query.")


class DuckDuckGoSearchTool(BaseTool):
    """Keyless web search that parses the DuckDuckGo HTML results page."""

    name: str = "web_search"
    description: str = (
        "Search the web and get up to 8 results as title, URL and snippet. "
        "Use focused queries, and run several searches from different angles "
        "rather than one broad query."
    )
    args_schema: Type[BaseModel] = DuckDuckGoSearchInput
    max_results: int = 8

    def _run(self, query: str) -> str:
        try:
            response = requests.post(
                _DDG_URL, data={"q": query}, headers=_HEADERS, timeout=15
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            return f"Search failed for '{query}': {exc}"

        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        for block in soup.select("div.result"):
            anchor = block.select_one("a.result__a")
            if anchor is None:
                continue
            title = anchor.get_text(" ", strip=True)
            url = _resolve_ddg_link(anchor.get("href", ""))
            snippet_tag = block.select_one(".result__snippet")
            snippet = snippet_tag.get_text(" ", strip=True) if snippet_tag else ""
            results.append(f"{len(results) + 1}. {title}\n   {url}\n   {snippet}")
            if len(results) >= self.max_results:
                break

        if not results:
            return (
                f"No results parsed for '{query}'. DuckDuckGo may be "
                "rate-limiting; wait a moment or rephrase the query."
            )
        return "\n\n".join(results)
