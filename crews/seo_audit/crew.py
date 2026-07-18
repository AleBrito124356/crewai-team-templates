"""SEO audit: page fetcher -> technical auditor -> content auditor -> recommendations writer.

Give it a URL, get a prioritized fix list. One agent fetches and extracts
the page facts with a deterministic tool; two auditors judge those facts
against concrete thresholds; a writer merges everything into P0/P1/P2
recommendations a developer can start on today.

The fetch happens once and both auditors reuse it, which keeps the crew at
a single HTTP request per run. Process.sequential fits; hierarchical would
help for a multi-page site audit where a lead agent assigns URLs to
parallel fetchers.
"""

from typing import Type
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from shared.llm import get_llm

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _meta_content(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name})
    if tag is None:
        return ""
    return (tag.get("content") or "").strip()


def _og_present(soup: BeautifulSoup, prop: str) -> bool:
    tag = soup.find("meta", attrs={"property": f"og:{prop}"})
    return bool(tag is not None and (tag.get("content") or "").strip())


def _link_stats(soup: BeautifulSoup, page_url: str):
    """Count internal, external and nofollow links, skipping non-navigational hrefs."""
    page_host = urlparse(page_url).netloc.lower()
    internal = external = nofollow = 0
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        host = urlparse(urljoin(page_url, href)).netloc.lower()
        if host == page_host:
            internal += 1
        else:
            external += 1
        rel = anchor.get("rel") or []
        if "nofollow" in rel:
            nofollow += 1
    return internal, external, nofollow


class FetchPageInput(BaseModel):
    """Arguments for the fetch_page tool."""

    url: str = Field(
        ...,
        description=(
            "Absolute URL to fetch, including the scheme, "
            "e.g. https://example.com/pricing"
        ),
    )


class FetchPageTool(BaseTool):
    """Fetch a page and return a deterministic structured extraction."""

    name: str = "fetch_page"
    description: str = (
        "Fetch a web page and return a structured extraction: HTTP status, "
        "final URL, title, meta tags, canonical, heading outline, image alt "
        "coverage, link counts and visible word count."
    )
    args_schema: Type[BaseModel] = FetchPageInput
    timeout: int = 20

    def _run(self, url: str) -> str:
        if not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        try:
            response = requests.get(
                url, headers=_HEADERS, timeout=self.timeout, allow_redirects=True
            )
        except requests.RequestException as exc:
            return f"Fetch failed for {url}: {exc}"

        content_type = response.headers.get("Content-Type", "")
        if "html" not in content_type.lower():
            return (
                f"Fetched {response.url} but Content-Type is '{content_type}', "
                "not HTML - nothing to audit."
            )

        soup = BeautifulSoup(response.text, "html.parser")
        lines = ["=== PAGE EXTRACTION ==="]
        lines.append(f"Requested URL: {url}")
        lines.append(f"Final URL: {response.url}")
        lines.append(f"HTTP status: {response.status_code}")
        lines.append(f"Redirected: {'yes' if response.history else 'no'}")
        lines.append(f"Page size: {len(response.text)} characters of HTML")

        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        lines.append(f"Title: {title or 'MISSING'}")
        lines.append(f"Title length: {len(title)} characters")

        description = _meta_content(soup, "description")
        lines.append(f"Meta description: {description or 'MISSING'}")
        lines.append(f"Meta description length: {len(description)} characters")
        lines.append(f"Meta robots: {_meta_content(soup, 'robots') or 'not set'}")

        canonical = soup.find("link", rel="canonical")
        canonical_href = (canonical.get("href") or "").strip() if canonical else ""
        lines.append(f"Canonical: {canonical_href or 'MISSING'}")

        html_tag = soup.find("html")
        lang = (html_tag.get("lang") or "").strip() if html_tag else ""
        lines.append(f"HTML lang: {lang or 'MISSING'}")
        lines.append(
            f"Viewport meta: {'present' if _meta_content(soup, 'viewport') else 'MISSING'}"
        )
        lines.append(
            "Open Graph: "
            f"title={'yes' if _og_present(soup, 'title') else 'no'}, "
            f"description={'yes' if _og_present(soup, 'description') else 'no'}, "
            f"image={'yes' if _og_present(soup, 'image') else 'no'}"
        )

        lines.append("--- Headings ---")
        for level in ("h1", "h2", "h3"):
            tags = soup.find_all(level)
            lines.append(f"{level} count: {len(tags)}")
            for tag in tags[:8]:
                lines.append(f"  {level}: {tag.get_text(' ', strip=True)[:120]}")
            if len(tags) > 8:
                lines.append(f"  ... {len(tags) - 8} more {level} headings")

        lines.append("--- Images ---")
        images = soup.find_all("img")
        missing_alt = [
            img for img in images if not (img.get("alt") or "").strip()
        ]
        lines.append(f"Images total: {len(images)}")
        lines.append(f"Images missing alt text: {len(missing_alt)}")
        for img in missing_alt[:5]:
            src = (img.get("src") or img.get("data-src") or "inline")[:100]
            lines.append(f"  missing alt: {src}")

        lines.append("--- Links ---")
        internal, external, nofollow = _link_stats(soup, str(response.url))
        lines.append(f"Internal links: {internal}")
        lines.append(f"External links: {external}")
        lines.append(f"Nofollow links: {nofollow}")

        # Word count last: decomposing scripts mutates the soup, so every
        # other extraction above must already be done.
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()
        words = soup.get_text(" ", strip=True).split()
        lines.append("--- Content ---")
        lines.append(f"Visible word count: {len(words)}")

        return "\n".join(lines)


def build_crew(verbose: bool = True) -> Crew:
    """Assemble the SEO audit crew. Kick off with inputs={"url": "..."}."""
    precise_llm = get_llm(temperature=0.2)
    writing_llm = get_llm(temperature=0.4)

    page_fetcher = Agent(
        role="Page Crawler",
        goal=(
            "Fetch the target page and report exactly what is in the HTML - "
            "no interpretation, no omissions"
        ),
        backstory=(
            "You build crawlers for a living. Your job ends at the facts: "
            "you report what the parser saw, flag anything odd - redirect "
            "chains, missing tags, suspiciously thin markup - and leave "
            "judgment to the auditors."
        ),
        tools=[FetchPageTool()],
        llm=precise_llm,
        max_iter=5,
        allow_delegation=False,
        verbose=verbose,
    )

    technical_auditor = Agent(
        role="Technical SEO Auditor",
        goal=(
            "Judge the page's technical health against concrete, current "
            "thresholds - never vibes"
        ),
        backstory=(
            "Years of SEO consulting taught you that most traffic losses "
            "trace back to boring technical basics, not content genius. You "
            "check against numbers - title length, description length, one "
            "h1, canonical, lang, viewport, alt coverage - and you show the "
            "evidence for every verdict."
        ),
        llm=precise_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    content_auditor = Agent(
        role="Content SEO Auditor",
        goal=(
            "Assess whether the page's structure and copy can rank for the "
            "intent its title and headings target"
        ),
        backstory=(
            "You have rewritten hundreds of underperforming pages. You look "
            "for a heading hierarchy that mirrors an actual argument, intent "
            "match between title, h1 and body, enough depth to compete, and "
            "internal links that spread authority instead of hoarding it."
        ),
        llm=precise_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    recommendations_writer = Agent(
        role="SEO Recommendations Writer",
        goal=(
            "Turn both audits into a fix list a developer can start today, "
            "ordered by impact per unit of effort"
        ),
        backstory=(
            "You have handed audits to development teams and watched long "
            "undifferentiated lists get ignored. Now every fix you write has "
            "a priority, the evidence behind it, a concrete action, and an "
            "effort size - and the list is short enough to finish."
        ),
        llm=writing_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    fetch_task = Task(
        description=(
            "Fetch this page with the fetch_page tool: {url}\n\n"
            "Return the full structured extraction unchanged, then add a "
            "short bullet list of factual observations - redirects, missing "
            "or duplicate tags, unusually low counts. Do not evaluate "
            "quality; that is the auditors' job."
        ),
        expected_output=(
            "The complete structured extraction for the page followed by a "
            "bullet list of factual observations."
        ),
        agent=page_fetcher,
    )

    technical_task = Task(
        description=(
            "Audit the extracted facts against these thresholds: title 50 to "
            "60 characters; meta description 120 to 160 characters; exactly "
            "one h1; canonical link present; html lang set; viewport meta "
            "present; Open Graph title, description and image all present; "
            "at least 90 percent of images with alt text; no meta robots "
            "noindex unless clearly intentional. For each check state pass "
            "or fail with the observed value as evidence."
        ),
        expected_output=(
            "A markdown table of technical checks: check, threshold, "
            "observed value, pass or fail, one-line note."
        ),
        agent=technical_auditor,
        context=[fetch_task],
    )

    content_task = Task(
        description=(
            "Audit the content structure of {url} from the extraction: does "
            "the heading outline read as a coherent argument; do the title "
            "and h1 target the same search intent; is the visible word count "
            "adequate for the depth the headings promise; is the internal to "
            "external link balance sensible; any signs of thin or boilerplate "
            "structure."
        ),
        expected_output=(
            "A markdown content audit: intent analysis, heading outline "
            "assessment, depth verdict citing the word count, link profile "
            "notes, and up to 5 concrete content issues."
        ),
        agent=content_auditor,
        context=[fetch_task],
    )

    recommendations_task = Task(
        description=(
            "Merge both audits into one prioritized fix list for {url}. "
            "P0 blocks indexing or ranking, P1 is a meaningful gain, P2 is "
            "polish. Every item needs: priority, issue, evidence quoted from "
            "the audits, concrete fix, and effort as S, M or L. Lead with a "
            "three-sentence executive summary."
        ),
        expected_output=(
            "An executive summary plus a prioritized markdown table - "
            "priority, issue, evidence, fix, effort - covering every issue "
            "found. This is the crew's deliverable."
        ),
        agent=recommendations_writer,
        context=[technical_task, content_task],
    )

    return Crew(
        agents=[page_fetcher, technical_auditor, content_auditor, recommendations_writer],
        tasks=[fetch_task, technical_task, content_task, recommendations_task],
        process=Process.sequential,
        verbose=verbose,
    )
