"""Tools available to agents.

Each tool is a plain async function decorated with @tool.
Add new tools by defining a function and registering it in TOOL_REGISTRY.
"""

from __future__ import annotations
import arxiv
import aiohttp
import json
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

async def arxiv_search(query: str, max_results: int = 5) -> str:
    """Search arXiv for papers matching a query.

    Args:
        query: Search keywords or phrases.
        max_results: Maximum number of results to return (1-20).
    Returns:
        JSON string with paper metadata.
    """
    max_results = max(1, min(max_results, 20))
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    results = []
    for paper in client.results(search):
        results.append({
            "title": paper.title,
            "authors": [a.name for a in paper.authors[:5]],
            "published": paper.published.isoformat(),
            "summary": paper.summary[:500],
            "pdf_url": paper.pdf_url,
            "entry_id": paper.entry_id,
            "primary_category": paper.primary_category,
        })
    return json.dumps(results, ensure_ascii=False, indent=2)


async def arxiv_fetch_abstract(paper_id: str) -> str:
    """Fetch the full abstract of a specific arXiv paper.

    Args:
        paper_id: arXiv ID (e.g. "2301.00001" or full URL).
    Returns:
        JSON with paper details.
    """
    # Strip URL prefix if present
    if "/" in paper_id:
        paper_id = paper_id.rstrip("/").split("/")[-1]
    # Remove version suffix for lookup
    if paper_id.endswith(("v1", "v2", "v3", "v4", "v5")):
        paper_id = paper_id[:-2]

    client = arxiv.Client()
    search = arxiv.Search(id_list=[paper_id])
    for paper in client.results(search):
        return json.dumps({
            "title": paper.title,
            "authors": [a.name for a in paper.authors],
            "published": paper.published.isoformat(),
            "updated": paper.updated.isoformat() if paper.updated else None,
            "summary": paper.summary,
            "pdf_url": paper.pdf_url,
            "entry_id": paper.entry_id,
            "primary_category": paper.primary_category,
            "categories": paper.categories,
            "comment": paper.comment,
        }, ensure_ascii=False, indent=2)
    return json.dumps({"error": f"Paper {paper_id} not found"})


async def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo (no API key needed).

    Args:
        query: Search query string.
        max_results: Number of results (1-10).
    Returns:
        JSON string with search results.
    """
    max_results = max(1, min(max_results, 10))
    url = "https://lite.duckduckgo.com/lite/"
    params = {"q": query, "kl": ""}
    headers = {"User-Agent": "Mozilla/5.0 (research-agent/1.0)"}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, data=params, headers=headers, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                html = await resp.text()

        # Minimal extraction — production should use a proper parser
        results = []
        lines = html.split("\n")
        i = 0
        while len(results) < max_results and i < len(lines):
            line = lines[i].strip()
            if '<a rel="nofollow" class="result__a" href="' in line:
                # Extract URL and title
                start = line.find('href="') + 6
                end = line.find('"', start)
                link = line[start:end]
                title_start = line.find(">", end) + 1
                title_end = line.find("</a>", title_start)
                title = line[title_start:title_end].strip()
                # Clean HTML tags from title
                import re
                title = re.sub(r"<[^>]+>", "", title)
                # Find snippet in next lines
                snippet = ""
                for j in range(i + 1, min(i + 5, len(lines))):
                    if 'class="result__snippet"' in lines[j]:
                        snippet = re.sub(r"<[^>]+>", "", lines[j]).strip()
                        break
                results.append({
                    "title": title,
                    "url": link,
                    "snippet": snippet[:300],
                })
            i += 1

        if not results:
            return json.dumps({"note": "DuckDuckGo returned no parseable results", "query": query})
        return json.dumps(results, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.warning(f"Web search failed: {e}")
        return json.dumps({"error": str(e), "query": query})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "arxiv_search": {
        "fn": arxiv_search,
        "schema": {
            "type": "function",
            "function": {
                "name": "arxiv_search",
                "description": "Search arXiv for papers matching a query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search keywords."},
                        "max_results": {"type": "integer", "description": "Max results (1-20).", "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
    },
    "arxiv_fetch_abstract": {
        "fn": arxiv_fetch_abstract,
        "schema": {
            "type": "function",
            "function": {
                "name": "arxiv_fetch_abstract",
                "description": "Fetch full abstract/details of a specific arXiv paper by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paper_id": {"type": "string", "description": "arXiv paper ID (e.g. '2301.00001')."},
                    },
                    "required": ["paper_id"],
                },
            },
        },
    },
    "web_search": {
        "fn": web_search,
        "schema": {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web using DuckDuckGo. No API key needed.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "max_results": {"type": "integer", "description": "Number of results (1-10).", "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
    },
}


def get_tool_schemas() -> list[dict]:
    """Return all tool schemas for the LLM."""
    return [t["schema"] for t in TOOL_REGISTRY.values()]


async def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """Execute a tool by name and return its result as a string."""
    entry = TOOL_REGISTRY.get(name)
    if not entry:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        result = await entry["fn"](**arguments)
        return result
    except Exception as e:
        logger.exception(f"Tool {name} failed")
        return json.dumps({"error": f"Tool {name} failed: {e}"})
