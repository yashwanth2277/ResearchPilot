
import logging
from typing import Any

import httpx

from app.config import settings


logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MAX_ALLOWED_RESULTS = 20
MAX_RESULT_TEXT_LENGTH = 6000


class WebSearchError(Exception):
    """Raised when web search cannot complete successfully."""


def search_web(
    query: str,
    max_results: int | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """
    Search the web using Tavily.

    Args:
        query: Search query.
        max_results: Number of results to return.
        client: Optional HTTP client, mainly for testing.

    Returns:
        A normalized list of web search results.

    Raises:
        WebSearchError: If web research is disabled or the request fails.
    """
    if not settings.web_research_enabled:
        raise WebSearchError("Web research is disabled.")

    if not settings.tavily_api_key:
        raise WebSearchError("Tavily API key is not configured.")

    query = query.strip()

    if not query:
        raise WebSearchError("Search query cannot be empty.")

    configured_limit = settings.web_search_max_results

    result_limit = (
        max_results
        if max_results is not None
        else configured_limit
    )

    if not isinstance(result_limit, int) or isinstance(result_limit, bool):
        raise WebSearchError(
            "Web search result limit must be an integer."
        )

    result_limit = max(
        1,
        min(result_limit, MAX_ALLOWED_RESULTS),
    )

    headers = {
        "Authorization": f"Bearer {settings.tavily_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": result_limit,
        "include_raw_content": False,
    }

    try:
        if client is not None:
            response = client.post(
                TAVILY_SEARCH_URL,
                headers=headers,
                json=payload,
                timeout=15.0,
            )
            response.raise_for_status()
            data = response.json()

        else:
            with httpx.Client(timeout=15.0) as http_client:
                response = http_client.post(
                    TAVILY_SEARCH_URL,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

    except httpx.HTTPError as exc:
        logger.exception("Tavily web search request failed")

        raise WebSearchError(
            "Tavily request failed. Check backend logs."
        ) from exc

    except ValueError as exc:
        logger.exception("Tavily returned invalid JSON")

        raise WebSearchError(
            "Tavily returned an invalid JSON response."
        ) from exc

    if not isinstance(data, dict):
        raise WebSearchError(
            "Tavily returned an unexpected response format."
        )

    raw_results = data.get("results", [])

    if not isinstance(raw_results, list):
        raise WebSearchError(
            "Tavily returned an unexpected results format."
        )

    normalized_results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for result in raw_results:
        if not isinstance(result, dict):
            continue

        url = result.get("url", "")

        if not isinstance(url, str):
            continue

        url = url.strip()

        if not url.startswith(("https://", "http://")):
            continue

        if url in seen_urls:
            continue

        seen_urls.add(url)

        title = result.get("title") or "Untitled web page"

        content = (
            result.get("content")
            or result.get("raw_content")
            or ""
        )

        if not isinstance(content, str):
            content = ""

        normalized_results.append(
            {
                "source_type": "web",
                "title": str(title),
                "url": url,
                "text": content[:MAX_RESULT_TEXT_LENGTH],
                "score": result.get("score"),
                "query": query,
            }
        )

        if len(normalized_results) >= result_limit:
            break

    return normalized_results
