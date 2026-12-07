
import httpx
import pytest

from app.services import web_search
from app.services.web_search import WebSearchError, search_web


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self.data


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.request_kwargs = None

    def post(self, *args, **kwargs):
        self.request_kwargs = kwargs

        if self.error:
            raise self.error

        return self.response


@pytest.fixture
def enabled_settings(monkeypatch):
    monkeypatch.setattr(
        web_search.settings,
        "web_research_enabled",
        True,
    )
    monkeypatch.setattr(
        web_search.settings,
        "tavily_api_key",
        "test-api-key",
    )
    monkeypatch.setattr(
        web_search.settings,
        "web_search_max_results",
        5,
    )


def test_search_web_rejects_when_disabled(monkeypatch):
    monkeypatch.setattr(
        web_search.settings,
        "web_research_enabled",
        False,
    )
    monkeypatch.setattr(
        web_search.settings,
        "tavily_api_key",
        "test-api-key",
    )

    with pytest.raises(WebSearchError, match="disabled"):
        search_web("Python RAG")


def test_search_web_rejects_missing_api_key(monkeypatch):
    monkeypatch.setattr(
        web_search.settings,
        "web_research_enabled",
        True,
    )
    monkeypatch.setattr(
        web_search.settings,
        "tavily_api_key",
        "",
    )

    with pytest.raises(WebSearchError, match="API key"):
        search_web("Python RAG")


def test_search_web_rejects_empty_query(enabled_settings):
    with pytest.raises(WebSearchError, match="empty"):
        search_web("   ")


def test_search_web_normalizes_results_and_removes_duplicates(
    enabled_settings,
):
    client = FakeClient(
        response=FakeResponse(
            {
                "results": [
                    {
                        "title": "First result",
                        "url": "https://example.com/1",
                        "content": "First page content",
                        "score": 0.95,
                    },
                    {
                        "title": "Duplicate result",
                        "url": "https://example.com/1",
                        "content": "Duplicate content",
                        "score": 0.80,
                    },
                    {
                        "title": "Second result",
                        "url": "https://example.com/2",
                        "content": "Second page content",
                        "score": 0.75,
                    },
                ]
            }
        )
    )

    results = search_web(
        "Python RAG",
        client=client,
    )

    assert len(results) == 2

    assert results[0] == {
        "source_type": "web",
        "title": "First result",
        "url": "https://example.com/1",
        "text": "First page content",
        "score": 0.95,
        "query": "Python RAG",
    }

    assert results[1]["title"] == "Second result"


def test_search_web_respects_result_limit(enabled_settings):
    client = FakeClient(
        response=FakeResponse(
            {
                "results": [
                    {
                        "title": f"Result {index}",
                        "url": f"https://example.com/{index}",
                        "content": f"Content {index}",
                    }
                    for index in range(1, 6)
                ]
            }
        )
    )

    results = search_web(
        "Python RAG",
        max_results=2,
        client=client,
    )

    assert len(results) == 2
    assert client.request_kwargs["json"]["max_results"] == 2


def test_search_web_sends_expected_request(enabled_settings):
    client = FakeClient(
        response=FakeResponse({"results": []})
    )

    search_web(
        "  Python RAG  ",
        client=client,
    )

    assert client.request_kwargs["headers"]["Authorization"] == (
        "Bearer test-api-key"
    )

    assert client.request_kwargs["json"]["query"] == "Python RAG"
    assert client.request_kwargs["json"]["search_depth"] == "basic"


def test_search_web_handles_http_error(enabled_settings):
    request = httpx.Request(
        "POST",
        "https://api.tavily.com/search",
    )
    response = httpx.Response(
        401,
        request=request,
    )

    error = httpx.HTTPStatusError(
        "Unauthorized",
        request=request,
        response=response,
    )

    client = FakeClient(error=error)

    with pytest.raises(WebSearchError, match="request failed"):
        search_web(
            "Python RAG",
            client=client,
        )


def test_search_web_skips_invalid_urls(enabled_settings):
    client = FakeClient(
        response=FakeResponse(
            {
                "results": [
                    {
                        "title": "Invalid URL",
                        "url": "javascript:alert(1)",
                        "content": "Should be skipped",
                    },
                    {
                        "title": "Valid URL",
                        "url": "https://example.com",
                        "content": "Valid content",
                    },
                ]
            }
        )
    )

    results = search_web(
        "Python RAG",
        client=client,
    )

    assert len(results) == 1
    assert results[0]["url"] == "https://example.com"


def test_search_web_rejects_unexpected_response_format(
    enabled_settings,
):
    client = FakeClient(
        response=FakeResponse(
            ["unexpected", "JSON", "array"]
        )
    )

    with pytest.raises(
        WebSearchError,
        match="unexpected response format",
    ):
        search_web(
            "Python RAG",
            client=client,
        )
