
import json
from types import SimpleNamespace

import pytest

from app.services.report_generator import generate_research_report


def make_mock_client(content: str):
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    response = SimpleNamespace(choices=[choice])

    completions = SimpleNamespace(
        create=lambda **kwargs: response,
    )
    chat = SimpleNamespace(completions=completions)

    return SimpleNamespace(chat=chat)


def make_report_json(cited_sources=None):
    if cited_sources is None:
        cited_sources = [1]

    return json.dumps(
        {
            "title": "Research Report",
            "executive_summary": "A concise summary of the findings.",
            "sections": [
                {
                    "heading": "Key Findings",
                    "content": "The evidence supports the main finding.",
                    "cited_sources": cited_sources,
                }
            ],
            "conclusion": "The findings answer the research question.",
            "limitations": ["The report uses only the supplied documents."],
        }
    )


def make_sources():
    return [
        {
            "filename": "sample.txt",
            "page_number": 1,
            "text": "This document contains evidence for the research topic.",
        }
    ]


def test_generate_report_returns_structured_report():
    client = make_mock_client(make_report_json())

    report = generate_research_report(
        question="What does the document explain?",
        answer="The document explains the research topic.",
        sources=make_sources(),
        client=client,
    )

    assert report["title"] == "Research Report"
    assert report["executive_summary"]
    assert len(report["sections"]) == 1
    assert report["sections"][0]["heading"] == "Key Findings"
    assert report["sections"][0]["cited_sources"] == [1]
    assert report["conclusion"]
    assert report["limitations"]


def test_generate_report_removes_invalid_source_numbers():
    client = make_mock_client(make_report_json([1, 2, 99]))

    report = generate_research_report(
        question="What does the document explain?",
        answer="The document explains the research topic.",
        sources=make_sources(),
        client=client,
    )

    assert report["sections"][0]["cited_sources"] == [1]


def test_generate_report_rejects_empty_question():
    client = make_mock_client(make_report_json())

    with pytest.raises(ValueError, match="Question cannot be empty"):
        generate_research_report(
            question=" ",
            answer="A research answer.",
            sources=make_sources(),
            client=client,
        )


def test_generate_report_requires_sources():
    client = make_mock_client(make_report_json())

    with pytest.raises(ValueError, match="Sources are required"):
        generate_research_report(
            question="A research question?",
            answer="A research answer.",
            sources=[],
            client=client,
        )


def test_generate_report_rejects_invalid_json():
    client = make_mock_client("not valid json")

    with pytest.raises(
        ValueError,
        match="Report generator returned an invalid response",
    ):
        generate_research_report(
            question="A research question?",
            answer="A research answer.",
            sources=make_sources(),
            client=client,
        )
