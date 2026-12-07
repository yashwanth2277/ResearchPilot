
import json
from types import SimpleNamespace

import pytest

from app.services import research_planner


def make_groq_response(content: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                )
            )
        ]
    )


def make_valid_plan(question: str):
    return {
        "original_question": question,
        "subqueries": [
            {
                "query": "What are the applications of AI in healthcare?",
                "purpose": "Identify healthcare applications.",
            },
            {
                "query": "What risks are associated with AI in healthcare?",
                "purpose": "Identify potential risks.",
            },
        ],
    }


def test_plan_research_returns_valid_plan(monkeypatch):
    question = "How is AI changing healthcare?"

    plan_data = make_valid_plan(question)

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: make_groq_response(
                    json.dumps(plan_data)
                )
            )
        )
    )

    monkeypatch.setattr(
        research_planner,
        "get_groq_client",
        lambda: fake_client,
    )

    result = research_planner.plan_research(question)

    assert result["original_question"] == question
    assert len(result["subqueries"]) == 2
    assert result["subqueries"][0]["query"]


def test_plan_research_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        research_planner.plan_research("   ")


def test_plan_research_rejects_empty_model_response(monkeypatch):
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: make_groq_response("")
            )
        )
    )

    monkeypatch.setattr(
        research_planner,
        "get_groq_client",
        lambda: fake_client,
    )

    with pytest.raises(ValueError, match="empty response"):
        research_planner.plan_research(
            "How is AI changing healthcare?"
        )


def test_plan_research_rejects_invalid_json(monkeypatch):
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: make_groq_response(
                    "This is not JSON"
                )
            )
        )
    )

    monkeypatch.setattr(
        research_planner,
        "get_groq_client",
        lambda: fake_client,
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        research_planner.plan_research(
            "How is AI changing healthcare?"
        )


def test_plan_research_rejects_invalid_schema(monkeypatch):
    invalid_plan = {
        "original_question": "How is AI changing healthcare?",
        "subqueries": [
            {
                "query": "Only one subquery",
                "purpose": "This plan is incomplete.",
            }
        ],
    }

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: make_groq_response(
                    json.dumps(invalid_plan)
                )
            )
        )
    )

    monkeypatch.setattr(
        research_planner,
        "get_groq_client",
        lambda: fake_client,
    )

    with pytest.raises(ValueError, match="invalid research plan"):
        research_planner.plan_research(
            "How is AI changing healthcare?"
        )


def test_plan_research_uses_original_question(monkeypatch):
    question = "  How is AI changing healthcare?  "

    plan_data = make_valid_plan(
        "A different question returned by the model"
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: make_groq_response(
                    json.dumps(plan_data)
                )
            )
        )
    )

    monkeypatch.setattr(
        research_planner,
        "get_groq_client",
        lambda: fake_client,
    )

    result = research_planner.plan_research(question)

    assert result["original_question"] == question.strip()
