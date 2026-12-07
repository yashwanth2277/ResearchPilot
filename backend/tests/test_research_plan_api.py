
from fastapi.testclient import TestClient

from app.main import app
from app.routers import research as research_router


client = TestClient(app)


def valid_plan():
    return {
        "original_question": "How does machine learning help healthcare?",
        "subqueries": [
            {
                "query": "Applications of machine learning in healthcare",
                "purpose": "Identify practical healthcare applications.",
            },
            {
                "query": "Benefits and limitations of machine learning in healthcare",
                "purpose": "Find evidence about benefits and challenges.",
            },
        ],
    }


def test_create_research_plan_success(monkeypatch):
    expected_plan = valid_plan()

    def fake_plan_research(question):
        return expected_plan

    monkeypatch.setattr(
        research_router,
        "plan_research",
        fake_plan_research,
    )

    response = client.post(
        "/research/plan",
        json={
            "question": "How does machine learning help healthcare?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["original_question"] == (
        "How does machine learning help healthcare?"
    )
    assert len(data["subqueries"]) == 2
    assert (
        data["subqueries"][0]["query"]
        == "Applications of machine learning in healthcare"
    )


def test_create_research_plan_rejects_empty_question():
    response = client.post(
        "/research/plan",
        json={"question": "   "},
    )

    assert response.status_code == 422


def test_create_research_plan_handles_planner_error(monkeypatch):
    def fake_plan_research(question):
        raise ValueError("The planner returned invalid JSON.")

    monkeypatch.setattr(
        research_router,
        "plan_research",
        fake_plan_research,
    )

    response = client.post(
        "/research/plan",
        json={"question": "Explain machine learning."},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The planner returned invalid JSON."
    )
