
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app


@pytest.fixture
def client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=test_engine,
    )

    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_create_research_run(client):
    response = client.post(
        "/research/",
        json={"question": "What is agentic RAG?"},
    )

    assert response.status_code == 201

    data = response.json()
    assert data["question"] == "What is agentic RAG?"
    assert data["status"] == "pending"
    assert data["id"] == 1


def test_list_research_runs(client):
    client.post(
        "/research/",
        json={"question": "What is agentic RAG?"},
    )

    response = client.get("/research/")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_research_run(client):
    client.post(
        "/research/",
        json={"question": "What is agentic RAG?"},
    )

    response = client.get("/research/1")

    assert response.status_code == 200
    assert response.json()["id"] == 1


def test_research_run_not_found(client):
    response = client.get("/research/9999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Research run not found"


def test_empty_question_rejected(client):
    response = client.post(
        "/research/",
        json={"question": "     "},
    )

    assert response.status_code == 422


def test_upload_rejects_unsupported_file_type(client):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "unsupported.exe",
                b"not a supported document",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported file type"


def test_upload_rejects_empty_file(client):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty"


def test_upload_rejects_file_over_size_limit(client):
    oversized_content = b"x" * (20 * 1024 * 1024 + 1)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "oversized.txt",
                oversized_content,
                "text/plain",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "File exceeds the 20 MB limit"


def test_ask_question_returns_answer_and_sources(
    client,
    monkeypatch,
):
    from app.routers import research

    expected_plan = {
        "original_question": "What is ResearchPilot?",
        "subqueries": [
            {
                "query": "What is ResearchPilot?",
                "purpose": "Find a definition of ResearchPilot.",
            },
            {
                "query": "What are the main features of ResearchPilot?",
                "purpose": "Identify its main capabilities.",
            },
        ],
    }

    retrieved_chunks = [
        {
            "chunk_id": 1,
            "document_id": 2,
            "filename": "researchpilot_notes.txt",
            "text": "ResearchPilot is a research assistant.",
            "page_number": 1,
            "source_location": None,
            "similarity": 0.85,
        }
    ]

    expected_result = {
        "answer": "ResearchPilot is a research assistant. [Source 1]",
        "sources": [
            {
                "chunk_id": 1,
                "document_id": 2,
                "filename": "researchpilot_notes.txt",
                "text": "ResearchPilot is a research assistant.",
                "page_number": 1,
                "source_location": None,
                "similarity": 0.85,
            }
        ],
    }

    retrieval_calls = []

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: expected_plan,
    )

    def fake_iterative_retrieval(subqueries, db):
        retrieval_calls.extend(
            subquery["query"] for subquery in subqueries
        )
        return retrieved_chunks

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        fake_iterative_retrieval,
    )

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        lambda question, retrieved_chunks: expected_result,
    )

    response = client.post(
        "/research/ask",
        json={"question": "What is ResearchPilot?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == expected_result["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "researchpilot_notes.txt"
    assert data["sources"][0]["similarity"] == 0.85

    assert retrieval_calls == [
        subquery["query"]
        for subquery in expected_plan["subqueries"]
    ]


def test_ask_question_returns_empty_sources_when_no_evidence(
    client,
    monkeypatch,
):
    from app.routers import research

    expected_plan = {
        "original_question": "What is the capital of Japan?",
        "subqueries": [
            {
                "query": "What is the capital of Japan?",
                "purpose": "Find the capital city.",
            },
            {
                "query": "Official information about Japan's capital city",
                "purpose": "Verify the capital using reliable evidence.",
            },
        ],
    }

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: expected_plan,
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: [],
    )

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        lambda question, retrieved_chunks: {
            "answer": (
                "I couldn't find relevant information "
                "in the uploaded documents."
            ),
            "sources": [],
        },
    )

    response = client.post(
        "/research/ask",
        json={"question": "What is the capital of Japan?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert "couldn't find relevant information" in data["answer"]
    assert data["sources"] == []


def test_ask_question_passes_iterative_evidence_to_answer_generator(
    client,
    monkeypatch,
):
    from app.routers import research

    plan = {
        "original_question": "Explain a research topic.",
        "subqueries": [
            {
                "query": f"Subquery {index}",
                "purpose": f"Find evidence for aspect {index}.",
            }
            for index in range(2, 7)
        ],
    }

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: plan,
    )

    retrieved_chunks = [
        {
            "chunk_id": index,
            "document_id": 1,
            "filename": "test.txt",
            "text": f"Evidence {index}",
            "page_number": None,
            "source_location": None,
            "similarity": 0.8,
        }
        for index in range(1, 11)
    ]

    captured_subqueries = []

    def fake_iterative_retrieval(subqueries, db):
        captured_subqueries.extend(subqueries)
        return retrieved_chunks

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        fake_iterative_retrieval,
    )

    captured_chunks = []

    def fake_generate_answer(question, retrieved_chunks):
        captured_chunks.extend(retrieved_chunks)

        return {
            "answer": "Test answer.",
            "sources": [],
        }

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/research/ask",
        json={"question": "Explain a research topic."},
    )

    assert response.status_code == 200
    assert len(captured_subqueries) == 5
    assert len(captured_chunks) == 10
    assert [chunk["chunk_id"] for chunk in captured_chunks] == list(
        range(1, 11)
    )


def make_report_request():
    return {
        "question": "What is ResearchPilot?",
        "answer": "ResearchPilot is a research assistant. [Source 1]",
        "sources": [
            {
                "chunk_id": 1,
                "document_id": 2,
                "filename": "researchpilot_notes.txt",
                "text": "ResearchPilot is a research assistant.",
                "page_number": 1,
                "source_location": None,
                "similarity": 0.85,
            }
        ],
    }


def test_create_research_report_returns_structured_report(
    client,
    monkeypatch,
):
    from app.routers import research

    expected_report = {
        "title": "ResearchPilot Research Report",
        "executive_summary": "ResearchPilot is a research assistant.",
        "sections": [
            {
                "heading": "Overview",
                "content": "ResearchPilot assists with research.",
                "cited_sources": [1],
            }
        ],
        "conclusion": "ResearchPilot supports research workflows.",
        "limitations": ["This report uses the supplied document."],
    }

    captured_arguments = {}

    def fake_generate_report(question, answer, sources):
        captured_arguments["question"] = question
        captured_arguments["answer"] = answer
        captured_arguments["sources"] = sources
        return expected_report

    monkeypatch.setattr(
        research,
        "generate_research_report",
        fake_generate_report,
    )

    response = client.post(
        "/research/report",
        json=make_report_request(),
    )

    assert response.status_code == 200
    assert response.json() == expected_report

    assert captured_arguments["question"] == "What is ResearchPilot?"
    assert captured_arguments["answer"] == (
        "ResearchPilot is a research assistant. [Source 1]"
    )
    assert len(captured_arguments["sources"]) == 1
    assert captured_arguments["sources"][0]["filename"] == (
        "researchpilot_notes.txt"
    )


def test_create_research_report_rejects_invalid_request(client):
    request_data = make_report_request()
    request_data["sources"] = []

    response = client.post(
        "/research/report",
        json=request_data,
    )

    assert response.status_code == 422


def test_create_research_report_maps_generator_error_to_400(
    client,
    monkeypatch,
):
    from app.routers import research

    def fake_generate_report(question, answer, sources):
        raise ValueError("Report generation failed.")

    monkeypatch.setattr(
        research,
        "generate_research_report",
        fake_generate_report,
    )

    response = client.post(
        "/research/report",
        json=make_report_request(),
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Report generation failed."

def test_ask_without_web_does_not_call_web_search(
    client,
    monkeypatch,
):
    from app.routers import research

    plan = {
        "original_question": "Test question",
        "subqueries": [
            {"query": "Subquery 1", "purpose": "Purpose 1"},
        ],
    }

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: plan,
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: [],
    )

    def unexpected_web_search(*args, **kwargs):
        raise AssertionError("Web search should not be called.")

    monkeypatch.setattr(
        research,
        "search_web",
        unexpected_web_search,
    )

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        lambda question, retrieved_chunks: {
            "answer": "Test answer.",
            "sources": [],
        },
    )

    response = client.post(
        "/research/ask",
        json={
            "question": "Test question",
            "include_web": False,
        },
    )

    assert response.status_code == 200

def test_ask_with_web_searches_planned_queries(
    client,
    monkeypatch,
):
    from app.routers import research

    plan = {
        "original_question": "ResearchPilot web research",
        "subqueries": [
            {
                "query": f"Web query {index}",
                "purpose": f"Purpose {index}",
            }
            for index in range(1, 5)
        ],
    }

    local_chunks = [
        {
            "chunk_id": 1,
            "document_id": 1,
            "filename": "local.txt",
            "text": "Local evidence",
            "page_number": 1,
            "source_location": None,
            "similarity": 0.9,
        }
    ]

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: plan,
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: local_chunks.copy(),
    )

    searched_queries = []

    def fake_search_web(query, max_results):
        searched_queries.append(query)

        return [
            {
                "source_type": "web",
                "title": f"Result for {query}",
                "url": f"https://example.com/{query.replace(' ', '-')}",
                "text": f"Web evidence for {query}",
                "score": 0.9,
                "query": query,
            }
        ]

    monkeypatch.setattr(
        research,
        "search_web",
        fake_search_web,
    )

    captured_chunks = []

    def fake_generate_answer(question, retrieved_chunks):
        captured_chunks.extend(retrieved_chunks)

        return {
            "answer": "Grounded answer.",
            "sources": [],
        }

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/research/ask",
        json={
            "question": "ResearchPilot web research",
            "include_web": True,
        },
    )

    assert response.status_code == 200

    assert searched_queries == [
        "Web query 1",
        "Web query 2",
        "Web query 3",
    ]

    assert len(captured_chunks) == 4
    assert captured_chunks[0]["filename"] == "local.txt"

    assert all(
        chunk["source_type"] == "web"
        for chunk in captured_chunks[1:]
    )

def test_ask_with_web_removes_duplicate_urls(
    client,
    monkeypatch,
):
    from app.routers import research

    plan = {
        "original_question": "Find duplicate pages",
        "subqueries": [
            {"query": "Query 1", "purpose": "Purpose 1"},
            {"query": "Query 2", "purpose": "Purpose 2"},
        ],
    }

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: plan,
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: [],
    )

    def fake_search_web(query, max_results):
        return [
            {
                "source_type": "web",
                "title": f"Result for {query}",
                "url": "https://example.com/shared",
                "text": f"Evidence from {query}",
                "score": 0.8,
                "query": query,
            }
        ]

    monkeypatch.setattr(
        research,
        "search_web",
        fake_search_web,
    )

    captured_chunks = []

    def fake_generate_answer(question, retrieved_chunks):
        captured_chunks.extend(retrieved_chunks)

        return {
            "answer": "Test answer.",
            "sources": [],
        }

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/research/ask",
        json={
            "question": "Find duplicate pages",
            "include_web": True,
        },
    )

    assert response.status_code == 200
    assert len(captured_chunks) == 1
    assert captured_chunks[0]["url"] == (
        "https://example.com/shared"
    )

def test_ask_with_web_maps_web_search_error_to_502(
    client,
    monkeypatch,
):
    from app.routers import research
    from app.services.web_search import WebSearchError

    plan = {
        "original_question": "Search failure test",
        "subqueries": [
            {"query": "Query 1", "purpose": "Purpose 1"},
        ],
    }

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: plan,
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: [],
    )

    def fake_search_web(query, max_results):
        raise WebSearchError("Tavily request failed.")

    monkeypatch.setattr(
        research,
        "search_web",
        fake_search_web,
    )

    response = client.post(
        "/research/ask",
        json={
            "question": "Search failure test",
            "include_web": True,
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Tavily request failed."


def test_execute_research_run_saves_answer_and_sources(
    client,
    monkeypatch,
):
    from app.routers import research

    client.post(
        "/research/",
        json={"question": "What is ResearchPilot?"},
    )

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: {
            "original_question": question,
            "subqueries": [
                {
                    "query": "ResearchPilot",
                    "purpose": "Find information about ResearchPilot.",
                },
            ],
        },
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: [],
    )

    expected_sources = [
        {
            "source_type": "document",
            "filename": "notes.txt",
            "text": "ResearchPilot is a research assistant.",
        }
    ]

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        lambda question, retrieved_chunks: {
            "answer": "ResearchPilot is a research assistant.",
            "sources": expected_sources,
        },
    )

    response = client.post(
        "/research/1/execute",
        json={"include_web": False},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["answer"] == (
        "ResearchPilot is a research assistant."
    )
    assert data["sources"] == expected_sources
    assert data["error_message"] is None

    get_response = client.get("/research/1")

    assert get_response.status_code == 200
    assert get_response.json()["status"] == "completed"
    assert get_response.json()["answer"] == data["answer"]
    assert get_response.json()["sources"] == expected_sources


def test_execute_research_run_not_found(client):
    response = client.post(
        "/research/9999/execute",
        json={"include_web": False},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Research run not found"


def test_execute_research_run_cannot_execute_twice(
    client,
    monkeypatch,
):
    from app.routers import research

    client.post(
        "/research/",
        json={"question": "Test research"},
    )

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: {
            "original_question": question,
            "subqueries": [
                {
                    "query": "Test query",
                    "purpose": "Test purpose",
                },
            ],
        },
    )

    monkeypatch.setattr(
        research,
        "retrieve_iterative_evidence",
        lambda subqueries, db: [],
    )

    monkeypatch.setattr(
        research,
        "generate_grounded_answer",
        lambda question, retrieved_chunks: {
            "answer": "Test answer",
            "sources": [],
        },
    )

    first_response = client.post(
        "/research/1/execute",
        json={"include_web": False},
    )

    assert first_response.status_code == 200

    second_response = client.post(
        "/research/1/execute",
        json={"include_web": False},
    )

    assert second_response.status_code == 409


def test_execute_research_run_marks_failure(
    client,
    monkeypatch,
):
    from app.routers import research

    client.post(
        "/research/",
        json={"question": "Test failure"},
    )

    monkeypatch.setattr(
        research,
        "plan_research",
        lambda question: (_ for _ in ()).throw(
            ValueError("Research planning failed.")
        ),
    )

    response = client.post(
        "/research/1/execute",
        json={"include_web": False},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Research planning failed."

    get_response = client.get("/research/1")

    assert get_response.status_code == 200
    assert get_response.json()["status"] == "failed"
    assert get_response.json()["error_message"] == (
        "Research planning failed."
    )
    