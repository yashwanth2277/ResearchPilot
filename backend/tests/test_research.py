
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


def test_ask_question_returns_answer_and_sources(client, monkeypatch):
    from app.routers import research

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

    monkeypatch.setattr(
        research,
        "retrieve_relevant_chunks",
        lambda query, db, top_k, min_similarity: retrieved_chunks,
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


def test_ask_question_returns_empty_sources_when_no_evidence(
    client,
    monkeypatch,
):
    from app.routers import research

    monkeypatch.setattr(
        research,
        "retrieve_relevant_chunks",
        lambda query, db, top_k, min_similarity: [],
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
