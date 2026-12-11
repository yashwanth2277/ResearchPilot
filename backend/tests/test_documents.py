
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

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_upload_marks_document_failed_when_chunking_fails(
    client,
    monkeypatch,
):
    def fail_chunking(document_id, db):
        raise RuntimeError("Simulated chunking failure")

    monkeypatch.setattr(
        "app.routers.documents.chunk_and_store_document",
        fail_chunking,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "failure_test.txt",
                b"This document is used to test chunking failure.",
                "text/plain",
            )
        },
    )

    print("Upload response:", response.text)

    assert response.status_code == 500

    documents_response = client.get("/documents/")

    assert documents_response.status_code == 200

    documents = documents_response.json()
    assert len(documents) == 1
    assert documents[0]["status"] == "failed"


def test_upload_generates_embeddings(client, monkeypatch, tmp_path):
    from app.routers import documents

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)

    calls = []

    def mock_chunking(document_id, db):
        calls.append("chunking")
        return 2

    def mock_embedding(document_id, db):
        calls.append("embedding")
        return 2

    monkeypatch.setattr(
        documents,
        "chunk_and_store_document",
        mock_chunking,
    )

    monkeypatch.setattr(
        documents,
        "embed_document_chunks",
        mock_embedding,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "embedding_test.txt",
                b"This document tests automatic embedding generation.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201
    assert response.json()["status"] == "processed"
    assert calls == ["chunking", "embedding"]


def test_upload_marks_document_failed_when_embedding_fails(
    client,
    monkeypatch,
    tmp_path,
):
    from app.routers import documents

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)

    def mock_chunking(document_id, db):
        return 2

    def fail_embedding(document_id, db):
        raise RuntimeError("Simulated embedding failure")

    monkeypatch.setattr(
        documents,
        "chunk_and_store_document",
        mock_chunking,
    )

    monkeypatch.setattr(
        documents,
        "embed_document_chunks",
        fail_embedding,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "embedding_failure.txt",
                b"This document tests embedding failure handling.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 500

    documents_response = client.get("/documents/")
    assert documents_response.status_code == 200

    uploaded_documents = documents_response.json()

    assert len(uploaded_documents) == 1
    assert uploaded_documents[0]["status"] == "failed"
