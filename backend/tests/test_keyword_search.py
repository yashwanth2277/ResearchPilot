
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import Document, DocumentChunk
from app.services.keyword_search import (
    search_keyword_chunks,
    tokenize_text,
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    session = TestingSessionLocal()

    document = Document(
        filename="retrieval_notes.txt",
        stored_filename="test_retrieval_notes.txt",
        file_path="test_retrieval_notes.txt",
        file_type="txt",
        file_size=100,
        status="processed",
    )

    session.add(document)
    session.commit()
    session.refresh(document)

    session.add_all(
        [
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                text="BM25 ranks chunks using keyword matching.",
            ),
            DocumentChunk(
                document_id=document.id,
                chunk_index=1,
                text="ResearchPilot uses semantic embeddings.",
            ),
            DocumentChunk(
                document_id=document.id,
                chunk_index=2,
                text="The weather forecast predicts sunny skies.",
            ),
        ]
    )

    session.commit()

    yield session

    session.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_tokenize_text():
    tokens = tokenize_text("ResearchPilot uses BM25-Okapi!")

    assert tokens == [
        "researchpilot",
        "uses",
        "bm25",
        "okapi",
    ]


def test_keyword_search_ranks_matching_chunk_first(db):
    results = search_keyword_chunks(
        query="BM25 keyword matching",
        db=db,
        top_k=3,
    )

    assert len(results) == 3

    assert results[0]["text"] == (
        "BM25 ranks chunks using keyword matching."
    )

    assert "BM25" in results[0]["text"]

    assert results[0]["keyword_score"] > results[1]["keyword_score"]


def test_keyword_search_rejects_empty_query(db):
    with pytest.raises(ValueError):
        search_keyword_chunks(
            query=" ",
            db=db,
        )


def test_keyword_search_rejects_invalid_top_k(db):
    with pytest.raises(ValueError):
        search_keyword_chunks(
            query="BM25",
            db=db,
            top_k=0,
        )
