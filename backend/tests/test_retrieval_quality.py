
import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.services import vector_search
from app.services.hybrid_retrieval import retrieve_hybrid_chunks
from app.services.vector_search import search_similar_chunks


@pytest.fixture
def retrieval_db(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    TestSession = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    db = TestSession()

    document = Document(
        filename="retrieval_benchmark.txt",
        stored_filename="retrieval_benchmark.txt",
        file_path="retrieval_benchmark.txt",
        file_type=".txt",
        file_size=500,
        status="processed",
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    # Chunk 1: Exact technical keyword match.
    # Chunk 2: Semantically relevant paraphrase.
    # Chunk 3: Irrelevant content.
    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="BM25 ranks documents using keyword relevance.",
            page_number=1,
            source_location="Page 1",
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=1,
            text="Probabilistic term frequency scoring orders relevant text passages.",
            page_number=2,
            source_location="Page 2",
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=2,
            text="The weather forecast predicts sunny skies tomorrow.",
            page_number=3,
            source_location="Page 3",
        ),
    ]

    db.add_all(chunks)
    db.commit()

    for chunk in chunks:
        db.refresh(chunk)

    # Deterministic vectors:
    # Chunk 2 is the strongest semantic match.
    # Chunk 1 is also relevant.
    # Chunk 3 is unrelated.
    embeddings = [
        [0.80, 0.60, 0.00],
        [0.99, 0.10, 0.00],
        [0.00, 0.00, 1.00],
    ]

    for chunk, vector in zip(chunks, embeddings):
        db.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                embedding=json.dumps(vector),
                model_name="test-model",
            )
        )

    db.commit()

    # Replace model inference with a deterministic query vector.
    monkeypatch.setattr(
        vector_search,
        "generate_embedding",
        lambda query: [1.0, 0.0, 0.0],
    )

    yield db, chunks

    db.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_semantic_retrieval_ranks_relevant_chunks(
    retrieval_db,
):
    db, chunks = retrieval_db

    results = search_similar_chunks(
        query="How are relevant text passages ranked?",
        db=db,
        top_k=3,
    )

    assert len(results) == 3

    # The paraphrased relevant chunk has the highest similarity.
    assert results[0]["chunk_id"] == chunks[1].id

    # The exact BM25 chunk is the second-best semantic match.
    assert results[1]["chunk_id"] == chunks[0].id

    # Verify source metadata is retained.
    assert results[0]["filename"] == "retrieval_benchmark.txt"
    assert results[0]["page_number"] == 2
    assert results[0]["source_location"] == "Page 2"


def test_hybrid_retrieval_finds_both_relevant_chunks(
    retrieval_db,
):
    db, chunks = retrieval_db

    results = retrieve_hybrid_chunks(
        query="BM25 keyword relevance ranking",
        db=db,
        top_k=3,
        candidate_k=10,
    )

    retrieved_ids = [
        result["chunk_id"]
        for result in results
    ]

    relevant_ids = {
        chunks[0].id,
        chunks[1].id,
    }

    # Both relevant chunks must appear in the top two.
    assert set(retrieved_ids[:2]) == relevant_ids

    # Every result should contain its fused ranking score.
    assert all("rrf_score" in result for result in results)

    # Source information must survive hybrid fusion.
    for result in results:
        assert result["filename"] == "retrieval_benchmark.txt"
        assert result["page_number"] is not None


def test_retrieval_quality_metrics(retrieval_db):
    db, chunks = retrieval_db

    results = retrieve_hybrid_chunks(
        query="BM25 keyword relevance ranking",
        db=db,
        top_k=3,
        candidate_k=10,
    )

    relevant_ids = {
        chunks[0].id,
        chunks[1].id,
    }

    retrieved_ids = [
        result["chunk_id"]
        for result in results
    ]

    # Recall@2: fraction of relevant chunks found in top two.
    recall_at_2 = (
        len(set(retrieved_ids[:2]) & relevant_ids)
        / len(relevant_ids)
    )

    assert recall_at_2 == 1.0

    # Mean Reciprocal Rank for this single query.
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    assert reciprocal_rank > 0.0
