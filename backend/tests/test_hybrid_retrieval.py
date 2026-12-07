
import pytest

from app.services.hybrid_retrieval import reciprocal_rank_fusion


def test_rrf_combines_rankings():
    semantic_results = [
        {"chunk_id": 1, "text": "Chunk one", "similarity": 0.9},
        {"chunk_id": 2, "text": "Chunk two", "similarity": 0.8},
    ]

    keyword_results = [
        {"chunk_id": 2, "text": "Chunk two", "keyword_score": 5.0},
        {"chunk_id": 3, "text": "Chunk three", "keyword_score": 4.0},
    ]

    results = reciprocal_rank_fusion(
        ranked_results=[
            semantic_results,
            keyword_results,
        ],
        k=60,
    )

    assert len(results) == 3

    # Chunk 2 ranks well in both retrieval methods.
    assert results[0]["chunk_id"] == 2

    assert results[0]["rrf_score"] == pytest.approx(
        (1 / 62) + (1 / 61)
    )


def test_rrf_preserves_result_metadata():
    results = reciprocal_rank_fusion(
        ranked_results=[
            [
                {
                    "chunk_id": 10,
                    "document_id": 2,
                    "filename": "notes.txt",
                    "text": "Example evidence",
                    "page_number": 3,
                    "similarity": 0.75,
                }
            ]
        ]
    )

    assert results[0]["filename"] == "notes.txt"
    assert results[0]["page_number"] == 3
    assert results[0]["text"] == "Example evidence"


def test_rrf_returns_empty_for_empty_rankings():
    results = reciprocal_rank_fusion(
        ranked_results=[[], []]
    )

    assert results == []


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            ranked_results=[],
            k=0,
        )


def test_hybrid_retrieval_combines_semantic_and_keyword_results(
    monkeypatch,
):
    from app.services import hybrid_retrieval

    semantic_results = [
        {
            "chunk_id": 1,
            "text": "Semantic result",
            "similarity": 0.90,
        },
        {
            "chunk_id": 2,
            "text": "Shared result",
            "similarity": 0.80,
        },
    ]

    keyword_results = [
        {
            "chunk_id": 2,
            "text": "Shared result",
            "keyword_score": 5.0,
        },
        {
            "chunk_id": 3,
            "text": "Keyword result",
            "keyword_score": 4.0,
        },
    ]

    monkeypatch.setattr(
        hybrid_retrieval,
        "search_similar_chunks",
        lambda query, db, top_k: semantic_results,
    )

    monkeypatch.setattr(
        hybrid_retrieval,
        "search_keyword_chunks",
        lambda query, db, top_k: keyword_results,
    )

    results = hybrid_retrieval.retrieve_hybrid_chunks(
        query="test query",
        db=None,
        top_k=3,
        candidate_k=10,
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == 2
    assert results[0]["rrf_score"] > results[1]["rrf_score"]


def test_hybrid_retrieval_respects_top_k(monkeypatch):
    from app.services import hybrid_retrieval

    results = [
        {"chunk_id": 1, "text": "First"},
        {"chunk_id": 2, "text": "Second"},
        {"chunk_id": 3, "text": "Third"},
    ]

    monkeypatch.setattr(
        hybrid_retrieval,
        "search_similar_chunks",
        lambda query, db, top_k: results,
    )

    monkeypatch.setattr(
        hybrid_retrieval,
        "search_keyword_chunks",
        lambda query, db, top_k: [],
    )

    fused_results = hybrid_retrieval.retrieve_hybrid_chunks(
        query="test query",
        db=None,
        top_k=2,
        candidate_k=10,
    )

    assert len(fused_results) == 2
