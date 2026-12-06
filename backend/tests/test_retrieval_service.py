
import pytest

from app.services.retrieval_service import retrieve_relevant_chunks


def test_retrieve_chunks_filters_by_similarity(monkeypatch):
    chunks = [
        {"chunk_id": 1, "similarity": 0.85},
        {"chunk_id": 2, "similarity": 0.45},
        {"chunk_id": 3, "similarity": 0.20},
    ]

    def mock_search(query, db, top_k):
        return chunks

    monkeypatch.setattr(
        "app.services.retrieval_service.search_similar_chunks",
        mock_search,
    )

    results = retrieve_relevant_chunks(
        query="test question",
        db=None,
        min_similarity=0.30,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == 1
    assert results[1]["chunk_id"] == 2


def test_retrieve_chunks_includes_similarity_equal_to_threshold(
    monkeypatch,
):
    chunks = [
        {"chunk_id": 1, "similarity": 0.30},
    ]

    monkeypatch.setattr(
        "app.services.retrieval_service.search_similar_chunks",
        lambda query, db, top_k: chunks,
    )

    results = retrieve_relevant_chunks(
        query="test question",
        db=None,
        min_similarity=0.30,
    )

    assert len(results) == 1


def test_retrieve_chunks_returns_empty_when_no_match(monkeypatch):
    chunks = [
        {"chunk_id": 1, "similarity": 0.20},
    ]

    monkeypatch.setattr(
        "app.services.retrieval_service.search_similar_chunks",
        lambda query, db, top_k: chunks,
    )

    results = retrieve_relevant_chunks(
        query="test question",
        db=None,
        min_similarity=0.30,
    )

    assert results == []


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_retrieve_chunks_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="test question",
            db=None,
            min_similarity=threshold,
        )
