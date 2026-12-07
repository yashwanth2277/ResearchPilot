
from app.services import iterative_research


def make_chunk(chunk_id: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": 1,
        "filename": "test.txt",
        "text": f"Evidence chunk {chunk_id}",
        "similarity": 0.8,
    }


def test_iterative_retrieval_follows_up_on_duplicate_evidence(monkeypatch):
    calls = []

    def mock_retrieval(query, db, top_k, candidate_k):
        calls.append(query)

        if query == "first question":
            return [make_chunk(1)]

        if query == "second question":
            return [make_chunk(1)]

        if query == "second question key details and supporting evidence":
            return [make_chunk(2)]

        return []

    monkeypatch.setattr(
        iterative_research,
        "retrieve_hybrid_relevant_chunks",
        mock_retrieval,
    )

    result = iterative_research.retrieve_iterative_evidence(
        subqueries=[
            {"query": "first question"},
            {"query": "second question"},
        ],
        db=None,
    )

    assert [chunk["chunk_id"] for chunk in result] == [1, 2]
    assert len(calls) == 3


def test_iterative_retrieval_limits_follow_up_queries(monkeypatch):
    calls = []

    def mock_retrieval(query, db, top_k, candidate_k):
        calls.append(query)
        return []

    monkeypatch.setattr(
        iterative_research,
        "retrieve_hybrid_relevant_chunks",
        mock_retrieval,
    )

    result = iterative_research.retrieve_iterative_evidence(
        subqueries=[
            {"query": f"question {i}"}
            for i in range(5)
        ],
        db=None,
    )

    # Five initial queries plus at most three follow-up queries.
    assert len(calls) == 8
    assert result == []


def test_iterative_retrieval_caps_final_evidence(monkeypatch):
    def mock_retrieval(query, db, top_k, candidate_k):
        return [make_chunk(i) for i in range(1, 13)]

    monkeypatch.setattr(
        iterative_research,
        "retrieve_hybrid_relevant_chunks",
        mock_retrieval,
    )

    result = iterative_research.retrieve_iterative_evidence(
        subqueries=[{"query": "test question"}],
        db=None,
    )

    assert len(result) == 10
