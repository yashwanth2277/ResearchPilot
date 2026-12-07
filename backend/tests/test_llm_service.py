
from types import SimpleNamespace

from app.services.llm_service import generate_grounded_answer


def test_generate_answer_without_evidence_does_not_call_groq(
    monkeypatch,
):
    def fail_if_called():
        raise AssertionError("Groq client should not be initialized")

    monkeypatch.setattr(
        "app.services.llm_service.get_groq_client",
        fail_if_called,
    )

    result = generate_grounded_answer(
        question="What is ResearchPilot?",
        retrieved_chunks=[],
    )

    assert result["answer"] == (
        "I couldn't find relevant information "
        "in the uploaded documents."
    )
    assert result["sources"] == []
    assert result["citation_valid"] is False
    assert result["cited_sources"] == []
    assert result["invalid_sources"] == []


def make_mock_chunk(
    chunk_id=1,
    document_id=1,
):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "filename": "researchpilot.txt",
        "text": "ResearchPilot is an evidence-grounded research assistant.",
        "page_number": 1,
        "source_location": None,
        "similarity": 0.85,
    }


def mock_groq_response(answer):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=answer)
            )
        ]
    )


def test_generate_answer_with_valid_citation(monkeypatch):
    answer = "ResearchPilot is a research assistant [Source 1]."

    monkeypatch.setattr(
        "app.services.llm_service.get_groq_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: mock_groq_response(answer)
                )
            )
        ),
    )

    result = generate_grounded_answer(
        question="What is ResearchPilot?",
        retrieved_chunks=[make_mock_chunk()],
    )

    assert result["answer"] == answer
    assert len(result["sources"]) == 1
    assert result["citation_valid"] is True
    assert result["cited_sources"] == [1]
    assert result["invalid_sources"] == []


def test_generate_answer_with_missing_citation(monkeypatch):
    answer = "ResearchPilot is a research assistant."

    monkeypatch.setattr(
        "app.services.llm_service.get_groq_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: mock_groq_response(answer)
                )
            )
        ),
    )

    result = generate_grounded_answer(
        question="What is ResearchPilot?",
        retrieved_chunks=[make_mock_chunk()],
    )

    assert result["citation_valid"] is False
    assert result["cited_sources"] == []
    assert result["invalid_sources"] == []


def test_generate_answer_with_invalid_source_number(monkeypatch):
    answer = "ResearchPilot is a research assistant [Source 2]."

    monkeypatch.setattr(
        "app.services.llm_service.get_groq_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: mock_groq_response(answer)
                )
            )
        ),
    )

    result = generate_grounded_answer(
        question="What is ResearchPilot?",
        retrieved_chunks=[make_mock_chunk()],
    )

    assert result["citation_valid"] is False
    assert result["cited_sources"] == [2]
    assert result["invalid_sources"] == [2]
