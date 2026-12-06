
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
