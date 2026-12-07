
from types import SimpleNamespace

import pytest

from app.services.claim_verifier import verify_claims


def make_mock_client(response_content):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=response_content
                            )
                        )
                    ]
                )
            )
        )
    )


def make_source():
    return {
        "chunk_id": 10,
        "document_id": 1,
        "filename": "researchpilot.txt",
        "text": "ResearchPilot is an evidence-grounded research assistant.",
        "page_number": 1,
        "source_location": None,
        "similarity": 0.85,
    }


def test_verify_claims_returns_supported_claim():
    response_content = """
    {
        "claims": [
            {
                "claim": "ResearchPilot is an evidence-grounded research assistant.",
                "cited_sources": [1],
                "status": "supported",
                "explanation": "Source 1 directly supports this claim."
            }
        ]
    }
    """

    result = verify_claims(
        answer="ResearchPilot is an evidence-grounded research assistant [Source 1].",
        sources=[make_source()],
        client=make_mock_client(response_content),
    )

    assert len(result) == 1
    assert result[0]["status"] == "supported"
    assert result[0]["cited_sources"] == [1]


def test_verify_claims_marks_nonexistent_source_uncertain():
    response_content = """
    {
        "claims": [
            {
                "claim": "ResearchPilot is an AI research assistant.",
                "cited_sources": [3],
                "status": "supported",
                "explanation": "The source supports this claim."
            }
        ]
    }
    """

    result = verify_claims(
        answer="ResearchPilot is an AI research assistant [Source 3].",
        sources=[make_source()],
        client=make_mock_client(response_content),
    )

    assert result[0]["status"] == "uncertain"
    assert result[0]["cited_sources"] == []
    assert "not available" in result[0]["explanation"]


def test_verify_claims_returns_empty_without_answer_or_sources():
    def fail_if_called(**kwargs):
        raise AssertionError("Verifier should not be called")

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=fail_if_called)
        )
    )

    assert verify_claims("", [make_source()], client=client) == []
    assert verify_claims("Some answer", [], client=client) == []


def test_verify_claims_rejects_invalid_json():
    client = make_mock_client("not valid JSON")

    with pytest.raises(
        ValueError,
        match="Claim verifier returned an invalid response",
    ):
        verify_claims(
            answer="Some claim [Source 1].",
            sources=[make_source()],
            client=client,
        )


def test_verify_claims_rejects_invalid_status():
    response_content = """
    {
        "claims": [
            {
                "claim": "Some claim.",
                "cited_sources": [1],
                "status": "probably true",
                "explanation": "Invalid status."
            }
        ]
    }
    """

    with pytest.raises(
        ValueError,
        match="Claim verifier returned an invalid response",
    ):
        verify_claims(
            answer="Some claim [Source 1].",
            sources=[make_source()],
            client=make_mock_client(response_content),
        )


def test_verify_claims_rejects_non_object_json():
    client = make_mock_client("[]")

    with pytest.raises(
        ValueError,
        match="Claim verifier returned an invalid response",
    ):
        verify_claims(
            answer="Some claim [Source 1].",
            sources=[make_source()],
            client=client,
        )
