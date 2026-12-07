
from app.services.citation_validator import validate_citations


def test_valid_citations():
    answer = "Python supports lists and dictionaries [Source 1]."

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is True
    assert result["cited_sources"] == [1]
    assert result["invalid_sources"] == []
    assert result["has_citations"] is True


def test_multiple_valid_citations():
    answer = "The answer uses both sources [Source 1] [Source 2]."

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is True
    assert result["cited_sources"] == [1, 2]


def test_invalid_source_number():
    answer = "This claim cites a missing source [Source 3]."

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is False
    assert result["invalid_sources"] == [3]


def test_source_zero_is_invalid():
    answer = "This citation is invalid [Source 0]."

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is False
    assert result["invalid_sources"] == [0]


def test_answer_without_citations():
    answer = "This answer does not contain any citations."

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is False
    assert result["has_citations"] is False
    assert result["cited_sources"] == []


def test_empty_answer():
    result = validate_citations("", source_count=2)

    assert result["valid"] is False
    assert result["has_citations"] is False


def test_negative_source_count():
    import pytest

    with pytest.raises(ValueError, match="Source count cannot be negative"):
        validate_citations("Answer [Source 1]", source_count=-1)

def test_duplicate_citations_are_deduplicated():
    answer = (
        "This claim uses the same source twice "
        "[Source 1] [Source 1]."
    )

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is True
    assert result["cited_sources"] == [1]


def test_citation_matching_is_case_insensitive():
    answer = "This claim uses [source 1]."

    result = validate_citations(answer, source_count=2)

    assert result["valid"] is True
    assert result["cited_sources"] == [1]