
import re


SOURCE_CITATION_PATTERN = re.compile(
    r"\[Source\s+(\d+)\]",
    re.IGNORECASE,
)


def validate_citations(
    answer: str,
    source_count: int,
) -> dict:
    """Validate source references in a generated answer."""
    if source_count < 0:
        raise ValueError("Source count cannot be negative.")

    if not answer or not answer.strip():
        return {
            "valid": False,
            "cited_sources": [],
            "invalid_sources": [],
            "has_citations": False,
        }

    cited_numbers = {
        int(match)
        for match in SOURCE_CITATION_PATTERN.findall(answer)
    }

    invalid_numbers = sorted(
        number
        for number in cited_numbers
        if number < 1 or number > source_count
    )

    has_citations = bool(cited_numbers)

    return {
        "valid": has_citations and not invalid_numbers,
        "cited_sources": sorted(cited_numbers),
        "invalid_sources": invalid_numbers,
        "has_citations": has_citations,
    }
