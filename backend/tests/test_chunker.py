
import pytest

from app.services.chunker import chunk_text
from app.services.chunker import chunk_sections, chunk_text

def test_chunk_text_returns_single_chunk_for_short_text():
    text = "ResearchPilot is an evidence-based research engine."

    chunks = chunk_text(text)

    assert chunks == [text]


def test_chunk_text_splits_long_text_with_overlap():
    text = "A" * 2500

    chunks = chunk_text(text, chunk_size=1000, overlap=150)

    assert len(chunks) == 3
    assert len(chunks[0]) == 1000
    assert len(chunks[1]) == 1000
    assert len(chunks[2]) == 800
    assert chunks[0][-150:] == chunks[1][:150]
    assert chunks[1][-150:] == chunks[2][:150]


def test_chunk_text_returns_empty_list_for_empty_text():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_chunk_text_rejects_invalid_settings(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text(
            "Some text to chunk.",
            chunk_size=chunk_size,
            overlap=overlap,
        )


def test_chunk_sections_preserves_source_metadata():
    sections = [
        {
            "text": "A" * 1200,
            "page_number": 3,
            "source_location": "Page 3",
        },
        {
            "text": "Second section text.",
            "page_number": 4,
            "source_location": "Page 4",
        },
    ]

    chunks = chunk_sections(
        sections,
        chunk_size=1000,
        overlap=150,
    )

    assert len(chunks) == 3

    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["source_location"] == "Page 3"

    assert chunks[1]["chunk_index"] == 1
    assert chunks[1]["page_number"] == 3

    assert chunks[2]["chunk_index"] == 2
    assert chunks[2]["page_number"] == 4
    assert chunks[2]["text"] == "Second section text."


def test_chunk_sections_handles_empty_sections():
    assert chunk_sections([]) == []

    assert chunk_sections(
        [{"text": "   ", "page_number": None, "source_location": None}]
    ) == []
