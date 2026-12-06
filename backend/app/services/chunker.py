
def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def chunk_sections(
    sections: list[dict],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict]:
    chunks = []

    for section in sections:
        section_chunks = chunk_text(
            section["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for text in section_chunks:
            chunks.append(
                {
                    "text": text,
                    "chunk_index": len(chunks),
                    "page_number": section.get("page_number"),
                    "source_location": section.get("source_location"),
                }
            )

    return chunks
