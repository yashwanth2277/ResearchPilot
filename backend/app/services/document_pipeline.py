
from app.services.chunker import chunk_sections
from app.services.document_processor import extract_text
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk

def process_document_into_chunks(
    file_path: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict]:
    sections = extract_text(file_path)

    return chunk_sections(
        sections,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def chunk_and_store_document(
    document_id: int,
    db: Session,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> int:
    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    if document is None:
        raise ValueError("Document not found")

    chunks = process_document_into_chunks(
        document.file_path,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    # Remove previous chunks if this document is reprocessed.
    db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_id
    ).delete()

    for chunk in chunks:
        db.add(
            DocumentChunk(
                document_id=document_id,
                chunk_index=chunk["chunk_index"],
                text=chunk["text"],
                page_number=chunk["page_number"],
                source_location=chunk["source_location"],
            )
        )

    db.commit()

    return len(chunks)
