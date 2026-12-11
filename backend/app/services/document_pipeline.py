
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ChunkEmbedding, Document, DocumentChunk
from app.services.chunker import chunk_sections
from app.services.document_processor import extract_text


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

    # Select existing chunk IDs belonging to this document.
    existing_chunk_ids = select(DocumentChunk.id).where(
        DocumentChunk.document_id == document_id
    )

    # Delete embeddings before deleting their associated chunks.
    db.query(ChunkEmbedding).filter(
        ChunkEmbedding.chunk_id.in_(existing_chunk_ids)
    ).delete(synchronize_session=False)

    # Delete existing chunks before inserting replacements.
    db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_id
    ).delete(synchronize_session=False)

    # Flush deletions and clear stale ORM identities.
    db.flush()
    db.expire_all()

    # Store the newly generated chunks.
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
