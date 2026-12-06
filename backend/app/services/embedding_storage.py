
import json

from sqlalchemy.orm import Session

from app.models import ChunkEmbedding, DocumentChunk
from app.services.embedding_service import generate_embeddings, MODEL_NAME


def embed_document_chunks(
    document_id: int,
    db: Session,
) -> int:
    """Generate and store embeddings for all chunks of a document."""
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    if not chunks:
        return 0

    texts = [chunk.text for chunk in chunks]
    embeddings = generate_embeddings(texts)

    chunk_ids = [chunk.id for chunk in chunks]

    # Delete existing embeddings for these chunks.
    db.query(ChunkEmbedding).filter(
        ChunkEmbedding.chunk_id.in_(chunk_ids)
    ).delete(synchronize_session=False)

    # Execute the deletion before inserting replacement embeddings.
    db.flush()

    # Store the newly generated embeddings.
    for chunk, vector in zip(chunks, embeddings):
        db.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                embedding=json.dumps(vector),
                model_name=MODEL_NAME,
            )
        )

    db.commit()

    return len(embeddings)
