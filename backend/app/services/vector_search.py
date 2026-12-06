
import json

import numpy as np
from sqlalchemy.orm import Session

from app.models import ChunkEmbedding, Document, DocumentChunk
from app.services.embedding_service import generate_embedding


def search_similar_chunks(
    query: str,
    db: Session,
    top_k: int = 5,
) -> list[dict]:
    """Find the most similar document chunks to a query."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = np.array(
        generate_embedding(query),
        dtype=np.float32,
    )

    rows = (
        db.query(ChunkEmbedding, DocumentChunk, Document)
        .join(
            DocumentChunk,
            ChunkEmbedding.chunk_id == DocumentChunk.id,
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .all()
    )

    if not rows:
        return []

    results = []

    for stored_embedding, chunk, document in rows:
        vector = np.array(
            json.loads(stored_embedding.embedding),
            dtype=np.float32,
        )

        similarity = float(np.dot(query_embedding, vector))

        results.append(
            {
                "chunk_id": chunk.id,
                "document_id": document.id,
                "filename": document.filename,
                "text": chunk.text,
                "page_number": chunk.page_number,
                "source_location": chunk.source_location,
                "similarity": similarity,
            }
        )

    results.sort(
        key=lambda result: result["similarity"],
        reverse=True,
    )

    return results[:top_k]
