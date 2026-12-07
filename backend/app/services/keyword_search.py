
import re

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk


def tokenize_text(text: str) -> list[str]:
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def search_keyword_chunks(
    query: str,
    db: Session,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve document chunks using BM25 keyword ranking."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    rows = (
        db.query(DocumentChunk, Document)
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .order_by(DocumentChunk.id)
        .all()
    )

    if not rows:
        return []

    corpus = [
        tokenize_text(chunk.text)
        for chunk, document in rows
    ]

    # BM25 requires a non-empty tokenized corpus.
    if not any(corpus):
        return []

    tokenized_query = tokenize_text(query)

    if not tokenized_query:
        return []

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenized_query)

    results = []

    for index, (chunk, document) in enumerate(rows):
        results.append(
            {
                "chunk_id": chunk.id,
                "document_id": document.id,
                "filename": document.filename,
                "text": chunk.text,
                "page_number": chunk.page_number,
                "source_location": chunk.source_location,
                "keyword_score": float(scores[index]),
            }
        )

    results.sort(
        key=lambda result: result["keyword_score"],
        reverse=True,
    )

    return results[:top_k]
