
from sqlalchemy.orm import Session

from app.services.vector_search import search_similar_chunks


def retrieve_relevant_chunks(
    query: str,
    db: Session,
    top_k: int = 5,
    min_similarity: float = 0.30,
) -> list[dict]:
    """Retrieve relevant chunks above a similarity threshold."""
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between 0 and 1.")

    results = search_similar_chunks(
        query=query,
        db=db,
        top_k=top_k,
    )

    return [
        result
        for result in results
        if result["similarity"] >= min_similarity
    ]
