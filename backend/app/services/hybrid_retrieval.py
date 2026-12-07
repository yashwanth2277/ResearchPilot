
from sqlalchemy.orm import Session

from app.services.keyword_search import search_keyword_chunks
from app.services.vector_search import search_similar_chunks


def reciprocal_rank_fusion(
    ranked_results: list[list[dict]],
    k: int = 60,
) -> list[dict]:
    """Combine multiple ranked result lists using RRF."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    fused_scores = {}
    chunk_data = {}

    for results in ranked_results:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result.copy()

    fused_results = []

    for chunk_id, result in chunk_data.items():
        result["rrf_score"] = fused_scores[chunk_id]
        fused_results.append(result)

    fused_results.sort(
        key=lambda result: result["rrf_score"],
        reverse=True,
    )

    return fused_results


def retrieve_hybrid_chunks(
    query: str,
    db: Session,
    top_k: int = 5,
    candidate_k: int = 20,
) -> list[dict]:
    """Retrieve and fuse semantic and keyword search results."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero.")

    semantic_results = search_similar_chunks(
        query=query,
        db=db,
        top_k=candidate_k,
    )

    keyword_results = search_keyword_chunks(
        query=query,
        db=db,
        top_k=candidate_k,
    )

    fused_results = reciprocal_rank_fusion(
        ranked_results=[
            semantic_results,
            keyword_results,
        ]
    )

    return fused_results[:top_k]
