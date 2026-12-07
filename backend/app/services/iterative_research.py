
from sqlalchemy.orm import Session

from app.services.retrieval_service import retrieve_hybrid_relevant_chunks


MAX_SUBQUERY_RESULTS = 5
MAX_RESEARCH_EVIDENCE_CHUNKS = 10
MAX_FOLLOW_UP_QUERIES = 3


def retrieve_iterative_evidence(
    subqueries: list[dict],
    db: Session,
) -> list[dict]:
    """Retrieve evidence with one bounded follow-up round for evidence gaps."""
    combined_chunks = {}
    retrieval_order = []
    unresolved_queries = []

    # Initial retrieval
    for subquery in subqueries:
        query = subquery["query"]

        retrieved_chunks = retrieve_hybrid_relevant_chunks(
            query=query,
            db=db,
            top_k=MAX_SUBQUERY_RESULTS,
            candidate_k=20,
        )

        new_chunks_found = 0

        for chunk in retrieved_chunks:
            chunk_id = chunk["chunk_id"]

            if chunk_id not in combined_chunks:
                combined_chunks[chunk_id] = chunk
                retrieval_order.append(chunk_id)
                new_chunks_found += 1

            elif (
                chunk.get("similarity", 0.0)
                > combined_chunks[chunk_id].get("similarity", 0.0)
            ):
                combined_chunks[chunk_id] = chunk

        # No results or only duplicate evidence indicates a retrieval gap.
        if new_chunks_found == 0:
            unresolved_queries.append(query)

    # One bounded follow-up round.
    for query in unresolved_queries[:MAX_FOLLOW_UP_QUERIES]:
        follow_up_query = f"{query} key details and supporting evidence"

        retrieved_chunks = retrieve_hybrid_relevant_chunks(
            query=follow_up_query,
            db=db,
            top_k=MAX_SUBQUERY_RESULTS,
            candidate_k=20,
        )

        for chunk in retrieved_chunks:
            chunk_id = chunk["chunk_id"]

            if chunk_id not in combined_chunks:
                combined_chunks[chunk_id] = chunk
                retrieval_order.append(chunk_id)

            elif (
                chunk.get("similarity", 0.0)
                > combined_chunks[chunk_id].get("similarity", 0.0)
            ):
                combined_chunks[chunk_id] = chunk

    return [
        combined_chunks[chunk_id]
        for chunk_id in retrieval_order
    ][:MAX_RESEARCH_EVIDENCE_CHUNKS]
