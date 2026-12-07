
import json
from pathlib import Path
from statistics import mean

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.services.embedding_service import (
    MODEL_NAME,
    generate_embeddings,
)
from app.services.hybrid_retrieval import retrieve_hybrid_chunks
from app.services.keyword_search import search_keyword_chunks
from app.services.vector_search import search_similar_chunks


K = 3
CORPUS_PATH = Path(__file__).with_name("evaluation_corpus.json")


def recall_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    return len(retrieved & relevant_ids) / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[int],
    relevant_ids: set[int],
) -> float:
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def create_evaluation_database():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    EvaluationSession = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )

    return engine, EvaluationSession()


def load_corpus(db):
    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        corpus = json.load(file)

    if not corpus:
        raise ValueError("Evaluation corpus is empty.")

    document = Document(
        filename="evaluation_corpus.json",
        stored_filename="evaluation_corpus.json",
        file_path=str(CORPUS_PATH.resolve()),
        file_type=".json",
        file_size=CORPUS_PATH.stat().st_size,
        status="processed",
        extracted_text="\n\n".join(
            item["text"] for item in corpus
        ),
    )

    db.add(document)
    db.flush()

    chunks = []

    for index, item in enumerate(corpus):
        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=index,
            text=item["text"],
        )

        db.add(chunk)
        chunks.append(chunk)

    db.flush()

    texts = [chunk.text for chunk in chunks]
    vectors = generate_embeddings(texts)

    for chunk, vector in zip(chunks, vectors):
        embedding = ChunkEmbedding(
            chunk_id=chunk.id,
            embedding=json.dumps(vector),
            model_name=MODEL_NAME,
        )

        db.add(embedding)

    db.commit()

    # Each query has exactly one relevant passage.
    evaluation_queries = [
        {
            "query": item["query"],
            "relevant_chunk_id": chunks[index].id,
            "passage_id": item["id"],
        }
        for index, item in enumerate(corpus)
    ]

    return evaluation_queries, len(chunks)


def evaluate_method(
    name: str,
    search_function,
    db,
    evaluation_queries: list[dict],
):
    recalls = []
    reciprocal_ranks = []

    print(f"\n{'=' * 65}")
    print(name)
    print("=" * 65)

    for item in evaluation_queries:
        query = item["query"]
        relevant_ids = {item["relevant_chunk_id"]}

        results = search_function(query, db)

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        recall = recall_at_k(
            retrieved_ids,
            relevant_ids,
            K,
        )

        mrr = reciprocal_rank(
            retrieved_ids,
            relevant_ids,
        )

        recalls.append(recall)
        reciprocal_ranks.append(mrr)

        print(f"\nQuery: {query}")
        print(f"Relevant passage: {item['passage_id']}")
        print(f"Top {K} retrieved IDs: {retrieved_ids[:K]}")
        print(f"Recall@{K}: {recall:.3f}")
        print(f"Reciprocal Rank: {mrr:.3f}")

    return {
        "method": name,
        "recall": mean(recalls),
        "mrr": mean(reciprocal_ranks),
    }


def main():
    engine, db = create_evaluation_database()

    try:
        evaluation_queries, passage_count = load_corpus(db)

        print("ResearchPilot Retrieval Evaluation")
        print(f"Evaluation passages: {passage_count}")
        print(f"Evaluation queries: {len(evaluation_queries)}")
        print(f"Evaluation cutoff: {K}")
        print("Database: temporary in-memory SQLite")
        print("Groq calls: 0")

        semantic = evaluate_method(
            name="Semantic Search",
            search_function=lambda query, session: (
                search_similar_chunks(
                    query=query,
                    db=session,
                    top_k=passage_count,
                )
            ),
            db=db,
            evaluation_queries=evaluation_queries,
        )

        keyword = evaluate_method(
            name="BM25 Keyword Search",
            search_function=lambda query, session: (
                search_keyword_chunks(
                    query=query,
                    db=session,
                    top_k=passage_count,
                )
            ),
            db=db,
            evaluation_queries=evaluation_queries,
        )

        hybrid = evaluate_method(
            name="Hybrid Retrieval (RRF)",
            search_function=lambda query, session: (
                retrieve_hybrid_chunks(
                    query=query,
                    db=session,
                    top_k=passage_count,
                    candidate_k=passage_count,
                )
            ),
            db=db,
            evaluation_queries=evaluation_queries,
        )

        results = [semantic, keyword, hybrid]

        print(f"\n{'=' * 65}")
        print("FINAL COMPARISON")
        print("=" * 65)

        print(
            f"{'Method':<28}"
            f"{'Recall@' + str(K):>12}"
            f"{'MRR':>12}"
        )

        for result in results:
            print(
                f"{result['method']:<28}"
                f"{result['recall']:>12.3f}"
                f"{result['mrr']:>12.3f}"
            )

    finally:
        db.close()
        engine.dispose()


if __name__ == "__main__":
    main()
