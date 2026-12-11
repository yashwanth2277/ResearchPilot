
import pytest

from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
)
from app.services.document_pipeline import (
    chunk_and_store_document,
    process_document_into_chunks,
)


def create_test_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    return engine


def test_process_document_into_chunks(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("A" * 2200, encoding="utf-8")

    chunks = process_document_into_chunks(
        str(file_path),
        chunk_size=1000,
        overlap=150,
    )

    assert len(chunks) == 3
    assert chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1
    assert chunks[2]["chunk_index"] == 2

    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 1000
    assert len(chunks[2]["text"]) == 500

    assert chunks[0]["text"][-150:] == chunks[1]["text"][:150]
    assert chunks[1]["text"][-150:] == chunks[2]["text"][:150]


def test_chunk_and_store_document(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("A" * 2200, encoding="utf-8")

    engine = create_test_engine()
    TestSession = sessionmaker(bind=engine)

    with TestSession() as db:
        document = Document(
            filename="sample.txt",
            stored_filename="sample.txt",
            file_path=str(file_path),
            file_type=".txt",
            file_size=2200,
            status="processed",
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        count = chunk_and_store_document(
            document.id,
            db,
            chunk_size=1000,
            overlap=150,
        )

        stored_chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
            .all()
        )

        assert count == 3
        assert len(stored_chunks) == 3
        assert [chunk.chunk_index for chunk in stored_chunks] == [0, 1, 2]
        assert stored_chunks[0].text == "A" * 1000
        assert stored_chunks[1].text == "A" * 1000
        assert stored_chunks[2].text == "A" * 500

        # Add embeddings to verify cleanup during reprocessing.
        for chunk in stored_chunks:
            db.add(
                ChunkEmbedding(
                    chunk_id=chunk.id,
                    embedding="[0.1, 0.2, 0.3]",
                    model_name="test-model",
                )
            )

        db.commit()

        assert db.query(ChunkEmbedding).count() == 3

        # Reprocessing should replace chunks and remove old embeddings.
        chunk_and_store_document(
            document.id,
            db,
            chunk_size=1000,
            overlap=150,
        )

        replacement_chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document.id)
            .all()
        )

        assert len(replacement_chunks) == 3
        assert db.query(ChunkEmbedding).count() == 0

        # Verify no orphaned chunks exist.
        orphaned_chunks = db.execute(text("""
            SELECT dc.id
            FROM document_chunks dc
            LEFT JOIN documents d ON d.id = dc.document_id
            WHERE d.id IS NULL
        """)).fetchall()

        assert orphaned_chunks == []

        # Verify no orphaned embeddings exist.
        orphaned_embeddings = db.execute(text("""
            SELECT ce.id
            FROM chunk_embeddings ce
            LEFT JOIN document_chunks dc ON dc.id = ce.chunk_id
            WHERE dc.id IS NULL
        """)).fetchall()

        assert orphaned_embeddings == []

    engine.dispose()


def test_sqlite_foreign_keys_are_enabled():
    engine = create_test_engine()

    with engine.connect() as connection:
        foreign_keys = connection.execute(
            text("PRAGMA foreign_keys")
        ).scalar()

        assert foreign_keys == 1

    engine.dispose()


def test_foreign_key_prevents_orphaned_chunks():
    engine = create_test_engine()
    TestSession = sessionmaker(bind=engine)

    with TestSession() as db:
        invalid_chunk = DocumentChunk(
            document_id=999,
            chunk_index=0,
            text="Invalid document reference",
        )

        db.add(invalid_chunk)

        with pytest.raises(IntegrityError):
            db.commit()

        db.rollback()

        assert db.query(DocumentChunk).count() == 0

    engine.dispose()
