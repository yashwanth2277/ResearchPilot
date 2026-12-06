
from app.services.document_pipeline import process_document_into_chunks

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import Document, DocumentChunk
from app.services.document_pipeline import chunk_and_store_document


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

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)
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

        # Reprocessing should replace, not duplicate, the chunks.
        chunk_and_store_document(
            document.id,
            db,
            chunk_size=1000,
            overlap=150,
        )

        assert (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document.id)
            .count()
            == 3
        )

    engine.dispose()
