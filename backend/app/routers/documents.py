
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.services.document_processor import (
    SUPPORTED_EXTENSIONS,
    extract_text,
)
from app.services.document_pipeline import chunk_and_store_document
from app.services.embedding_storage import embed_document_chunks


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

UPLOAD_DIR = Path("data/documents")
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    original_filename = Path(file.filename or "document").name
    extension = Path(original_filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    stored_filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / stored_filename

    file_size = 0
    document = None
    document_persisted = False

    try:
        with file_path.open("wb") as destination:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                file_size += len(chunk)

                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 20 MB limit",
                    )

                destination.write(chunk)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty",
            )

        sections = extract_text(str(file_path))

        extracted_text = "\n\n".join(
            (
                f"[{section['source_location']}]\n"
                if section.get("source_location")
                else ""
            )
            + section["text"]
            for section in sections
        )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in the document",
            )

        document = Document(
            filename=original_filename,
            stored_filename=stored_filename,
            file_path=str(file_path.resolve()),
            file_type=extension,
            file_size=file_size,
            status="processed",
            extracted_text=extracted_text,
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        document_persisted = True

        try:
            # Step 1: Generate and store document chunks.
            chunk_and_store_document(document.id, db)

            # Step 2: Generate and store embeddings for those chunks.
            embed_document_chunks(document.id, db)

        except Exception as exc:
            logger.exception(
                "Document chunking or embedding failed for document %s",
                document.id,
            )

            db.rollback()

            document = (
                db.query(Document)
                .filter(Document.id == document.id)
                .first()
            )

            if document is not None:
                document.status = "failed"
                document.error_message = (
                    "Document chunking or embedding generation failed."
                )
                db.commit()

            raise HTTPException(
                status_code=500,
                detail="Unable to process uploaded document",
            ) from exc

        return {
            "id": document.id,
            "filename": document.filename,
            "file_type": document.file_type,
            "file_size": document.file_size,
            "status": document.status,
            "created_at": document.created_at,
        }

    except HTTPException:
        if not document_persisted:
            file_path.unlink(missing_ok=True)
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected document upload processing failure"
        )

        db.rollback()

        if not document_persisted:
            file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Unable to process the uploaded document",
        ) from exc

    finally:
        await file.close()


@router.get("/")
def list_documents(db: Session = Depends(get_db)):
    documents = (
        db.query(Document)
        .order_by(Document.created_at.desc())
        .all()
    )

    return [
        {
            "id": document.id,
            "filename": document.filename,
            "file_type": document.file_type,
            "file_size": document.file_size,
            "status": document.status,
            "created_at": document.created_at,
        }
        for document in documents
    ]


@router.get("/{document_id}")
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    return {
        "id": document.id,
        "filename": document.filename,
        "file_type": document.file_type,
        "file_size": document.file_size,
        "status": document.status,
        "extracted_text": document.extracted_text,
        "created_at": document.created_at,
    }


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    file_path = Path(document.file_path)

    try:
        chunk_ids = [
            chunk_id
            for (chunk_id,) in db.query(DocumentChunk.id)
            .filter(DocumentChunk.document_id == document_id)
            .all()
        ]

        if chunk_ids:
            db.query(ChunkEmbedding).filter(
                ChunkEmbedding.chunk_id.in_(chunk_ids)
            ).delete(synchronize_session=False)

        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id
        ).delete(synchronize_session=False)

        db.delete(document)
        db.commit()

    except Exception:
        db.rollback()
        logger.exception(
            "Failed to delete document %s from the database",
            document_id,
        )
        raise

    try:
        file_path.unlink(missing_ok=True)
    except OSError:
        logger.exception(
            "Document %s was deleted from the database, "
            "but its physical file could not be removed",
            document_id,
        )


@router.post("/{document_id}/chunk")
def chunk_document(
    document_id: int,
    db: Session = Depends(get_db),
):
    try:
        # Regenerate chunks.
        chunk_count = chunk_and_store_document(document_id, db)

        # Generate embeddings for the replacement chunks.
        embedding_count = embed_document_chunks(document_id, db)

    except ValueError as exc:
        db.rollback()
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        db.rollback()
        logger.exception(
            "Failed to chunk and embed document %s",
            document_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to chunk and embed document",
        ) from exc

    return {
        "document_id": document_id,
        "chunk_count": chunk_count,
        "embedding_count": embedding_count,
        "status": "processed",
    }


@router.get("/{document_id}/chunks")
def get_document_chunks(
    document_id: int,
    db: Session = Depends(get_db),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    return [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "page_number": chunk.page_number,
            "source_location": chunk.source_location,
        }
        for chunk in chunks
    ]
