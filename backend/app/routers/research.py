
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ResearchRun
from app.schemas import (
    RAGAnswerResponse,
    ResearchRunCreate,
    ResearchRunResponse,
)
from app.services.llm_service import generate_grounded_answer
from app.services.retrieval_service import retrieve_relevant_chunks


router = APIRouter(
    prefix="/research",
    tags=["Research"],
)


@router.post("/", response_model=ResearchRunResponse, status_code=201)
def create_research_run(
    request: ResearchRunCreate,
    db: Session = Depends(get_db),
):
    research_run = ResearchRun(
        question=request.question,
        status="pending",
    )

    db.add(research_run)
    db.commit()
    db.refresh(research_run)

    return research_run


@router.get("/", response_model=list[ResearchRunResponse])
def get_research_runs(db: Session = Depends(get_db)):
    return (
        db.query(ResearchRun)
        .order_by(ResearchRun.created_at.desc())
        .all()
    )


@router.post("/ask", response_model=RAGAnswerResponse)
def ask_question(
    request: ResearchRunCreate,
    db: Session = Depends(get_db),
):
    """Answer a question using evidence from uploaded documents."""
    try:
        retrieved_chunks = retrieve_relevant_chunks(
            query=request.question,
            db=db,
            top_k=5,
            min_similarity=0.30,
        )

        result = generate_grounded_answer(
            question=request.question,
            retrieved_chunks=retrieved_chunks,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.get("/{research_id}", response_model=ResearchRunResponse)
def get_research_run(
    research_id: int,
    db: Session = Depends(get_db),
):
    research_run = (
        db.query(ResearchRun)
        .filter(ResearchRun.id == research_id)
        .first()
    )

    if research_run is None:
        raise HTTPException(
            status_code=404,
            detail="Research run not found",
        )

    return research_run
