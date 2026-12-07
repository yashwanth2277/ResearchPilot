
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ResearchRun
from app.schemas import (
    PlannerRequest,
    RAGAnswerResponse,
    ResearchPlanResponse,
    ResearchRunCreate,
    ResearchRunResponse,
)
from app.services.iterative_research import retrieve_iterative_evidence
from app.services.llm_service import generate_grounded_answer
from app.services.research_planner import plan_research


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


@router.post("/plan", response_model=ResearchPlanResponse)
def create_research_plan(request: PlannerRequest):
    """Create a research plan without retrieving documents or answering."""
    try:
        return plan_research(request.question)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post("/ask", response_model=RAGAnswerResponse)
def ask_question(
    request: ResearchRunCreate,
    db: Session = Depends(get_db),
):
    """Plan research, gather evidence iteratively, and generate a grounded answer."""
    try:
        plan = plan_research(request.question)

        unique_chunks = retrieve_iterative_evidence(
            subqueries=plan["subqueries"],
            db=db,
        )

        result = generate_grounded_answer(
            question=request.question,
            retrieved_chunks=unique_chunks,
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
