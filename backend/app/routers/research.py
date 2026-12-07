
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ResearchRun
from app.schemas import (
    PlannerRequest,
    RAGAnswerResponse,
    ResearchAskRequest,
    ResearchPlanResponse,
    ResearchReportRequest,
    ResearchReportResponse,
    ResearchRunCreate,
    ResearchRunResponse,
)
from app.services.iterative_research import retrieve_iterative_evidence
from app.services.llm_service import generate_grounded_answer
from app.services.report_generator import generate_research_report
from app.services.research_planner import plan_research
from app.services.web_search import WebSearchError, search_web


MAX_WEB_SEARCH_QUERIES = 3
MAX_WEB_RESULTS_PER_QUERY = 5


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
    request: ResearchAskRequest,
    db: Session = Depends(get_db),
):
    """Plan research, gather evidence, and generate a grounded answer."""
    try:
        plan = plan_research(request.question)

        unique_chunks = retrieve_iterative_evidence(
            subqueries=plan["subqueries"],
            db=db,
        )

        if request.include_web:
            web_results = []
            seen_urls = {
                chunk.get("url")
                for chunk in unique_chunks
                if chunk.get("source_type") == "web"
                and chunk.get("url")
            }

            subqueries = plan["subqueries"][:MAX_WEB_SEARCH_QUERIES]

            for subquery in subqueries:
                query = subquery.get("query", "").strip()

                if not query:
                    continue

                results = search_web(
                    query=query,
                    max_results=MAX_WEB_RESULTS_PER_QUERY,
                )

                for result in results:
                    url = result.get("url")

                    if not url or url in seen_urls:
                        continue

                    seen_urls.add(url)
                    web_results.append(result)

            unique_chunks.extend(web_results)

        result = generate_grounded_answer(
            question=request.question,
            retrieved_chunks=unique_chunks,
        )

        return result

    except WebSearchError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post("/report", response_model=ResearchReportResponse)
def create_research_report(
    request: ResearchReportRequest,
):
    """Generate a structured report from an existing answer and its sources."""
    try:
        sources = [
            source.model_dump()
            for source in request.sources
        ]

        return generate_research_report(
            question=request.question,
            answer=request.answer,
            sources=sources,
        )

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
