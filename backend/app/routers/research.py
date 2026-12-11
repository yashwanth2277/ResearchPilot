
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import update
from sqlalchemy.orm import Session

from app.config import settings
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
    ResearchRunExecuteRequest,
    ResearchRunResponse,
)
from app.services.iterative_research import retrieve_iterative_evidence
from app.services.llm_service import (
    LLMConfigurationError,
    generate_grounded_answer,
)
from app.services.report_generator import generate_research_report
from app.services.research_planner import plan_research
from app.services.web_search import WebSearchError, search_web


logger = logging.getLogger(__name__)

MAX_WEB_SEARCH_QUERIES = 3
MAX_WEB_RESULTS_PER_QUERY = min(
    max(settings.web_search_max_results, 1),
    20,
)


router = APIRouter(
    prefix="/research",
    tags=["Research"],
)


def execute_research(
    question: str,
    include_web: bool,
    db: Session,
):
    """Run the research pipeline and return its grounded answer."""
    plan = plan_research(question)

    unique_chunks = retrieve_iterative_evidence(
        subqueries=plan["subqueries"],
        db=db,
    )

    if include_web:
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

    return generate_grounded_answer(
        question=question,
        retrieved_chunks=unique_chunks,
    )


def serialize_research_run(research_run: ResearchRun) -> dict:
    """Convert a database research run into response-compatible data."""
    sources = None

    if research_run.sources:
        try:
            sources = json.loads(research_run.sources)
        except (TypeError, json.JSONDecodeError):
            sources = []

    return {
        "id": research_run.id,
        "question": research_run.question,
        "status": research_run.status,
        "answer": research_run.answer,
        "sources": sources,
        "error_message": research_run.error_message,
        "created_at": research_run.created_at,
        "updated_at": research_run.updated_at,
    }


def mark_research_failed(
    db: Session,
    research_id: int,
    error_message: str,
):
    """Persist a failed status and its error message."""
    db.rollback()

    research_run = (
        db.query(ResearchRun)
        .filter(ResearchRun.id == research_id)
        .first()
    )

    if research_run is not None:
        research_run.status = "failed"
        research_run.error_message = error_message
        db.commit()


@router.post(
    "/",
    response_model=ResearchRunResponse,
    status_code=201,
)
def create_research_run(
    request: ResearchRunCreate,
    db: Session = Depends(get_db),
):
    """Create a new pending research run."""
    research_run = ResearchRun(
        question=request.question,
        status="pending",
    )

    db.add(research_run)
    db.commit()
    db.refresh(research_run)

    return serialize_research_run(research_run)


@router.get(
    "/",
    response_model=list[ResearchRunResponse],
)
def get_research_runs(
    db: Session = Depends(get_db),
):
    """Retrieve all research runs, newest first."""
    research_runs = (
        db.query(ResearchRun)
        .order_by(ResearchRun.created_at.desc())
        .all()
    )

    return [
        serialize_research_run(research_run)
        for research_run in research_runs
    ]


@router.get(
    "/{research_id}",
    response_model=ResearchRunResponse,
)
def get_research_run(
    research_id: int,
    db: Session = Depends(get_db),
):
    """Retrieve a research run by its ID."""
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

    return serialize_research_run(research_run)


@router.post(
    "/plan",
    response_model=ResearchPlanResponse,
)
def create_research_plan(
    request: PlannerRequest,
):
    """Create a research plan without retrieving documents or answering."""
    try:
        return plan_research(request.question)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post(
    "/ask",
    response_model=RAGAnswerResponse,
)
def ask_question(
    request: ResearchAskRequest,
    db: Session = Depends(get_db),
):
    """Plan research, gather evidence, and generate a grounded answer."""
    try:
        return execute_research(
            question=request.question,
            include_web=request.include_web,
            db=db,
        )

    except WebSearchError as exc:
        logger.exception("Web research failed")

        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except LLMConfigurationError as exc:
        logger.exception("LLM service configuration error")

        raise HTTPException(
            status_code=503,
            detail="The research service is not configured correctly.",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Research question failed")

        raise HTTPException(
            status_code=500,
            detail="Research execution failed. Check the backend terminal.",
        ) from exc


@router.post(
    "/{research_id}/execute",
    response_model=ResearchRunResponse,
)
def execute_research_run(
    research_id: int,
    request: ResearchRunExecuteRequest,
    db: Session = Depends(get_db),
):
    """Execute a pending research run with an atomic execution claim."""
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

    # Atomically claim the research run.
    # Only one request can change its status from pending to in_progress.
    claim_result = db.execute(
        update(ResearchRun)
        .where(
            ResearchRun.id == research_id,
            ResearchRun.status == "pending",
        )
        .values(
            status="in_progress",
            error_message=None,
        )
        .execution_options(synchronize_session=False)
    )

    if claim_result.rowcount != 1:
        db.rollback()

        raise HTTPException(
            status_code=409,
            detail=(
                "Research run has already been executed "
                "or is currently executing"
            ),
        )

    db.commit()
    db.refresh(research_run)

    try:
        result = execute_research(
            question=research_run.question,
            include_web=request.include_web,
            db=db,
        )

        answer = result["answer"]
        sources = result.get("sources", [])

        research_run.answer = answer
        research_run.sources = json.dumps(
            sources,
            ensure_ascii=False,
        )
        research_run.status = "completed"
        research_run.error_message = None

        db.commit()
        db.refresh(research_run)

        return serialize_research_run(research_run)

    except WebSearchError as exc:
        logger.exception(
            "Web research failed for research run %s",
            research_id,
        )

        mark_research_failed(
            db=db,
            research_id=research_id,
            error_message=str(exc),
        )

        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except LLMConfigurationError as exc:
        logger.exception(
            "LLM configuration error for research run %s",
            research_id,
        )

        mark_research_failed(
            db=db,
            research_id=research_id,
            error_message="Research service configuration error.",
        )

        raise HTTPException(
            status_code=503,
            detail="The research service is not configured correctly.",
        ) from exc

    except ValueError as exc:
        logger.exception(
            "Research validation failed for research run %s",
            research_id,
        )

        mark_research_failed(
            db=db,
            research_id=research_id,
            error_message=str(exc),
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unexpected research execution error for run %s",
            research_id,
        )

        mark_research_failed(
            db=db,
            research_id=research_id,
            error_message="Research execution failed. Check backend logs.",
        )

        raise HTTPException(
            status_code=500,
            detail="Research execution failed. Check the backend terminal.",
        ) from exc


@router.post(
    "/report",
    response_model=ResearchReportResponse,
)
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
