
from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class ResearchRunCreate(BaseModel):
    question: str = Field(min_length=1, max_length=5000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Research question cannot be empty")

        return value


class ResearchRunExecuteRequest(BaseModel):
    include_web: bool = False


class ResearchAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    include_web: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Research question cannot be empty")

        return value


class ResearchRunResponse(BaseModel):
    id: int
    question: str
    status: str
    answer: str | None = None
    sources: list[dict] | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RAGSourceResponse(BaseModel):
    source_type: Literal["document", "web"] = "document"

    # Document source fields
    chunk_id: int | None = None
    document_id: int | None = None
    filename: str | None = None
    page_number: int | None = None
    source_location: str | None = None
    similarity: float | None = None

    # Web source fields
    title: str | None = None
    url: str | None = None
    score: float | None = None

    # Shared evidence content
    text: str


class ClaimVerificationResponse(BaseModel):
    claim: str
    cited_sources: list[int] = Field(default_factory=list)
    status: Literal["supported", "unsupported", "uncertain"]
    explanation: str


class ResearchReportSection(BaseModel):
    heading: str
    content: str
    cited_sources: list[int] = Field(default_factory=list)


class ResearchReportResponse(BaseModel):
    title: str
    executive_summary: str
    sections: list[ResearchReportSection] = Field(
        default_factory=list,
    )
    conclusion: str
    limitations: list[str] = Field(default_factory=list)


class ResearchReportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    answer: str = Field(min_length=1, max_length=20000)
    sources: list[RAGSourceResponse] = Field(
        min_length=1,
        max_length=10,
    )

    @field_validator("question", "answer")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question and answer cannot be empty.")

        return value


class RAGAnswerResponse(BaseModel):
    answer: str
    sources: list[RAGSourceResponse]
    citation_valid: bool = False
    cited_sources: list[int] = Field(default_factory=list)
    invalid_sources: list[int] = Field(default_factory=list)
    claim_verifications: list[ClaimVerificationResponse] = Field(
        default_factory=list,
    )
    verification_status: Literal[
        "completed",
        "failed",
        "not_run",
    ] = "not_run"


class PlannerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Research question cannot be empty")

        return value


class ResearchSubquery(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    purpose: str = Field(min_length=1, max_length=500)

    @field_validator("query", "purpose")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Subquery fields cannot be empty")

        return value


class ResearchPlanResponse(BaseModel):
    original_question: str = Field(min_length=1, max_length=5000)
    subqueries: list[ResearchSubquery] = Field(
        min_length=2,
        max_length=5,
    )
