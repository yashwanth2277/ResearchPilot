
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResearchRunCreate(BaseModel):
    question: str = Field(min_length=1, max_length=5000)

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
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RAGSourceResponse(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    text: str
    page_number: int | None = None
    source_location: str | None = None
    similarity: float


class RAGAnswerResponse(BaseModel):
    answer: str
    sources: list[RAGSourceResponse]
