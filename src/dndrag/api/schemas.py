from pydantic import BaseModel, Field

from dndrag.ingestion.models import DocType, LoreMetadata, Visibility
from dndrag.retrieval.retriever import UserRole


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    role: UserRole = UserRole.PUBLIC
    top_k: int = Field(default=4, ge=0, le=10)
    doc_type: DocType | None = None


class SourceCitation(BaseModel):
    source: str = Field(..., min_length=1)
    doc_type: DocType
    visibility: Visibility
    distance: float = Field(default=0.0, ge=0.0, le=1.0)


class AskResponse(BaseModel):
    answer: str = Field(..., min_length=1)
    role: UserRole
    sources: list[SourceCitation]


class IngestRequest(BaseModel):
    content: str = Field(..., min_length=1)
    metadata: LoreMetadata


class IngestResponse(BaseModel):
    status: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    chunks_ingested: int = Field(default=0, ge=0)
