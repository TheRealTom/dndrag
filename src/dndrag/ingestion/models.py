import hashlib
from enum import StrEnum

from pydantic import BaseModel, Field


class DocType(StrEnum):
    RULES = "rules"
    CAMPAIGN_SESSION = "campaign_session"
    CHARACTER = "character"
    CAMPAIGN_STORY = "campaign_story"


class Visibility(StrEnum):
    PUBLIC = "public"
    PLAYERS = "players"
    DM = "dm"


class LoreMetadata(BaseModel):
    source: str = Field(..., min_length=2)
    doc_type: DocType
    campaign: str = Field(..., min_length=1)
    session_number: int = Field(default=0, ge=0)
    characters: str = ""
    location: str = ""
    visibility: Visibility = Visibility.PUBLIC

    def to_chroma_dict(self) -> dict[str, str | int]:
        return self.model_dump(mode="json")


class LoreChunk(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: LoreMetadata

    @staticmethod
    def make_chunk_id(source: str, index: int) -> str:
        raw = f"{source}:{index}".encode()
        return hashlib.sha256(raw).hexdigest()
