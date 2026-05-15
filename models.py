from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class ExtractedDocument(BaseModel):
    doc_id: str
    filename: str
    raw_text: str
    structured_fields: dict
    pages: int
    extraction_method: str
    confidence: float
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    page_num: Optional[int]
    score: float


class Draft(BaseModel):
    draft_id: str
    doc_ids: list[str]
    draft_type: str
    content: str
    evidence: list[RetrievedChunk]
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class OperatorEdit(BaseModel):
    edit_id: str
    draft_id: str
    original: str
    edited: str
    submitted_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class LearnedPattern(BaseModel):
    pattern_id: str
    instruction: str
    source_edit_ids: list[str]
    created_at: str