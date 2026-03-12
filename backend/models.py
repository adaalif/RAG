from pydantic import BaseModel
from typing import Optional


class NotebookCreate(BaseModel):
    name: str


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class SourceInfo(BaseModel):
    filename: str
    chunk_count: int


class NotebookInfo(BaseModel):
    id: str
    name: str
    created_at: str
    sources: list[str]
