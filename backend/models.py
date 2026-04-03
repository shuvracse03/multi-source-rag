"""
Pydantic models for request/response schemas.
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum


class SourceType(str, Enum):
    PDF = "pdf"
    TXT = "txt"
    URL = "url"


class IngestURLRequest(BaseModel):
    url: str = Field(..., description="URL of the webpage to ingest")
    source_name: Optional[str] = Field(None, description="Optional friendly name for this source")


class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to answer", min_length=3)
    top_k: Optional[int] = Field(5, description="Number of chunks to retrieve", ge=1, le=20)


class SourceDocument(BaseModel):
    content: str = Field(..., description="The chunk content used for answering")
    source: str = Field(..., description="Source file / URL")
    page: Optional[int] = Field(None, description="Page number (for PDFs)")
    source_type: str = Field(..., description="Type: pdf | txt | url")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceDocument]
    model_used: str


class IngestResponse(BaseModel):
    success: bool
    message: str
    source_name: str
    chunks_added: int
    source_type: str


class HealthResponse(BaseModel):
    status: str
    version: str
    vector_store_docs: int
    llm_provider: str
    embedding_model: str


class DeleteResponse(BaseModel):
    success: bool
    message: str


class StatsResponse(BaseModel):
    total_documents: int
    collection_name: str
    embedding_model: str
    llm_provider: str
    llm_model: str
