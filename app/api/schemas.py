from pydantic import BaseModel, Field
from typing import Optional

class IngestRequest(BaseModel):
    collection: Optional[str] = None   # override default collection

class IngestResponse(BaseModel):
    status: str
    filename: str
    chunks_created: int
    collection: str

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    collection: Optional[str] = None
    k: Optional[int] = Field(default=None, ge=1, le=10)

class Source(BaseModel):
    filename: str
    page: int
    chunk_index: int
    relevance_score: float

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    model: str
    retrieval_ms: float
    generation_ms: float
    mlflow_run_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    services: dict[str, str]