"""
FastAPI application — POST /api/ask endpoint for grounded Q&A.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.orchestration import grounded_query

app = FastAPI(
    title="Grounded Q&A Service",
    description="SAP Document Grounding + OrchestrationService backend",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    max_chunks: int = Field(default=6, ge=1, le=20)


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    chunk_count: int
    grounded: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse)
def ask(body: AskRequest):
    try:
        result = grounded_query(
            question=body.question,
            max_chunks=body.max_chunks,
        )
        return AskResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
