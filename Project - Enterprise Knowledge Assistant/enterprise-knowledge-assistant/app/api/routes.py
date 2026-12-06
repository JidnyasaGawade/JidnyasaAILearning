"""Application API routes (everything except /health, which lives on the
app directly in app/main.py so it works even when these fail).

Routes are plain `def`, not `async def`: ingestion, retrieval and LLM calls
here are blocking, and FastAPI runs sync routes in a threadpool. An
`async def` route that calls blocking code would stall the event loop for
every other request.
"""

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth import authenticate_user, create_access_token
from app.api.chat_service import answer_question
from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db import models
from app.db.session import get_db
from app.ingestion import indexers

router = APIRouter(prefix="/api/v1", tags=["knowledge-assistant"])


# --------------------------------------------------------------------- auth --
class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


@router.post("/auth/token", response_model=Token, tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends()) -> Token:
    if not authenticate_user(form.username, form.password):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(
        access_token=create_access_token(form.username),
        expires_in_minutes=get_settings().jwt_expire_minutes,
    )


# ---------------------------------------------------------------- documents --
class DocumentOut(BaseModel):
    id: int
    filename: str
    file_type: str
    size_bytes: int
    page_count: int | None
    chunk_count: int
    ingested_at: datetime | None

    model_config = {"from_attributes": True}


class UploadOut(BaseModel):
    status: Literal["ingested", "duplicate"]
    document: DocumentOut


@router.post("/documents", response_model=UploadOut, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile = File(..., description="PDF, DOCX, TXT or MD"),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
) -> UploadOut:
    result = indexers.ingest_bytes(db, file.filename or "upload.txt", file.file.read())
    return UploadOut(
        status="duplicate" if result.duplicate else "ingested",
        document=DocumentOut.model_validate(result.document),
    )


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db), user: str = Depends(get_current_user)) -> list[DocumentOut]:
    rows = db.scalars(select(models.Document).order_by(models.Document.ingested_at.desc()))
    return [DocumentOut.model_validate(r) for r in rows]


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: int, db: Session = Depends(get_db), user: str = Depends(get_current_user)
) -> None:
    indexers.delete_document(db, document_id)


@router.post("/documents/reindex")
def reindex(db: Session = Depends(get_db), user: str = Depends(get_current_user)) -> dict:
    """Re-syncs Chroma with the registry (the same code that runs on startup)."""
    return indexers.rebuild_index_from_registry(db)


# --------------------------------------------------------------------- chat --
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(description="The employee's question.")
    pipeline: Literal["agent", "naive"] = "agent"
    retrieval_mode: Literal["vector", "hybrid", "hybrid+rerank"] | None = Field(
        default=None, description="Overrides RETRIEVAL_MODE for this request."
    )
    history: list[Turn] = Field(default_factory=list, max_length=10)
    include_contexts: bool = Field(
        default=False, description="Return full retrieved chunk texts (used by eval)."
    )


class Citation(BaseModel):
    id: int
    source: str
    page: int | None = None
    chunk_id: str | None = None
    text: str
    score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str | None
    pipeline: str
    retrieval_mode: str
    attempts: int
    latency_ms: int
    usage: dict
    trace: list[dict]
    contexts: list[str] | None = None


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest, db: Session = Depends(get_db), user: str = Depends(get_current_user)
) -> ChatResponse:
    result = answer_question(
        req.question,
        pipeline=req.pipeline,
        retrieval_mode=req.retrieval_mode,
        history=[t.model_dump() for t in req.history],
        include_contexts=req.include_contexts,
    )
    db.add(
        models.ChatHistory(
            username=user,
            question=req.question,
            answer=result["answer"],
            pipeline=result["pipeline"],
            retrieval_mode=result["retrieval_mode"],
            refused=result["refused"],
            citations=result["citations"],
            latency_ms=result["latency_ms"],
            input_tokens=result["usage"]["input_tokens"],
            output_tokens=result["usage"]["output_tokens"],
            cost_usd=result["usage"]["cost_usd"],
        )
    )
    db.commit()
    return ChatResponse(**result)


class HistoryOut(BaseModel):
    id: int
    question: str
    answer: str
    pipeline: str
    retrieval_mode: str
    refused: bool
    latency_ms: int
    cost_usd: float
    created_at: datetime | None

    model_config = {"from_attributes": True}


@router.get("/chat/history", response_model=list[HistoryOut])
def chat_history(
    limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_db), user: str = Depends(get_current_user)
) -> list[HistoryOut]:
    rows = db.scalars(
        select(models.ChatHistory)
        .where(models.ChatHistory.username == user)
        .order_by(models.ChatHistory.created_at.desc())
        .limit(limit)
    )
    return [HistoryOut.model_validate(r) for r in rows]
