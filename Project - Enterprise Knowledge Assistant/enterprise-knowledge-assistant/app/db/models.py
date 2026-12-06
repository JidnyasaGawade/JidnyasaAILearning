"""Postgres registry: ingested documents, chat history, eval runs.

The document registry is the source of truth. It stores the original file
bytes, so the Chroma index can always be rebuilt from it on container start
— containers are ephemeral, Chroma's volume can be lost, and re-embedding
after an embedding-model change is not optional (see
app/ingestion/indexers.rebuild_index_from_registry).
"""

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, LargeBinary, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, deferred, mapped_column


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    # SHA-256 of the file bytes. Unique: uploading the same file twice is a
    # no-op, which makes ingestion safe to retry (an idempotency key that
    # comes for free from the content itself).
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    file_type: Mapped[str] = mapped_column(String(10))
    size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    # deferred: listing documents must not drag every file's bytes over the wire.
    raw_bytes: Mapped[bytes] = deferred(mapped_column(LargeBinary))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(100))
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    pipeline: Mapped[str] = mapped_column(String(20))
    retrieval_mode: Mapped[str] = mapped_column(String(20))
    refused: Mapped[bool] = mapped_column(Boolean, default=False)
    citations: Mapped[list] = mapped_column(JSON, default=list)
    latency_ms: Mapped[int] = mapped_column(Integer)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(20))  # ragas | comparison
    pipeline: Mapped[str] = mapped_column(String(20))  # naive | agent | both
    retrieval_mode: Mapped[str] = mapped_column(String(20))
    num_questions: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
