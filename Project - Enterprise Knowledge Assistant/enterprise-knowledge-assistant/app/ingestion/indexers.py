"""Embeds chunks into Chroma and writes the document registry row to
Postgres so the index can be rebuilt after a container restart.

Flow for one upload:
    bytes -> sha256 -> already registered? return it (idempotent)
          -> load (loaders.py) -> chunk (chunkers.py)
          -> embed + upsert into Chroma -> registry row in Postgres (with bytes)
"""

import hashlib
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import DocumentNotFoundError, DocumentTooLargeError
from app.db import models
from app.ingestion.chunkers import chunk_documents
from app.ingestion.loaders import load_bytes
from app.retrieval import bm25, vector

logger = logging.getLogger(__name__)

_rebuild_status = {"state": "idle", "detail": ""}  # idle | running | done | error
_rebuild_lock = threading.Lock()


@dataclass
class IngestResult:
    document: models.Document
    duplicate: bool


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_document(chunks: list[Document]) -> None:
    """Embeds and upserts chunks into Chroma. Chunk IDs are stable, so
    re-indexing the same document replaces its chunks rather than duplicating.
    """
    if chunks:
        vector.add_chunks(chunks)
        bm25.invalidate()


def _chunks_for(filename: str, data: bytes, doc_hash: str) -> tuple[list[Document], int | None]:
    pages = load_bytes(filename, data)
    page_count = len(pages) if Path(filename).suffix.lower() == ".pdf" else None
    return chunk_documents(pages, doc_hash=doc_hash), page_count


def ingest_bytes(db: Session, filename: str, data: bytes) -> IngestResult:
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise DocumentTooLargeError(
            f"'{filename}' is {len(data) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB."
        )

    doc_hash = content_hash(data)
    existing = db.scalar(select(models.Document).where(models.Document.content_hash == doc_hash))
    if existing is not None:
        logger.info("skip %s: identical content already ingested as id=%s", filename, existing.id)
        return IngestResult(document=existing, duplicate=True)

    chunks, page_count = _chunks_for(filename, data, doc_hash)
    index_document(chunks)  # embed first: if the provider fails, nothing is registered

    row = models.Document(
        filename=filename,
        content_hash=doc_hash,
        file_type=Path(filename).suffix.lower().lstrip("."),
        size_bytes=len(data),
        page_count=page_count,
        chunk_count=len(chunks),
        raw_bytes=data,
    )
    db.add(row)
    try:
        db.commit()
    except Exception:
        db.rollback()
        vector.delete_by_doc_hash(doc_hash)  # don't leave orphan chunks behind
        bm25.invalidate()
        raise
    logger.info("ingested %s: %d chunks", filename, len(chunks))
    return IngestResult(document=row, duplicate=False)


def delete_document(db: Session, document_id: int) -> models.Document:
    row = db.get(models.Document, document_id)
    if row is None:
        raise DocumentNotFoundError(f"Document {document_id} not found.")
    vector.delete_by_doc_hash(row.content_hash)
    bm25.invalidate()
    db.delete(row)
    db.commit()
    return row


def rebuild_status() -> dict:
    return dict(_rebuild_status)


def rebuild_index_from_registry(db: Session) -> dict:
    """Makes Chroma match the Postgres registry. Runs on API startup.

    - Registered documents missing from Chroma (fresh volume, lost volume, or a
      new embedding model => new collection) are re-chunked and re-embedded
      from the bytes stored in the registry.
    - Chunks in Chroma whose document is no longer registered are deleted.
    """
    if not _rebuild_lock.acquire(blocking=False):
        return {"state": "running"}
    try:
        _rebuild_status.update(state="running", detail="")
        registered = {row.content_hash: row for row in db.scalars(select(models.Document))}
        indexed = vector.indexed_doc_hashes()

        missing = [h for h in registered if h not in indexed]
        orphaned = [h for h in indexed if h not in registered]

        for doc_hash in orphaned:
            vector.delete_by_doc_hash(doc_hash)

        for i, doc_hash in enumerate(missing, start=1):
            row = registered[doc_hash]
            _rebuild_status["detail"] = f"re-embedding {i}/{len(missing)}: {row.filename}"
            chunks, _ = _chunks_for(row.filename, row.raw_bytes, doc_hash)
            index_document(chunks)
            if row.chunk_count != len(chunks):  # chunk settings changed since ingestion
                row.chunk_count = len(chunks)
        db.commit()
        bm25.invalidate()

        summary = {"registered": len(registered), "reindexed": len(missing), "orphans_removed": len(orphaned)}
        _rebuild_status.update(state="done", detail=str(summary))
        logger.info("index rebuild from registry: %s", summary)
        return summary
    except Exception as exc:
        _rebuild_status.update(state="error", detail=str(exc))
        logger.exception("index rebuild from registry failed")
        raise
    finally:
        _rebuild_lock.release()
