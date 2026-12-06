"""FastAPI entrypoint.

Startup (lifespan):
  1. create Postgres tables if missing
  2. in a background thread: rebuild Chroma from the document registry —
     containers are ephemeral; the registry is the source of truth
  3. in a background thread: load the reranker model, so the first question
     doesn't pay the model-load time
Both run in the background so /health answers immediately; their progress
shows up in the /health payload.
"""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.routes import router as api_router
from app.core.config import configure_tracing, get_settings
from app.core.exceptions import KnowledgeAssistantError
from app.core.logging import configure_logging
from app.db.session import get_engine, get_session_factory, init_db

settings = get_settings()
configure_logging(settings.log_level)
configure_tracing(settings)
logger = logging.getLogger(__name__)


def _rebuild_index() -> None:
    from app.ingestion.indexers import rebuild_index_from_registry

    session = get_session_factory()()
    try:
        rebuild_index_from_registry(session)
    except Exception as exc:  # noqa: BLE001 - surfaced via /health, never crashes startup
        logger.error("startup index rebuild failed: %s", exc)
    finally:
        session.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_db()
        threading.Thread(target=_rebuild_index, name="index-rebuild", daemon=True).start()
    except Exception as exc:  # noqa: BLE001
        logger.error("database init failed (is Postgres up?): %s", exc)

    if settings.reranker_warmup and settings.retrieval_mode == "hybrid+rerank":
        from app.retrieval.reranker import warmup_in_background

        warmup_in_background()
    yield


app = FastAPI(
    title="Enterprise Knowledge Assistant",
    version="1.0.0",
    description="Agentic RAG over company documents — cited answers, honest refusals.",
    lifespan=lifespan,
)
app.include_router(api_router)


@app.exception_handler(KnowledgeAssistantError)
def handle_domain_error(request: Request, exc: KnowledgeAssistantError) -> JSONResponse:
    if exc.status_code >= 500:
        logger.error("%s on %s: %s", type(exc).__name__, request.url.path, exc.message)
    return JSONResponse(
        status_code=exc.status_code, content={"detail": exc.message, "error": type(exc).__name__}
    )


@app.get("/health")
def health() -> dict:
    """Reports service status and dependency connectivity (Postgres, Chroma)."""
    dependencies: dict[str, str] = {}
    index: dict = {}

    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        dependencies["database"] = "ok"
    except Exception as exc:  # noqa: BLE001 - surfaced in the response, not swallowed
        dependencies["database"] = f"error: {exc.__class__.__name__}: {str(exc).splitlines()[0][:200]}"

    try:
        from app.ingestion.indexers import rebuild_status
        from app.retrieval import reranker, vector

        index = {
            "collection": vector.collection_name(),
            "chunks": vector.count_chunks(),
            "rebuild": rebuild_status(),
            "reranker": reranker.status(),
        }
        dependencies["vector_store"] = "ok"
    except Exception as exc:  # noqa: BLE001
        dependencies["vector_store"] = f"error: {exc.__class__.__name__}: {str(exc)[:200]}"

    overall = "ok" if all(v == "ok" for v in dependencies.values()) else "degraded"
    return {
        "status": overall,
        "service": "enterprise-knowledge-assistant-api",
        "version": app.version,
        "dependencies": dependencies,
        "config": {
            "llm_provider": settings.llm_provider,
            "llm_fallback_provider": settings.llm_fallback_provider or None,
            "embedding_provider": settings.embedding_provider,
            "retrieval_mode": settings.retrieval_mode,
        },
        "index": index,
    }
