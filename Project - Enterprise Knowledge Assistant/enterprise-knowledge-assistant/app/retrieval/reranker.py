"""Local cross-encoder reranking (bge-reranker-base).

Bi-encoder (embeddings): query and chunk are embedded separately — fast,
works over millions of chunks, but coarse. Cross-encoder: reads query and
chunk *together* — much better at relevance, far too slow to run over the
whole corpus. So: retrieve wide (fetch_k candidates), rerank narrow (top_k).

The model (~1.1 GB) is loaded once per process and reused — never per
request. The API warms it up in a background thread on startup.
"""

import logging
import threading
import time

from langchain_core.documents import Document

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_model = None
_status = "not_loaded"  # not_loaded | loading | ready | error


def status() -> str:
    return _status


def get_reranker():
    global _model, _status
    with _lock:
        if _model is None:
            from sentence_transformers import CrossEncoder

            _status = "loading"
            started = time.perf_counter()
            try:
                _model = CrossEncoder(get_settings().reranker_model, max_length=512)
            except Exception:
                _status = "error"
                raise
            _status = "ready"
            logger.info(
                "reranker %s loaded in %.1fs", get_settings().reranker_model, time.perf_counter() - started
            )
        return _model


def warmup_in_background() -> None:
    def _load() -> None:
        try:
            get_reranker()
        except Exception as exc:  # noqa: BLE001 - logged; rerank() degrades without it
            logger.warning("reranker warm-up failed: %s", exc)

    threading.Thread(target=_load, name="reranker-warmup", daemon=True).start()


def rerank(query: str, candidates: list[Document], top_n: int = 5) -> list[Document]:
    """Re-scores candidates with the cross-encoder and returns the top_n.

    If the model can't be loaded (e.g. no internet on first start), degrade
    honestly: keep the fused order and mark the chunks `reranked=False`.
    """
    if not candidates:
        return []
    try:
        model = get_reranker()
    except Exception as exc:  # noqa: BLE001
        logger.warning("rerank skipped, model unavailable: %s", exc)
        for doc in candidates:
            doc.metadata["reranked"] = False
        return candidates[:top_n]

    scores = model.predict([(query, doc.page_content) for doc in candidates])
    for doc, score in zip(candidates, scores):
        doc.metadata["rerank_score"] = round(float(score), 4)
        doc.metadata["score"] = doc.metadata["rerank_score"]
        doc.metadata["reranked"] = True
    return sorted(candidates, key=lambda d: d.metadata["rerank_score"], reverse=True)[:top_n]
