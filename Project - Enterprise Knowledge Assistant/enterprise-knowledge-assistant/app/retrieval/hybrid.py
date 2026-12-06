"""Fuses BM25 + vector results. Selectable at runtime via RETRIEVAL_MODE (or a
per-request override) so the before/after improvement is demonstrable live:

    vector         — embeddings only (the week 1 baseline)
    hybrid         — vector + BM25, fused with reciprocal rank fusion
    hybrid+rerank  — hybrid, then a local cross-encoder re-orders the fused list
"""

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.exceptions import InvalidInputError
from app.retrieval.bm25 import bm25_search
from app.retrieval.reranker import rerank
from app.retrieval.vector import vector_search

RETRIEVAL_MODES = ("vector", "hybrid", "hybrid+rerank")
RRF_K = 60  # the constant from the original RRF paper; dampens the top ranks


def _key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.page_content[:200]


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = RRF_K) -> list[Document]:
    """score(chunk) = sum over lists of 1 / (k + rank).

    Uses ranks, not raw scores — BM25 scores and cosine similarities are on
    different scales and can't be added directly. A chunk ranked well by both
    retrievers beats one ranked first by only one of them.
    """
    fused: dict[str, float] = {}
    docs: dict[str, Document] = {}
    found_by: dict[str, list[str]] = {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = _key(doc)
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
            found_by.setdefault(key, []).append(doc.metadata.get("retriever", "?"))
            if key not in docs:
                docs[key] = doc
            else:  # keep both retrievers' scores on the surviving copy
                for name in ("vector_score", "bm25_score"):
                    if name in doc.metadata:
                        docs[key].metadata[name] = doc.metadata[name]

    ranked = sorted(fused, key=fused.get, reverse=True)
    out = []
    for key in ranked:
        doc = docs[key]
        doc.metadata["rrf_score"] = round(fused[key], 5)
        doc.metadata["score"] = doc.metadata["rrf_score"]
        doc.metadata["retriever"] = "+".join(sorted(set(found_by[key])))
        out.append(doc)
    return out


def resolve_mode(mode: str | None) -> str:
    mode = mode or get_settings().retrieval_mode
    if mode not in RETRIEVAL_MODES:
        raise InvalidInputError(f"Unknown retrieval mode '{mode}'. Expected one of {list(RETRIEVAL_MODES)}.")
    return mode


def hybrid_search(query: str, k: int | None = None, mode: str | None = None) -> list[Document]:
    settings = get_settings()
    k = k or settings.retrieval_top_k
    mode = resolve_mode(mode)

    if mode == "vector":
        return vector_search(query, k=k)

    fetch_k = max(settings.retrieval_fetch_k, k)
    fused = reciprocal_rank_fusion([vector_search(query, k=fetch_k), bm25_search(query, k=fetch_k)])
    if mode == "hybrid":
        return fused[:k]
    return rerank(query, fused[:fetch_k], top_n=k)
