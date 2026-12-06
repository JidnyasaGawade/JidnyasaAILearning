"""BM25 keyword retrieval over the same corpus as the vector index.

Embeddings are weak on exact tokens — internal acronyms ("WFA", "VSR"),
product codes ("SH-X2"), policy IDs ("FIN-POL-012"). BM25 is strong on
exactly those. That is the whole case for hybrid retrieval.

The index is built in memory from the chunks stored in Chroma, so there is
one source of chunks and no second store to keep in sync. It is rebuilt
lazily after any ingest/delete (see `invalidate`).
"""

import re
import threading

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.retrieval import vector

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it my of on or the to what when where "
    "which who why will with you your".split()
)

_lock = threading.Lock()
_index: BM25Okapi | None = None
_corpus: list[Document] = []
_stale = True


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def invalidate() -> None:
    """Call after the corpus changes; the next search rebuilds the index."""
    global _stale
    with _lock:
        _stale = True


def _ensure_index() -> None:
    global _index, _corpus, _stale
    with _lock:
        if not _stale:
            return
        _corpus = vector.all_chunks()
        _index = BM25Okapi([tokenize(d.page_content) for d in _corpus]) if _corpus else None
        _stale = False


def bm25_search(query: str, k: int = 5) -> list[Document]:
    _ensure_index()
    if _index is None:
        return []
    scores = _index.get_scores(tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    results = []
    for i in ranked:
        if scores[i] <= 0:
            break  # no query term appears in this chunk — not a match
        src = _corpus[i]
        # Copy: the corpus is shared and cached, never mutate it.
        meta = {**src.metadata, "bm25_score": round(float(scores[i]), 4), "retriever": "bm25"}
        meta["score"] = meta["bm25_score"]
        results.append(Document(page_content=src.page_content, metadata=meta))
    return results
