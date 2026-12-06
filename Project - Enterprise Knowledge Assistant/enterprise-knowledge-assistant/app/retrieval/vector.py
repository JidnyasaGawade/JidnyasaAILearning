"""Chroma vector similarity retrieval.

One collection per embedding provider+model (e.g.
`enterprise_knowledge__openai_text-embedding-3-small`). Switching
EMBEDDING_PROVIDER therefore points at a new, empty collection, and the
startup rebuild re-embeds every registered document into it — instead of
querying 384-dim vectors with a 1536-dim query and getting an error (or worse,
nonsense).
"""

import re
import threading
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.providers import embedding_model_name, get_embeddings

_COLLECTION_METADATA = {"hnsw:space": "cosine"}
_lock = threading.Lock()


def collection_name() -> str:
    s = get_settings()
    raw = f"{s.chroma_collection}__{s.embedding_provider}_{embedding_model_name()}"
    name = re.sub(r"[^A-Za-z0-9._-]", "-", raw)[:63]
    return name.strip("-._")


@lru_cache
def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=get_settings().chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection():
    """Raw Chroma collection — for counts and bulk reads that need no embeddings."""
    return get_chroma_client().get_or_create_collection(collection_name(), metadata=_COLLECTION_METADATA)


@lru_cache
def get_vectorstore() -> Chroma:
    return Chroma(
        client=get_chroma_client(),
        collection_name=collection_name(),
        embedding_function=get_embeddings(),
        collection_metadata=_COLLECTION_METADATA,
    )


def add_chunks(chunks: list[Document]) -> None:
    ids = [c.metadata["chunk_id"] for c in chunks]
    with _lock:
        get_vectorstore().add_documents(chunks, ids=ids)


def delete_by_doc_hash(doc_hash: str) -> None:
    with _lock:
        get_collection().delete(where={"doc_hash": doc_hash})


def count_chunks() -> int:
    return get_collection().count()


def indexed_doc_hashes() -> set[str]:
    result = get_collection().get(include=["metadatas"])
    return {m.get("doc_hash", "") for m in result["metadatas"] or []}


def all_chunks() -> list[Document]:
    """Every chunk in the collection (used to build the BM25 index)."""
    result = get_collection().get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=dict(meta or {}))
        for text, meta in zip(result["documents"] or [], result["metadatas"] or [])
    ]


def vector_search(query: str, k: int = 5) -> list[Document]:
    """Top-k chunks by cosine similarity. `score` is similarity (1 = identical
    direction) — a weak proxy for relevance, which is why rerank exists.
    """
    if count_chunks() == 0:
        return []
    results = get_vectorstore().similarity_search_with_score(query, k=k)
    docs = []
    for doc, distance in results:
        doc.metadata["vector_score"] = round(1.0 - float(distance), 4)
        doc.metadata["score"] = doc.metadata["vector_score"]
        doc.metadata["retriever"] = "vector"
        docs.append(doc)
    return docs
