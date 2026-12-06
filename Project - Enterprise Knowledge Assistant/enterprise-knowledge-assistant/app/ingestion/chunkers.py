"""RecursiveCharacterTextSplitter wrapper with configurable size/overlap.

Chunk size decides accuracy more than model choice does — it is set from
CHUNK_SIZE / CHUNK_OVERLAP so you can run the 300 / 1000 / 3000 experiment
without touching code.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    doc_hash: str = "",
) -> list[Document]:
    """Splits documents into chunks. Source metadata (filename, page) is
    copied onto every chunk by the splitter; we add a stable `chunk_id` so the
    same file always produces the same IDs — re-indexing is an upsert, not a
    duplicate.
    """
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["doc_hash"] = doc_hash
        chunk.metadata["chunk_id"] = f"{doc_hash[:16]}-{index}" if doc_hash else str(index)
    return chunks
