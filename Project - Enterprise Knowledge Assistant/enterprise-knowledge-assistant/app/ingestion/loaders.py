"""PDF, DOCX and plain-text loaders that extract content plus metadata.

Every loader returns LangChain `Document`s carrying at least `source`
(filename) and, for PDFs, `page` (1-based) — the metadata citations are built
from. It has to survive chunking, so it is attached here, at the very start.
"""

import io
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from langchain_core.documents import Document

from app.core.exceptions import UnsupportedDocumentError

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_document(path: Path) -> list[Document]:
    """Loads a file from disk. Thin wrapper over `load_bytes`."""
    return load_bytes(path.name, path.read_bytes())


def load_bytes(filename: str, data: bytes) -> list[Document]:
    """Dispatches to a PDF / DOCX / TXT loader by file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"'{filename}': unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    try:
        if ext == ".pdf":
            docs = _load_pdf(filename, data)
        elif ext == ".docx":
            docs = _load_docx(filename, data)
        else:
            docs = _load_text(filename, data)
    except UnsupportedDocumentError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser errors become a clean 415
        raise UnsupportedDocumentError(f"'{filename}': could not be parsed ({exc})") from exc

    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise UnsupportedDocumentError(
            f"'{filename}': no extractable text (a scanned PDF needs OCR, which this project skips)"
        )
    return docs


def _load_pdf(filename: str, data: bytes) -> list[Document]:
    docs = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for index, page in enumerate(pdf):
            docs.append(
                Document(
                    page_content=page.get_text("text"),
                    metadata={"source": filename, "page": index + 1, "file_type": "pdf"},
                )
            )
    return docs


def _load_docx(filename: str, data: bytes) -> list[Document]:
    docx = DocxDocument(io.BytesIO(data))
    parts = [p.text for p in docx.paragraphs if p.text.strip()]
    # Tables are common in policy documents and are not in .paragraphs.
    for table in docx.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    # DOCX has no fixed pages — page numbers depend on the renderer — so
    # citations for DOCX/TXT carry the filename and the chunk text only.
    return [Document(page_content="\n".join(parts), metadata={"source": filename, "file_type": "docx"})]


def _load_text(filename: str, data: bytes) -> list[Document]:
    text = data.decode("utf-8", errors="replace")
    return [Document(page_content=text, metadata={"source": filename, "file_type": "txt"})]
