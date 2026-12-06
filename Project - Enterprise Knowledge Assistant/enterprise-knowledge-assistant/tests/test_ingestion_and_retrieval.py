import io

import pymupdf
import pytest
from docx import Document as DocxDocument
from langchain_core.documents import Document

from app.core.exceptions import UnsupportedDocumentError
from app.generation.citations import cited_source_numbers, format_citations
from app.ingestion.chunkers import chunk_documents
from app.ingestion.loaders import load_bytes
from app.retrieval.hybrid import reciprocal_rank_fusion


def _pdf_bytes(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        pdf.new_page().insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def _docx_bytes(paragraphs: list[str]) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestLoaders:
    def test_pdf_keeps_page_numbers(self):
        docs = load_bytes("policy.pdf", _pdf_bytes(["first page text", "second page text"]))
        assert [d.metadata["page"] for d in docs] == [1, 2]
        assert all(d.metadata["source"] == "policy.pdf" for d in docs)

    def test_docx(self):
        docs = load_bytes("sop.docx", _docx_bytes(["Step one.", "Step two."]))
        assert "Step two." in docs[0].page_content
        assert docs[0].metadata["source"] == "sop.docx"

    def test_txt(self):
        docs = load_bytes("notes.txt", "hello world".encode())
        assert docs[0].page_content == "hello world"

    def test_rejects_unknown_type(self):
        with pytest.raises(UnsupportedDocumentError):
            load_bytes("image.png", b"\x89PNG")

    def test_rejects_empty_document(self):
        with pytest.raises(UnsupportedDocumentError):
            load_bytes("empty.txt", b"   \n  ")


class TestChunker:
    def test_metadata_survives_chunking_and_ids_are_stable(self):
        docs = [Document(page_content="word " * 1000, metadata={"source": "a.pdf", "page": 3})]
        first = chunk_documents(docs, chunk_size=300, chunk_overlap=50, doc_hash="abc123")
        second = chunk_documents(docs, chunk_size=300, chunk_overlap=50, doc_hash="abc123")
        assert len(first) > 1
        assert all(c.metadata["source"] == "a.pdf" and c.metadata["page"] == 3 for c in first)
        assert [c.metadata["chunk_id"] for c in first] == [c.metadata["chunk_id"] for c in second]


class TestFusionAndCitations:
    @staticmethod
    def _doc(chunk_id: str, retriever: str) -> Document:
        return Document(page_content=chunk_id, metadata={"chunk_id": chunk_id, "retriever": retriever})

    def test_rrf_rewards_agreement(self):
        vector = [self._doc("a", "vector"), self._doc("b", "vector"), self._doc("c", "vector")]
        bm25 = [self._doc("c", "bm25"), self._doc("b", "bm25"), self._doc("d", "bm25")]
        fused = [d.metadata["chunk_id"] for d in reciprocal_rank_fusion([vector, bm25])]
        # b and c are found by both retrievers, so they outrank a and d.
        assert set(fused[:2]) == {"b", "c"}
        assert len(fused) == 4

    def test_citations_follow_what_the_answer_cites(self):
        chunks = [
            Document(page_content="alpha", metadata={"source": "a.pdf", "page": 1, "chunk_id": "x-0"}),
            Document(page_content="beta", metadata={"source": "b.txt", "chunk_id": "y-0"}),
        ]
        assert cited_source_numbers("Yes [2]. Also [1, 2].") == [2, 1]
        cites = format_citations(chunks, "Only beta matters [2].")
        assert [c["source"] for c in cites] == ["b.txt"]
        assert cites[0]["page"] is None
        # Nothing usable cited -> fall back to every source given if no overlap at all...
        assert len(format_citations(chunks, "No markers here.")) == 2

    def test_bad_citation_markers_fall_back_to_supporting_sources(self):
        chunks = [
            Document(page_content="Hotels are capped at $250 per night.", metadata={"source": "travel.pdf"}),
            Document(
                page_content="Reports up to $2,000 are approved by your manager.",
                metadata={"source": "exp.pdf"},
            ),
            Document(page_content="Screens lock after 5 minutes.", metadata={"source": "it.txt"}),
        ]
        # "[9.1]" is a section number from inside the document, not a source id.
        cites = format_citations(chunks, "Reports up to $2,000 are approved by your manager [9.1].")
        assert [c["source"] for c in cites] == ["exp.pdf"]
