"""Week 1 baseline: retrieve once, answer. Kept in the repo, not replaced
by the agentic graph in app/agent — it is the measured comparison point for
eval/run_comparison.py.

No routing, no rewriting, no grading, no retries: the question goes straight
to the retriever and the model answers from whatever comes back. That is
exactly its weakness — and on easy questions, exactly its strength (one LLM
call, low latency, low cost).
"""

from langchain_core.runnables import RunnableConfig

from app.core.providers import get_chat_model
from app.generation.citations import build_grounded_messages, format_citations
from app.guardrails.grounding import NO_ANSWER_SENTINEL, check_grounding
from app.retrieval.hybrid import hybrid_search, resolve_mode


def answer(question: str, retrieval_mode: str | None = None, config: RunnableConfig | None = None) -> dict:
    mode = resolve_mode(retrieval_mode)
    chunks = hybrid_search(question, mode=mode)

    response = get_chat_model().invoke(build_grounded_messages(question, chunks), config=config)
    text = str(response.content).strip()
    refused = NO_ANSWER_SENTINEL.lower() in text.lower()
    grounding = check_grounding(text, chunks)

    return {
        "answer": text,
        "citations": [] if refused else format_citations(chunks, text),
        "refused": refused,
        "refusal_reason": "The retrieved context did not contain the answer." if refused else None,
        "contexts": chunks,
        # Reported, not enforced — the baseline has no guardrail loop. The
        # agent acts on this signal; the comparison shows what that buys.
        "grounded": grounding.grounded,
        "trace": [
            {"node": "retrieve", "summary": f"{len(chunks)} chunks ({mode})", "data": _chunk_brief(chunks)},
            {"node": "generate", "summary": "refused" if refused else "answered", "data": {}},
        ],
    }


def _chunk_brief(chunks: list) -> dict:
    return {
        "chunks": [
            {
                "source": c.metadata.get("source"),
                "page": c.metadata.get("page"),
                "score": c.metadata.get("score"),
            }
            for c in chunks
        ]
    }
