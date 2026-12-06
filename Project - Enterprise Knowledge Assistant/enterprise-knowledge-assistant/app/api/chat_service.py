"""One entrypoint for answering a question, used by the /chat route.

Order matters — cheapest checks first:
  1. validate input (free)            -> 400 on garbage
  2. injection check on the question  -> refuse, no LLM call made
  3. run the chosen pipeline (naive | agent), timing it and counting tokens
"""

import time

from app.agent.graph import run_agent
from app.core.exceptions import InvalidInputError
from app.core.usage import new_usage_handler, summarize_usage
from app.guardrails.injection import find_injection_patterns
from app.guardrails.input_validation import validate_question
from app.naive import pipeline as naive_pipeline
from app.retrieval.hybrid import resolve_mode

PIPELINES = ("agent", "naive")


def answer_question(
    question: str,
    pipeline: str = "agent",
    retrieval_mode: str | None = None,
    history: list[dict] | None = None,
    include_contexts: bool = False,
) -> dict:
    question = validate_question(question)
    mode = resolve_mode(retrieval_mode)
    if pipeline not in PIPELINES:
        raise InvalidInputError(f"Unknown pipeline '{pipeline}'. Expected one of {list(PIPELINES)}.")

    started = time.perf_counter()

    patterns = find_injection_patterns(question)
    if patterns:
        reason = "The question looks like an attempt to override the assistant's instructions."
        return {
            "answer": f"I can't help with that request. {reason}",
            "citations": [],
            "refused": True,
            "refusal_reason": reason,
            "pipeline": pipeline,
            "retrieval_mode": mode,
            "trace": [
                {
                    "node": "guardrail",
                    "summary": f"prompt injection blocked: {', '.join(patterns)}",
                    "data": {},
                }
            ],
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "models": [],
                "unpriced_models": [],
            },
            "attempts": 0,
            "contexts": [] if include_contexts else None,
        }

    usage = new_usage_handler()
    config = {"callbacks": [usage], "tags": [pipeline, mode]}

    if pipeline == "naive":
        result = naive_pipeline.answer(question, retrieval_mode=mode, config=config)
        contexts = result["contexts"]
        attempts = 1
    else:
        state = run_agent(question, history=history, retrieval_mode=mode, config=config)
        result = state
        contexts = state.get("retrieved_docs") or []
        attempts = state.get("attempts", 0)

    return {
        "answer": result.get("answer", ""),
        "citations": result.get("citations") or [],
        "refused": bool(result.get("refused")),
        "refusal_reason": result.get("refusal_reason"),
        "pipeline": pipeline,
        "retrieval_mode": mode,
        "trace": result.get("trace") or [],
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "usage": summarize_usage(usage),
        "attempts": attempts,
        "contexts": [c.page_content for c in contexts] if include_contexts else None,
    }
