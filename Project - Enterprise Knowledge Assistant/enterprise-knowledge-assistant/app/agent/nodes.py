"""Graph nodes: route, rewrite, retrieve, grade, generate, refuse.

Each node takes the current AgentState and returns a *partial* update. LLM
calls receive the run's `config`, so callbacks (token/cost tracking,
LangSmith tracing) see every call the graph makes.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agent import prompts
from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.providers import get_chat_model, get_structured_model
from app.generation.citations import build_grounded_messages, format_citations
from app.guardrails.grounding import NO_ANSWER_SENTINEL, attempts_exhausted, check_grounding
from app.guardrails.injection import filter_injected_chunks
from app.retrieval.hybrid import hybrid_search


def _step(node: str, summary: str, **data) -> dict:
    return {"trace": [{"node": node, "summary": summary, "data": data}]}


def _history_messages(state: AgentState) -> str:
    history = state.get("history") or []
    if not history:
        return ""
    return "Conversation so far:\n" + "\n".join(f"{t['role']}: {t['content']}" for t in history[-4:]) + "\n\n"


# ------------------------------------------------------------------ route ---
def route(state: AgentState, config: RunnableConfig | None = None) -> AgentState:
    """Does this question need retrieval at all? Skipping it is free accuracy
    and free money — but only for messages that truly need no facts.
    """
    decision = get_structured_model(prompts.RouteDecision).invoke(
        [
            SystemMessage(prompts.ROUTE_SYSTEM),
            HumanMessage(f"{_history_messages(state)}Message: {state['question']}"),
        ],
        config=config,
    )
    path = "retrieve" if decision.needs_retrieval else "answer directly"
    return {
        "needs_retrieval": decision.needs_retrieval,
        "route_reason": decision.reason,
        **_step("route", f"{path} — {decision.reason}", needs_retrieval=decision.needs_retrieval),
    }


# ---------------------------------------------------------------- rewrite ---
def rewrite(state: AgentState, config: RunnableConfig | None = None) -> AgentState:
    """Question -> 1-3 retrieval queries. On a retry, it sees the queries that
    already failed and the grader's reason, and must try a different angle.
    """
    previous = state.get("rewrites") or []
    result = get_structured_model(prompts.RewriteResult).invoke(
        [
            SystemMessage(prompts.REWRITE_SYSTEM),
            HumanMessage(
                prompts.rewrite_user_prompt(
                    state["question"], state.get("history") or [], previous, state.get("grade_reason", "")
                )
            ),
        ],
        config=config,
    )
    queries = [q.strip() for q in result.queries if q.strip()][:3] or [state["question"]]
    # Re-running a query that already failed wastes an attempt. Keep only new
    # ones (unless the model produced nothing new at all).
    tried = {q.lower() for q in previous}
    queries = [q for q in queries if q.lower() not in tried] or queries
    attempt = state.get("attempts", 0) + 1
    return {
        "queries": queries,
        "rewrites": previous + queries,
        **_step("rewrite", f"attempt {attempt}: " + " | ".join(queries), queries=queries),
    }


# --------------------------------------------------------------- retrieve ---
def retrieve(state: AgentState, config: RunnableConfig | None = None) -> AgentState:
    """Hybrid BM25 + vector, reranked (per RETRIEVAL_MODE), for each query.
    A retry builds on the best context found so far (not on the last, possibly
    noisier attempt) — that is what lets a two-document question collect both
    halves without drowning them in noise.
    """
    settings = get_settings()
    mode = state.get("retrieval_mode") or settings.retrieval_mode

    found = []
    for query in state.get("queries") or [state["question"]]:
        found.extend(hybrid_search(query, mode=mode))

    merged, seen = [], set()
    for doc in found + (state.get("best_docs") or []):
        key = doc.metadata.get("chunk_id") or doc.page_content[:200]
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    clean, quarantined = filter_injected_chunks(merged)
    clean = clean[: settings.agent_max_context_chunks]
    attempts = state.get("attempts", 0) + 1

    summary = f"attempt {attempts}: {len(clean)} chunks ({mode})"
    if quarantined:
        summary += f", {len(quarantined)} quarantined (prompt injection)"
    return {
        "retrieved_docs": clean,
        "attempts": attempts,
        "quarantined": state.get("quarantined", 0) + len(quarantined),
        **_step(
            "retrieve",
            summary,
            chunks=[
                {
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page"),
                    "score": d.metadata.get("score"),
                }
                for d in clean
            ],
            quarantined=[d.metadata.get("source") for d in quarantined],
        ),
    }


# ------------------------------------------------------------------ grade ---
def grade(state: AgentState, config: RunnableConfig | None = None) -> AgentState:
    """The critical node: it decides whether the loop continues. Uses the
    cheap grader model and a three-value schema — nothing to parse, nothing
    to misread.
    """
    docs = state.get("retrieved_docs") or []
    if not docs:
        return {
            "grade": "irrelevant",
            "grade_reason": "No chunks were retrieved.",
            **_step("grade", "irrelevant — nothing retrieved"),
        }
    result = get_structured_model(prompts.GradeResult, purpose="grader").invoke(
        [
            SystemMessage(prompts.GRADE_SYSTEM),
            HumanMessage(prompts.grade_user_prompt(state["question"], docs)),
        ],
        config=config,
    )
    update: AgentState = {
        "grade": result.grade,
        "grade_reason": result.reason,
        **_step("grade", f"{result.grade} — {result.reason}", grade=result.grade),
    }
    best = state.get("best_grade")
    if best is None or prompts.GRADE_RANK[result.grade] >= prompts.GRADE_RANK[best]:
        update["best_grade"] = result.grade
        update["best_docs"] = docs
    return update


# --------------------------------------------------------------- generate ---
def generate(state: AgentState, config: RunnableConfig | None = None) -> AgentState:
    """Answers strictly from retrieved context, with citations — then checks
    the answer is actually grounded before letting it out.
    """
    llm = get_chat_model()

    if not state.get("needs_retrieval", True):
        reply = llm.invoke(
            [SystemMessage(prompts.DIRECT_SYSTEM), HumanMessage(state["question"])], config=config
        )
        return {
            "answer": str(reply.content).strip(),
            "citations": [],
            "refused": False,
            "grounded": True,
            **_step("generate", "direct answer (no retrieval needed)"),
        }

    docs = state.get("best_docs") or state.get("retrieved_docs") or []
    reply = llm.invoke(build_grounded_messages(state["question"], docs), config=config)
    text = str(reply.content).strip()

    if NO_ANSWER_SENTINEL.lower() in text.lower():
        return {
            "answer": text,
            "refusal_reason": "The model found no answer in the retrieved context.",
            **_step("generate", "model declined: answer not in context"),
        }

    grounding = check_grounding(text, docs)
    if not grounding.grounded:
        return {
            "answer": text,
            "grounded": False,
            "refusal_reason": "The drafted answer made claims the retrieved documents do not support.",
            **_step(
                "generate",
                f"grounding check FAILED (support {grounding.support:.0%}) — answer withheld",
                unsupported=grounding.unsupported_sentences,
            ),
        }

    citations = format_citations(docs, text)
    return {
        "answer": text,
        "citations": citations,
        "refused": False,
        "grounded": True,
        **_step(
            "generate",
            f"answered with {len(citations)} citation(s), grounding support {grounding.support:.0%}",
        ),
    }


# ----------------------------------------------------------------- refuse ---
def refuse(state: AgentState, config: RunnableConfig | None = None) -> AgentState:
    """Attempts exhausted (or the answer failed grounding): say so, and why.
    The wrong answer to "I couldn't find this" is a plausible guess.
    """
    reason = state.get("refusal_reason")
    if not reason:
        queries = list(dict.fromkeys(state.get("rewrites") or []))  # unique, in order
        reason = (
            f"I searched {state.get('attempts', 0)} time(s) with {len(queries)} different queries, and "
            f"none of the documents I found answer it. Last check: {state.get('grade_reason', '')}"
        )
    return {
        "answer": f"{prompts.REFUSAL_PREFIX} {reason}",
        "citations": [],
        "refused": True,
        "refusal_reason": reason,
        **_step("refuse", reason),
    }


# ------------------------------------------------------ conditional edges ---
def after_route(state: AgentState) -> str:
    return "rewrite" if state.get("needs_retrieval", True) else "generate"


def after_grade(state: AgentState) -> str:
    """sufficient                -> generate
    not sufficient, attempts left -> rewrite and try again
    cap reached                 -> generate from the best context if any attempt was at
                                   least 'partial' (answer the part we have), else refuse
    """
    if state.get("grade") == "sufficient":
        return "generate"
    if not attempts_exhausted(state.get("attempts", 0)):
        return "rewrite"
    return "generate" if state.get("best_grade") in ("partial", "sufficient") else "refuse"


def after_generate(state: AgentState) -> str:
    return "refuse" if state.get("refusal_reason") else "end"
