"""Typed state for the agentic graph.

State is the thing that flows: every node reads it and returns a partial
update. `trace` uses a reducer (operator.add), so each node *appends* its
step instead of overwriting the list — that is what the UI's retrieval-path
view renders.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict, total=False):
    # input
    question: str
    history: list[dict]  # recent turns [{"role": "user"|"assistant", "content": str}]
    retrieval_mode: str

    # route
    needs_retrieval: bool
    route_reason: str

    # rewrite / retrieve loop
    queries: list[str]  # queries for the current attempt
    rewrites: list[str]  # every query tried so far, across attempts
    retrieved_docs: list[Document]
    quarantined: int  # chunks dropped by the injection filter
    attempts: int  # enforced against settings.max_retrieval_attempts

    # grade
    grade: str  # this attempt's grade: sufficient | partial | irrelevant
    grade_reason: str
    # Best context seen across attempts. A later, noisier retrieval must not
    # throw away an earlier good one: retries build on it, generate answers
    # from it, and the agent only refuses if no attempt was ever useful.
    best_grade: str
    best_docs: list[Document]

    # output
    answer: str
    citations: list[dict]
    refused: bool
    refusal_reason: str
    grounded: bool

    trace: Annotated[list[dict], operator.add]
