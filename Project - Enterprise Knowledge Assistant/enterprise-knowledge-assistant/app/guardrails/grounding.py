"""Grounding enforcement and loop caps.

`check_grounding` is a deliberately simple, deterministic check: every
sentence of the answer must be mostly made of words that appear in the
retrieved context, and every number in it must appear in the context. It
costs nothing, never hallucinates itself, and catches the dangerous failure —
a confident answer with a number the documents never said.

It is a guardrail, not a judge: it can be fooled by an answer that reuses
context words in a wrong order. Ragas faithfulness (eval/) is the slower,
LLM-judged measurement of the same property.
"""

import re
from dataclasses import dataclass, field

from app.core.config import get_settings

NO_ANSWER_SENTINEL = "I don't know based on the available documents."

_STOPWORDS = set(
    """a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had has
    have having he her here hers him his how i if in into is it its itself just me more most my no nor not
    now of off on once only or other our ours out over own same she should so some such than that the their
    them then there these they this those through to too under until up very was we were what when where
    which while who whom why will with would you your yours per may must within also based according
    document documents policy acme""".split()
)
_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+")
_CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

SENTENCE_SUPPORT_THRESHOLD = 0.5


def _normalise(token: str) -> str:
    if token[0].isdigit():
        return token.replace(",", "").rstrip(".")
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]  # days -> day, receipts -> receipt
    return token


def content_tokens(text: str) -> list[str]:
    """Lower-cased, lightly normalised words and numbers, minus stopwords."""
    tokens = (_normalise(t) for t in _TOKEN.findall(_CITATION.sub(" ", text).lower()))
    return [t for t in tokens if t and t not in _STOPWORDS]


@dataclass
class GroundingResult:
    grounded: bool
    support: float  # share of checked sentences that are supported
    unsupported_sentences: list[str] = field(default_factory=list)


def check_grounding(answer: str, context_chunks: list) -> GroundingResult:
    if not answer.strip() or NO_ANSWER_SENTINEL.lower() in answer.lower():
        return GroundingResult(grounded=True, support=1.0)

    context_text = " ".join(getattr(c, "page_content", str(c)) for c in context_chunks)
    context_tokens = set(content_tokens(context_text))

    checked, unsupported = 0, []
    for raw in _SENTENCE_SPLIT.split(_CITATION.sub(" ", answer)):
        sentence = _LIST_MARKER.sub("", raw).strip()
        tokens = content_tokens(sentence)
        if len(tokens) < 3:
            continue  # too short to judge ("Yes.", "In short:")
        checked += 1
        overlap = sum(1 for t in tokens if t in context_tokens) / len(tokens)
        invented_number = any(t[0].isdigit() and t not in context_tokens for t in tokens)
        if overlap < SENTENCE_SUPPORT_THRESHOLD or invented_number:
            unsupported.append(sentence)

    if checked == 0:
        return GroundingResult(grounded=True, support=1.0)
    support = (checked - len(unsupported)) / checked
    return GroundingResult(
        grounded=support >= get_settings().grounding_min_support,
        support=round(support, 3),
        unsupported_sentences=unsupported,
    )


def is_grounded(answer: str, context_chunks: list) -> bool:
    return check_grounding(answer, context_chunks).grounded


def attempts_exhausted(attempts: int) -> bool:
    """The hard stop on the agent's retry loop. An uncapped loop is a budget
    incident, not a feature.
    """
    return attempts >= get_settings().max_retrieval_attempts
