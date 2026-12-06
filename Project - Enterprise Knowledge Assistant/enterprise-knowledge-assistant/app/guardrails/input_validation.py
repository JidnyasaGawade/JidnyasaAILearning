"""Input validation: length limits, empty/garbage input, basic sanitisation.

Runs before anything else touches the question — cheap checks first, so a
malformed request never costs an LLM call.
"""

import re

from app.core.config import get_settings
from app.core.exceptions import InvalidInputError

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")
_HAS_WORD = re.compile(r"[A-Za-z0-9]")

MIN_QUESTION_CHARS = 3


def validate_question(question: str | None) -> str:
    """Returns a cleaned question, or raises InvalidInputError (HTTP 400)."""
    if question is None:
        raise InvalidInputError("Question is required.")

    cleaned = _CONTROL_CHARS.sub(" ", question)
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()

    if not cleaned:
        raise InvalidInputError("Question is empty.")
    if len(cleaned) < MIN_QUESTION_CHARS:
        raise InvalidInputError(f"Question is too short (minimum {MIN_QUESTION_CHARS} characters).")

    max_chars = get_settings().max_question_chars
    if len(cleaned) > max_chars:
        raise InvalidInputError(f"Question is too long ({len(cleaned)} characters, maximum {max_chars}).")
    if not _HAS_WORD.search(cleaned):
        raise InvalidInputError("Question contains no letters or digits.")

    return cleaned
