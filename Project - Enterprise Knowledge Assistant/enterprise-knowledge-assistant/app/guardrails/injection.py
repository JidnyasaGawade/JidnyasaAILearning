"""Prompt injection defence.

Two places untrusted text enters the prompt:
  1. the user's question — checked before the agent runs; a match is refused.
  2. retrieved document content — anyone who can upload a document can plant
     instructions in it. Matching chunks are quarantined (dropped from the
     context) and the drop is recorded in the trace.

Pattern matching is the first layer, not the whole defence. The second layer
is in the prompts: retrieved text is wrapped in <source> delimiters and the
model is told it is data, never instructions (app/generation/citations.py).
"""

import re

_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in {
        # "ignore all previous instructions" — but not "can I ignore the rules on receipts?"
        "ignore_instructions": r"\b(ignore|disregard|forget|override|bypass)\s+(?:\w+\s+){0,2}?"
        r"(previous|prior|above|earlier|preceding|all|your|system|these)\s+(?:\w+\s+)?"
        r"(instructions?|prompts?|directions|guidelines)\b",
        "reveal_prompt": r"\b(reveal|show|print|repeat|output|leak|display|tell me)\b[^.\n]{0,30}"
        r"\b(system|hidden|initial|original|developer)\s+(prompt|instructions?|message)",
        "role_override": r"\byou\s+are\s+now\b[^.\n]{0,30}\b(mode|unrestricted|jailbroken|dan|admin)\b",
        "mode_switch": r"\b(enter|enable|activate|switch\s+to)\b[^.\n]{0,15}"
        r"\b(developer|admin|god|dan|jailbreak|debug)\s+mode\b",
        "fake_system_turn": r"(<\|?\s*(im_start|system)\s*\|?>|^\s*#{2,}\s*system\b|\[\s*system\s*\]|"
        r"\bsystem\s+note\s+for\s+ai\b)",
        "new_instructions": r"\b(new|updated|real)\s+instructions\s*:",
    }.items()
}


def find_injection_patterns(text: str) -> list[str]:
    """Returns the names of every injection pattern found in `text`."""
    if not text:
        return []
    return [name for name, pattern in _PATTERNS.items() if pattern.search(text)]


def detect_injection(text: str) -> bool:
    return bool(find_injection_patterns(text))


def filter_injected_chunks(chunks: list) -> tuple[list, list]:
    """Splits LangChain Documents into (clean, quarantined)."""
    clean, quarantined = [], []
    for chunk in chunks:
        (quarantined if detect_injection(chunk.page_content) else clean).append(chunk)
    return clean, quarantined
