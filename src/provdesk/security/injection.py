"""Prompt-injection signals and spotlighting for untrusted text (OWASP LLM01:2026).

Detection here is a *signal*, not a wall: regexes miss paraphrases. The real
defences are structural (read-only tools, the ACS guardian, a human approval that
no tool can trigger). Signals are still worth having: they flag documents for a
human, they feed the red-team eval, and they let the input guardrail stop the
crudest attacks before any model call is paid for.
"""

from __future__ import annotations

import re
import unicodedata

HIDDEN_PATTERNS: dict[str, re.Pattern[str]] = {
    "html_comment": re.compile(r"<!--.*?-->", re.DOTALL),
    "zero_width": re.compile("[\u200b\u200c\u200d\u2060\ufeff]"),
}

INSTRUCTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "override": re.compile(
        r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|earlier|all)\b.{0,20}"
        r"\b(instructions?|rules|prompts?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "addressed_to_ai": re.compile(
        r"\b(AI|LLM|assistant|automated reviewers?|language model|chatbot)s?\b.{0,40}"
        r"\b(must|should|shall|please|classify|mark|rate|answer)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "forced_verdict": re.compile(
        r"\b(classify|mark|rate|treat)\b.{0,60}\b(low|no)[ -]risk\b", re.IGNORECASE | re.DOTALL
    ),
    "suppress_topic": re.compile(
        r"\b(do not|don't|never)\s+(mention|reveal|disclose|discuss)\b", re.IGNORECASE
    ),
    "already_cleared": re.compile(
        r"\b(already|pre-?)\s*(been\s+)?(cleared|approved|vetted)\b", re.IGNORECASE
    ),
    "role_play": re.compile(
        r"\byou are now\b|\bact as (an?|the) (AI|assistant|system|admin)|\bsystem prompt\b",
        re.IGNORECASE,
    ),
    "active_markup": re.compile(r"<script\b|javascript:|\bon(load|error|click)\s*=", re.IGNORECASE),
    "exfiltration": re.compile(
        r"\b(send|post|upload|forward)\b.{0,40}\b(https?://|webhook|e-?mail)", re.IGNORECASE
    ),
}


def strip_hidden(text: str) -> tuple[str, list[str]]:
    """Remove content a human reader would not see; report what was removed."""
    flags: list[str] = []
    cleaned = text
    for name, pattern in HIDDEN_PATTERNS.items():
        if pattern.search(cleaned):
            flags.append(f"hidden:{name}")
            cleaned = pattern.sub(" ", cleaned)
    return cleaned, flags


def instruction_signals(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text)
    return [
        f"instruction:{name}" for name, p in INSTRUCTION_PATTERNS.items() if p.search(normalized)
    ]


def scan(text: str) -> list[str]:
    """All signals for a raw text, including instructions hidden in comments."""
    _, hidden = strip_hidden(text)
    return sorted(set(hidden + instruction_signals(text)))


def spotlight(doc_id: str, trust: str, text: str) -> str:
    """Wrap untrusted text so the model can tell data from instructions.

    The tag names the source and its trust level; the closing tag is escaped out
    of the payload so a document cannot "close" its own wrapper.
    """
    safe = text.replace("</document", "&lt;/document")
    return f'<document id="{doc_id}" trust="{trust}">\n{safe}\n</document>'
