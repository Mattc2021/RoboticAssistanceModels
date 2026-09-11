"""Deterministic spatial/ordinal parsing of referring expressions.

No LLM, no learned model -- a fixed vocabulary of spatial and ordinal cues.
Expressions using vocabulary outside this list simply come back
`supported=False`, and callers (the reranker) must fall back to the
original detector ranking rather than guess.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

_ORDINAL_WORDS = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
}

_ORDINAL_PATTERN = r"\b(" + "|".join(re.escape(w) for w in _ORDINAL_WORDS) + r")\b"
_ORDINAL_DIRECTION_PATTERN = r"\bfrom\s+(?:the\s+)?(left|right)\b"

_LEFT_SPECIFIC = [r"\bon the left\b", r"\bleftmost\b"]
_RIGHT_SPECIFIC = [r"\bon the right\b", r"\brightmost\b"]
_TOP_SPECIFIC = [r"\buppermost\b", r"\bupper\b"]
_BOTTOM_SPECIFIC = [r"\bbottommost\b", r"\blower\b"]
_CENTER_PATTERNS = [r"\bmiddle\b", r"\bcenter\b", r"\bcentral\b"]

_STOPWORDS = {
    "the", "a", "an", "of", "on", "in", "from", "is", "it", "this", "that",
    "to", "with", "and", "or", "at",
}
# Filler/affirmation words that carry no object-descriptive content on
# their own, e.g. a RefCOCO annotation of just "yep" or "here".
_FILLER_WORDS = {"yep", "yes", "yeah", "ok", "okay", "um", "uh", "here", "there"}
_UNSUPPORTED_HINTS = [
    "nearest", "closest", "farthest", "furthest", "behind", "front",
    "beside", "next to", "above", "below",
]


@dataclass(frozen=True)
class SpatialConstraints:
    horizontal: str | None = None  # "left" | "right"
    vertical: str | None = None  # "top" | "bottom"
    ordinal: int | None = None
    ordinal_direction: str | None = None  # "left" | "right"
    center: bool = False
    supported: bool = False
    matched_terms: list[str] = field(default_factory=list)


class ExpressionStatus(str, Enum):
    STANDARD = "STANDARD"
    SPATIAL = "SPATIAL"
    ORDINAL = "ORDINAL"
    AMBIGUOUS = "AMBIGUOUS"
    UNSUPPORTED = "UNSUPPORTED"


def _blank_span(text: str, match: re.Match) -> str:
    start, end = match.span()
    return text[:start] + (" " * (end - start)) + text[end:]


def parse_expression(text: str) -> SpatialConstraints:
    """Extract spatial/ordinal constraints from a referring expression.

    Ordinal constraints require an explicit "from left/right" anchor (per
    the supported-language spec); a bare ordinal word like "second" with no
    direction is not resolvable and is left unset.
    """
    working = text.lower().strip()
    matched_terms: list[str] = []

    ordinal: int | None = None
    ordinal_direction: str | None = None
    m_ord = re.search(_ORDINAL_PATTERN, working)
    m_dir = re.search(_ORDINAL_DIRECTION_PATTERN, working)
    if m_ord and m_dir:
        ordinal = _ORDINAL_WORDS[m_ord.group(1)]
        ordinal_direction = m_dir.group(1)
        matched_terms.append(m_ord.group(1))
        matched_terms.append(m_dir.group(0))
        # Blank the consumed spans so "from right" doesn't also register as
        # a standalone horizontal="right" constraint below.
        working = _blank_span(working, m_ord)
        working = _blank_span(working, m_dir)

    horizontal: str | None = None
    for pat in _LEFT_SPECIFIC:
        m = re.search(pat, working)
        if m:
            horizontal, matched = "left", m.group(0)
            matched_terms.append(matched)
            break
    if horizontal is None:
        for pat in _RIGHT_SPECIFIC:
            m = re.search(pat, working)
            if m:
                horizontal, matched = "right", m.group(0)
                matched_terms.append(matched)
                break
    if horizontal is None:
        m = re.search(r"\bleft\b", working)
        if m:
            horizontal = "left"
            matched_terms.append(m.group(0))
    if horizontal is None:
        m = re.search(r"\bright\b", working)
        if m:
            horizontal = "right"
            matched_terms.append(m.group(0))

    vertical: str | None = None
    for pat in _TOP_SPECIFIC:
        m = re.search(pat, working)
        if m:
            vertical, matched = "top", m.group(0)
            matched_terms.append(matched)
            break
    if vertical is None:
        for pat in _BOTTOM_SPECIFIC:
            m = re.search(pat, working)
            if m:
                vertical, matched = "bottom", m.group(0)
                matched_terms.append(matched)
                break
    if vertical is None:
        m = re.search(r"\btop\b", working)
        if m:
            vertical = "top"
            matched_terms.append(m.group(0))
    if vertical is None:
        m = re.search(r"\bbottom\b", working)
        if m:
            vertical = "bottom"
            matched_terms.append(m.group(0))

    center = False
    for pat in _CENTER_PATTERNS:
        m = re.search(pat, working)
        if m:
            center = True
            matched_terms.append(m.group(0))
            break

    supported = bool(horizontal or vertical or center or ordinal is not None)

    return SpatialConstraints(
        horizontal=horizontal,
        vertical=vertical,
        ordinal=ordinal,
        ordinal_direction=ordinal_direction,
        center=center,
        supported=supported,
        matched_terms=matched_terms,
    )


def classify_expression(text: str, constraints: SpatialConstraints) -> ExpressionStatus:
    """Bucket an expression for reporting (not used by the reranker itself)."""
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9']+", lowered)
    consumed = {w for term in constraints.matched_terms for w in term.split()}
    content_tokens = [
        t for t in tokens if t not in _STOPWORDS and t not in consumed and t not in _FILLER_WORDS
    ]

    if not content_tokens:
        return ExpressionStatus.AMBIGUOUS
    if constraints.ordinal is not None:
        return ExpressionStatus.ORDINAL
    if constraints.horizontal or constraints.vertical or constraints.center:
        return ExpressionStatus.SPATIAL
    if any(hint in lowered for hint in _UNSUPPORTED_HINTS):
        return ExpressionStatus.UNSUPPORTED
    return ExpressionStatus.STANDARD
