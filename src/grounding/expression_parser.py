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


def _parse_with_vocab(
    text: str,
    *,
    left_specific: list[str],
    right_specific: list[str],
    left_bare: list[str],
    right_bare: list[str],
    top_specific: list[str],
    bottom_specific: list[str],
    top_bare: list[str],
    bottom_bare: list[str],
    center_patterns: list[str],
) -> SpatialConstraints:
    """Shared matching algorithm, parameterized by vocabulary.

    `parse_expression` (frozen, Day 3/3.5 vocabulary) and `parse_expression_v2`
    (expanded, Day 3.75 vocabulary) both call this so the underlying
    left/right/top/bottom/center/ordinal *algorithm* never diverges between
    versions -- only which words it recognizes does.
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

    def find_first(patterns: list[str]) -> str | None:
        for pat in patterns:
            m = re.search(pat, working)
            if m:
                matched_terms.append(m.group(0))
                return m.group(0)
        return None

    horizontal: str | None = None
    if find_first(left_specific) is not None:
        horizontal = "left"
    elif find_first(right_specific) is not None:
        horizontal = "right"
    elif find_first(left_bare) is not None:
        horizontal = "left"
    elif find_first(right_bare) is not None:
        horizontal = "right"

    vertical: str | None = None
    if find_first(top_specific) is not None:
        vertical = "top"
    elif find_first(bottom_specific) is not None:
        vertical = "bottom"
    elif find_first(top_bare) is not None:
        vertical = "top"
    elif find_first(bottom_bare) is not None:
        vertical = "bottom"

    center = find_first(center_patterns) is not None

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


def parse_expression(text: str) -> SpatialConstraints:
    """Extract spatial/ordinal constraints from a referring expression.

    Ordinal constraints require an explicit "from left/right" anchor (per
    the supported-language spec); a bare ordinal word like "second" with no
    direction is not resolvable and is left unset.

    This is the frozen Day 3/3.5 vocabulary -- do not add words here; add
    them to `parse_expression_v2` instead, so Day 3/3.5 runs stay
    reproducible.
    """
    return _parse_with_vocab(
        text,
        left_specific=_LEFT_SPECIFIC,
        right_specific=_RIGHT_SPECIFIC,
        left_bare=[r"\bleft\b"],
        right_bare=[r"\bright\b"],
        top_specific=_TOP_SPECIFIC,
        bottom_specific=_BOTTOM_SPECIFIC,
        top_bare=[r"\btop\b"],
        bottom_bare=[r"\bbottom\b"],
        center_patterns=_CENTER_PATTERNS,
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


# ---------------------------------------------------------------------------
# Day 3.75: expanded vocabulary, target-noun/attribute extraction, and parse-
# confidence, used only by the v2 reranker. `parse_expression` above (Day
# 3/3.5, frozen) is untouched -- these are additive so those runs stay
# reproducible.
# ---------------------------------------------------------------------------

_LEFT_SPECIFIC_V2 = [*_LEFT_SPECIFIC, r"\blhs\b"]
_RIGHT_SPECIFIC_V2 = [*_RIGHT_SPECIFIC, r"\brhs\b"]
_LEFT_BARE_V2 = [r"\bleft\b", r"\blt\b"]
_RIGHT_BARE_V2 = [r"\bright\b", r"\brt\b"]
_TOP_SPECIFIC_V2 = [*_TOP_SPECIFIC, r"\btopmost\b"]
_BOTTOM_SPECIFIC_V2 = [*_BOTTOM_SPECIFIC, r"\blowermost\b"]
_CENTER_PATTERNS_V2 = [*_CENTER_PATTERNS, r"\bcentre\b"]

_COLOR_TERMS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "white", "black", "brown", "gray", "grey", "tan", "beige", "maroon",
}
_CLOTHING_TERMS = {
    "shirt", "dress", "jacket", "coat", "hat", "cap", "pants", "jeans",
    "shoes", "sweater", "tie", "scarf", "glasses", "suit", "vest", "shorts",
    "skirt", "sweatshirt", "hoodie",
}
_CORNER_HINT_TOKENS = {"ul", "ur", "ll", "lr", "nw", "ne", "sw", "se", "corner"}


class ConstraintParseConfidence(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    NONE = "NONE"


@dataclass(frozen=True)
class ParsedExpression:
    target_noun: str | None
    color_terms: list[str]
    clothing_terms: list[str]
    spatial_constraints: SpatialConstraints
    ordinal: int | None
    ordinal_direction: str | None
    parse_confidence: ConstraintParseConfidence


def parse_expression_v2(text: str) -> SpatialConstraints:
    """Expanded Day 3.75 vocabulary: adds lt/rt/lhs/rhs, topmost, lowermost, centre.

    Same underlying algorithm as `parse_expression` (see `_parse_with_vocab`)
    -- only the recognized word list differs, so e.g. "tan cake at upper rt"
    now fully resolves to top+right instead of silently dropping "rt".
    """
    return _parse_with_vocab(
        text,
        left_specific=_LEFT_SPECIFIC_V2,
        right_specific=_RIGHT_SPECIFIC_V2,
        left_bare=_LEFT_BARE_V2,
        right_bare=_RIGHT_BARE_V2,
        top_specific=_TOP_SPECIFIC_V2,
        bottom_specific=_BOTTOM_SPECIFIC_V2,
        top_bare=[r"\btop\b"],
        bottom_bare=[r"\bbottom\b"],
        center_patterns=_CENTER_PATTERNS_V2,
    )


def extract_color_terms(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    return [t for t in tokens if t in _COLOR_TERMS]


def extract_clothing_terms(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    return [t for t in tokens if t in _CLOTHING_TERMS]


def extract_target_noun(text: str, constraints: SpatialConstraints | None = None) -> str | None:
    """Conservative deterministic head-noun guess, or None if unsure.

    Strips recognized spatial/ordinal terms, stopwords/filler, and
    color/clothing modifiers, then takes the first remaining content token.
    This works for both pre-modifier ("middle fruit") and post-modifier
    ("goat on the right") RefCOCO phrasing, since in both cases the head
    noun is whichever content word survives stripping the modifiers/locators
    -- first in reading order. Returning None (rather than guessing) is
    deliberate: callers must skip semantic filtering when uncertain instead
    of risking a false-negative rejection of the correct candidate.
    """
    if constraints is None:
        constraints = parse_expression_v2(text)
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    consumed = {w for term in constraints.matched_terms for w in term.split()}
    base_content = [t for t in tokens if t not in _STOPWORDS and t not in consumed and t not in _FILLER_WORDS]
    if not base_content:
        return None

    # Some words (e.g. "orange") are ambiguous between a color modifier and
    # the head noun itself. Only strip color/clothing words when something
    # else remains to serve as the noun; otherwise the "color" word almost
    # certainly *is* the noun ("topmost orange" -> "orange", not None).
    colors = set(extract_color_terms(text))
    clothing = set(extract_clothing_terms(text))
    without_modifiers = [t for t in base_content if t not in colors and t not in clothing]
    content = without_modifiers if without_modifiers else base_content
    return content[0]


def classify_parse_confidence(text: str, constraints: SpatialConstraints) -> ConstraintParseConfidence:
    """Flag expressions where spatial language is present but only partly understood.

    A conservative safety net for vocabulary gaps not yet covered by
    `parse_expression_v2` (e.g. corner/quadrant abbreviations like "ul"),
    distinct from vocabulary expansion itself (which fixes specific known
    gaps -- "rt", "lt", etc. -- directly rather than flagging them).
    """
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z0-9']+", lowered))
    has_constraint = bool(
        constraints.horizontal or constraints.vertical or constraints.center or constraints.ordinal is not None
    )
    has_corner_hint = bool(tokens & _CORNER_HINT_TOKENS)

    if has_corner_hint and not (constraints.horizontal and constraints.vertical):
        return ConstraintParseConfidence.PARTIAL
    if has_constraint:
        return ConstraintParseConfidence.FULL
    return ConstraintParseConfidence.NONE


def parse_expression_full(text: str) -> ParsedExpression:
    """Full Day 3.75 parse: spatial/ordinal constraints plus noun/attributes."""
    constraints = parse_expression_v2(text)
    return ParsedExpression(
        target_noun=extract_target_noun(text, constraints),
        color_terms=extract_color_terms(text),
        clothing_terms=extract_clothing_terms(text),
        spatial_constraints=constraints,
        ordinal=constraints.ordinal,
        ordinal_direction=constraints.ordinal_direction,
        parse_confidence=classify_parse_confidence(text, constraints),
    )
