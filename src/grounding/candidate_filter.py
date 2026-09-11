"""Candidate semantic-consistency filtering and sub-region suppression.

Addresses the single highest-leverage regression cause found in the Day 3.5
full-split benchmark: the spatial reranker would reorder *any* candidate
Grounding DINO returned, including off-category false positives (a dog,
when asked for "the goat on the right"), purely because it was positioned
favorably. This module filters candidates by plausible label consistency
*before* any spatial/ordinal scoring happens -- it never introduces a new
model, just uses the label text Grounding DINO already returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from data.boxes import box_area
from grounding.base import GroundingPrediction

BoxXYXY = tuple[float, float, float, float]

# Near-synonym groups: a candidate labeled with any word in a group is
# considered consistent with a target noun from the same group. Kept small
# and conservative -- the goal is to catch the common RefCOCO cases (any
# person-referring noun), not build a general thesaurus.
_SYNONYM_GROUPS: list[set[str]] = [
    {"person", "woman", "man", "guy", "girl", "lady", "boy", "kid", "child", "children", "people", "gentleman"},
    {"couch", "sofa"},
    {"tv", "television"},
    {"cellphone", "phone", "smartphone"},
]


@dataclass(frozen=True)
class CandidateFilterResult:
    kept_candidates: list[GroundingPrediction]
    rejected_candidates: list[GroundingPrediction] = field(default_factory=list)
    reason_by_candidate: dict[int, str] = field(default_factory=dict)
    filter_applied: bool = False
    filter_fallback: bool = False


def _synonym_group(word: str) -> set[str] | None:
    for group in _SYNONYM_GROUPS:
        if word in group:
            return group
    return None


def label_matches_noun(label: str, noun: str) -> bool:
    """Conservative plausibility check, not exact matching.

    True if the noun and label share a word stem either way (substring, in
    either direction, to tolerate "the goat" vs "goat"), or belong to the
    same synonym group (e.g. "person" vs "woman").
    """
    label = label.lower().strip()
    noun = noun.lower().strip()
    if not label or not noun:
        return False
    if noun in label or label in noun:
        return True
    group = _synonym_group(noun)
    if group and any(word in label for word in group):
        return True
    return False


def filter_candidates(
    predictions: list[GroundingPrediction],
    target_noun: str | None,
) -> CandidateFilterResult:
    """Keep only candidates whose label plausibly matches `target_noun`.

    Rule B: if `target_noun` is None (extraction was uncertain), filtering
    is skipped entirely -- the goal is catching obvious cross-category
    errors, not inventing new false negatives from a shaky noun guess.
    Rule C: if every candidate would be rejected, fall back to the original
    list untouched (`filter_fallback=True`) rather than ever return empty.
    """
    if not predictions or target_noun is None:
        return CandidateFilterResult(kept_candidates=list(predictions), filter_applied=False)

    kept: list[GroundingPrediction] = []
    rejected: list[GroundingPrediction] = []
    reasons: dict[int, str] = {}
    for i, pred in enumerate(predictions):
        if label_matches_noun(pred.label, target_noun):
            kept.append(pred)
        else:
            rejected.append(pred)
            reasons[i] = f"label {pred.label!r} not consistent with target noun {target_noun!r}"

    if not kept:
        return CandidateFilterResult(
            kept_candidates=list(predictions),
            filter_applied=False,
            filter_fallback=True,
        )

    return CandidateFilterResult(
        kept_candidates=kept,
        rejected_candidates=rejected,
        reason_by_candidate=reasons,
        filter_applied=bool(rejected),
    )


def _intersection_area(a: BoxXYXY, b: BoxXYXY) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return box_area((ix1, iy1, ix2, iy2))


def suppress_subregion_candidates(
    predictions: list[GroundingPrediction],
    *,
    containment_ratio_threshold: float = 0.8,
    relative_area_threshold: float = 0.5,
) -> tuple[list[GroundingPrediction], list[int]]:
    """Drop small boxes that are mostly contained within a larger, similarly
    labeled candidate -- e.g. a face/beard box nested inside the correct
    full-person box, which can otherwise out-rank the full box purely by
    having a more extreme center position.

    Never returns an empty list even if everything would be suppressed
    (falls back to the original list) -- this is a precision improvement,
    not a way to end up with zero candidates.
    """
    n = len(predictions)
    suppressed: set[int] = set()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            small, large = predictions[i], predictions[j]
            small_area = box_area(small.bbox_xyxy)
            large_area = box_area(large.bbox_xyxy)
            if small_area <= 0 or large_area <= 0 or small_area >= large_area:
                continue
            if not label_matches_noun(small.label, large.label) and not label_matches_noun(large.label, small.label):
                continue
            containment = _intersection_area(small.bbox_xyxy, large.bbox_xyxy) / small_area
            if containment >= containment_ratio_threshold and (small_area / large_area) < relative_area_threshold:
                suppressed.add(i)

    if suppressed and len(suppressed) < n:
        kept = [p for idx, p in enumerate(predictions) if idx not in suppressed]
        return kept, sorted(suppressed)
    return list(predictions), []
