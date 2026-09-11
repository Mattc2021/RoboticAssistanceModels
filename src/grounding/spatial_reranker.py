"""Deterministic spatial/ordinal reranking of Grounding DINO candidates.

Operates only on candidates the detector already judged relevant to the
expression and confident enough to return (`GroundingModel.predict`'s
output) -- this module never rescans the whole image, it only reorders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from evaluation.grounding_metrics import rank_predictions
from grounding.base import GroundingPrediction
from grounding.expression_parser import SpatialConstraints, parse_expression

BoxXYXY = tuple[float, float, float, float]

DEFAULT_CONFIDENCE_WEIGHT = 0.4
DEFAULT_SPATIAL_WEIGHT = 0.6


@dataclass(frozen=True)
class CandidateGeometry:
    center_x: float
    center_y: float
    normalized_center_x: float
    normalized_center_y: float
    width: float
    height: float
    area: float


@dataclass(frozen=True)
class RerankingResult:
    original_rank: int
    new_rank: int
    detector_confidence: float
    spatial_score: float | None
    final_score: float
    constraints: SpatialConstraints
    reranking_applied: bool
    reason: str


def compute_geometry(box: BoxXYXY, *, image_width: float, image_height: float) -> CandidateGeometry:
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    width = x2 - x1
    height = y2 - y1
    return CandidateGeometry(
        center_x=center_x,
        center_y=center_y,
        normalized_center_x=(center_x / image_width) if image_width else 0.0,
        normalized_center_y=(center_y / image_height) if image_height else 0.0,
        width=width,
        height=height,
        area=width * height,
    )


def spatial_score(geometry: CandidateGeometry, constraints: SpatialConstraints) -> float | None:
    """Higher is better. None if no non-ordinal spatial constraint applies."""
    components: list[float] = []

    if constraints.horizontal == "left":
        components.append(1.0 - geometry.normalized_center_x)
    elif constraints.horizontal == "right":
        components.append(geometry.normalized_center_x)

    if constraints.vertical == "top":
        components.append(1.0 - geometry.normalized_center_y)
    elif constraints.vertical == "bottom":
        components.append(geometry.normalized_center_y)

    if constraints.center:
        distance = math.sqrt(
            (geometry.normalized_center_x - 0.5) ** 2 + (geometry.normalized_center_y - 0.5) ** 2
        )
        components.append(1.0 - distance)

    if not components:
        return None
    return sum(components) / len(components)


def _describe_constraints(constraints: SpatialConstraints) -> str:
    parts = [p for p in (constraints.vertical, constraints.horizontal) if p]
    if constraints.center:
        parts.append("center")
    return "+".join(parts) if parts else "spatial"


def _no_op_result(predictions: list[GroundingPrediction], constraints: SpatialConstraints, reason: str) -> RerankingResult:
    top = predictions[0]
    return RerankingResult(
        original_rank=0,
        new_rank=0,
        detector_confidence=top.score,
        spatial_score=None,
        final_score=top.score,
        constraints=constraints,
        reranking_applied=False,
        reason=reason,
    )


def _rerank_ordinal(
    ranked: list[GroundingPrediction],
    constraints: SpatialConstraints,
    *,
    image_width: float,
    image_height: float,
) -> tuple[list[GroundingPrediction], RerankingResult]:
    n = len(ranked)
    geometries = [compute_geometry(p.bbox_xyxy, image_width=image_width, image_height=image_height) for p in ranked]

    order = list(range(n))
    if constraints.ordinal_direction == "right":
        order.sort(key=lambda i: geometries[i].center_x, reverse=True)
    else:
        order.sort(key=lambda i: geometries[i].center_x)

    target_pos = constraints.ordinal - 1
    if target_pos >= n:
        result = RerankingResult(
            original_rank=0,
            new_rank=0,
            detector_confidence=ranked[0].score,
            spatial_score=None,
            final_score=ranked[0].score,
            constraints=constraints,
            reranking_applied=False,
            reason=f"ordinal_unresolvable: need {constraints.ordinal} candidate(s) from the {constraints.ordinal_direction}, have {n}",
        )
        return ranked, result

    chosen_idx = order[target_pos]
    chosen = ranked[chosen_idx]
    rest = [ranked[i] for i in range(n) if i != chosen_idx]
    new_order = [chosen, *rest]

    result = RerankingResult(
        original_rank=chosen_idx,
        new_rank=0,
        detector_confidence=chosen.score,
        spatial_score=None,
        final_score=chosen.score,
        constraints=constraints,
        reranking_applied=chosen_idx != 0,
        reason=f"ordinal selection: {constraints.ordinal} from {constraints.ordinal_direction}",
    )
    return new_order, result


def _rerank_spatial(
    ranked: list[GroundingPrediction],
    constraints: SpatialConstraints,
    *,
    image_width: float,
    image_height: float,
    confidence_weight: float,
    spatial_weight: float,
) -> tuple[list[GroundingPrediction], RerankingResult]:
    # Grounding DINO's scores are already sigmoid confidences in [0, 1], so
    # "normalized_confidence" is just the raw score. Min-max normalizing
    # across this query's (often only 2-3) candidates would inflate a tiny
    # real gap (e.g. 0.41 vs 0.41) into a full 0-to-1 swing, letting
    # confidence dominate the spatial term regardless of the weights --
    # defeating the reranker on exactly the near-tied-confidence cases
    # (e.g. two motorcycles) it's meant to fix.
    scored = []
    for idx, pred in enumerate(ranked):
        geometry = compute_geometry(pred.bbox_xyxy, image_width=image_width, image_height=image_height)
        s_score = spatial_score(geometry, constraints)
        final = confidence_weight * pred.score + spatial_weight * (s_score or 0.0)
        scored.append((idx, pred, s_score, final))

    scored.sort(key=lambda t: t[3], reverse=True)
    new_order = [t[1] for t in scored]
    top_idx, top_pred, top_spatial, top_final = scored[0]

    applied = top_idx != 0
    reason = f"{_describe_constraints(constraints)} spatial reranking" if applied else "spatial reranking (no change)"
    result = RerankingResult(
        original_rank=top_idx,
        new_rank=0,
        detector_confidence=top_pred.score,
        spatial_score=top_spatial,
        final_score=top_final,
        constraints=constraints,
        reranking_applied=applied,
        reason=reason,
    )
    return new_order, result


def rerank(
    predictions: list[GroundingPrediction],
    expression: str,
    *,
    image_width: float,
    image_height: float,
    confidence_weight: float = DEFAULT_CONFIDENCE_WEIGHT,
    spatial_weight: float = DEFAULT_SPATIAL_WEIGHT,
    enabled: bool = True,
) -> tuple[list[GroundingPrediction], RerankingResult]:
    """Reorder `predictions` using spatial/ordinal cues parsed from `expression`.

    Returns (possibly reordered predictions, an explanation of what happened).
    Falls back to the original detector ranking (reranking_applied=False)
    whenever there's nothing to do: disabled, no/one candidate, or an
    expression with no supported spatial/ordinal constraint.
    """
    constraints = parse_expression(expression)
    ranked = rank_predictions(predictions)

    if not ranked:
        empty_result = RerankingResult(
            original_rank=0,
            new_rank=0,
            detector_confidence=0.0,
            spatial_score=None,
            final_score=0.0,
            constraints=constraints,
            reranking_applied=False,
            reason="no candidates",
        )
        return ranked, empty_result

    if not enabled:
        return ranked, _no_op_result(ranked, constraints, "reranker disabled")

    if len(ranked) == 1:
        return ranked, _no_op_result(ranked, constraints, "single candidate")

    if not constraints.supported:
        return ranked, _no_op_result(ranked, constraints, "unsupported expression")

    if constraints.ordinal is not None:
        return _rerank_ordinal(ranked, constraints, image_width=image_width, image_height=image_height)

    return _rerank_spatial(
        ranked,
        constraints,
        image_width=image_width,
        image_height=image_height,
        confidence_weight=confidence_weight,
        spatial_weight=spatial_weight,
    )


@dataclass
class SpatialReranker:
    """Callable adapter matching the `(predictions, expression, **geometry)` shape run_inference expects."""

    confidence_weight: float = DEFAULT_CONFIDENCE_WEIGHT
    spatial_weight: float = DEFAULT_SPATIAL_WEIGHT
    enabled: bool = True

    def __call__(
        self,
        predictions: list[GroundingPrediction],
        expression: str,
        *,
        image_width: float,
        image_height: float,
    ) -> tuple[list[GroundingPrediction], RerankingResult]:
        return rerank(
            predictions,
            expression,
            image_width=image_width,
            image_height=image_height,
            confidence_weight=self.confidence_weight,
            spatial_weight=self.spatial_weight,
            enabled=self.enabled,
        )
