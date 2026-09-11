"""Day 3.75 reranker: candidate filtering + safer spatial reasoning.

Builds on `spatial_reranker.py` (frozen, Day 3/3.5) rather than modifying
it, so those runs stay exactly reproducible. This version adds, in order:

  1. semantic candidate filtering (candidate_filter.filter_candidates)
  2. sub-region/duplicate-box suppression (candidate_filter.suppress_subregion_candidates)
  3. cluster-relative "center"/"middle" scoring, instead of absolute image center
  4. an expanded spatial vocabulary (expression_parser.parse_expression_v2)
  5. a minimum override margin before replacing the detector's own top-1
  6. ordinal reranking gated off by default (parsed for analysis, not acted on)

Confidence/spatial weights (0.4/0.6) stay identical to Day 3 -- this file
changes *decision logic*, not scoring weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from evaluation.grounding_metrics import rank_predictions
from grounding.base import GroundingPrediction
from grounding.candidate_filter import CandidateFilterResult, filter_candidates, suppress_subregion_candidates
from grounding.expression_parser import (
    ConstraintParseConfidence,
    SpatialConstraints,
    classify_parse_confidence,
    extract_target_noun,
    parse_expression_v2,
)
from grounding.spatial_reranker import DEFAULT_CONFIDENCE_WEIGHT, DEFAULT_SPATIAL_WEIGHT, CandidateGeometry, compute_geometry

BoxXYXY = tuple[float, float, float, float]

DEFAULT_MIN_OVERRIDE_MARGIN = 0.05
DEFAULT_CENTER_MODE = "cluster_2d"  # or "horizontal_cluster"


@dataclass(frozen=True)
class RerankingResultV2:
    expression: str
    target_noun: str | None
    constraints: SpatialConstraints
    parse_confidence: ConstraintParseConfidence
    filter_result: CandidateFilterResult
    subregion_suppressed_indices: list[int]
    candidate_count_before_filter: int
    candidate_count_after_filter: int
    center_mode: str
    detector_confidence: float
    spatial_score: float | None
    final_score: float
    override_margin: float
    margin_met: bool
    reranking_applied: bool
    reason: str


def compute_cluster_center(
    geometries: list[CandidateGeometry],
    *,
    mode: str = DEFAULT_CENTER_MODE,
) -> tuple[float, float]:
    """Centroid of the candidate cluster, not the absolute image center.

    "Middle fruit" means the middle one *among these fruit*, not whichever
    one happens to sit near the photo's (0.5, 0.5) -- that was a confirmed
    Day 3.5 regression cause (IoU 0.96 -> 0.04 on exactly this expression).
    """
    if not geometries:
        return (0.5, 0.5)
    cx = sum(g.normalized_center_x for g in geometries) / len(geometries)
    if mode == "horizontal_cluster":
        return (cx, 0.5)
    cy = sum(g.normalized_center_y for g in geometries) / len(geometries)
    return (cx, cy)


def spatial_score_v2(
    geometry: CandidateGeometry,
    constraints: SpatialConstraints,
    cluster_center: tuple[float, float],
    *,
    center_mode: str = DEFAULT_CENTER_MODE,
) -> float | None:
    """Same left/right/top/bottom scoring as v1; "center" uses `cluster_center`."""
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
        cx, cy = cluster_center
        if center_mode == "horizontal_cluster":
            distance = abs(geometry.normalized_center_x - cx)
        else:
            distance = math.sqrt((geometry.normalized_center_x - cx) ** 2 + (geometry.normalized_center_y - cy) ** 2)
        components.append(1.0 - distance)

    if not components:
        return None
    return sum(components) / len(components)


def _no_op_v2(
    predictions: list[GroundingPrediction],
    expression: str,
    constraints: SpatialConstraints,
    target_noun: str | None,
    parse_confidence: ConstraintParseConfidence,
    filter_result: CandidateFilterResult,
    suppressed: list[int],
    before: int,
    center_mode: str,
    margin: float,
    reason: str,
) -> RerankingResultV2:
    top = predictions[0]
    return RerankingResultV2(
        expression=expression,
        target_noun=target_noun,
        constraints=constraints,
        parse_confidence=parse_confidence,
        filter_result=filter_result,
        subregion_suppressed_indices=suppressed,
        candidate_count_before_filter=before,
        candidate_count_after_filter=len(filter_result.kept_candidates),
        center_mode=center_mode,
        detector_confidence=top.score,
        spatial_score=None,
        final_score=top.score,
        override_margin=margin,
        margin_met=False,
        reranking_applied=False,
        reason=reason,
    )


def _rerank_ordinal_v2(
    working: list[GroundingPrediction],
    constraints: SpatialConstraints,
) -> tuple[list[GroundingPrediction], int]:
    """Same left-to-right/right-to-left counting as v1, over `working` candidates."""
    n = len(working)
    order = list(range(n))
    xs = [(p.bbox_xyxy[0] + p.bbox_xyxy[2]) / 2.0 for p in working]
    if constraints.ordinal_direction == "right":
        order.sort(key=lambda i: xs[i], reverse=True)
    else:
        order.sort(key=lambda i: xs[i])

    target_pos = constraints.ordinal - 1
    if target_pos >= n:
        return working, -1

    chosen_idx = order[target_pos]
    chosen = working[chosen_idx]
    rest = [working[i] for i in range(n) if i != chosen_idx]
    return [chosen, *rest], chosen_idx


def rerank_v2(
    predictions: list[GroundingPrediction],
    expression: str,
    *,
    image_width: float,
    image_height: float,
    confidence_weight: float = DEFAULT_CONFIDENCE_WEIGHT,
    spatial_weight: float = DEFAULT_SPATIAL_WEIGHT,
    min_override_margin: float = DEFAULT_MIN_OVERRIDE_MARGIN,
    ordinal_reranking_enabled: bool = False,
    center_mode: str = DEFAULT_CENTER_MODE,
    enable_candidate_filter: bool = True,
    enable_subregion_suppression: bool = True,
    enabled: bool = True,
) -> tuple[list[GroundingPrediction], RerankingResultV2]:
    constraints = parse_expression_v2(expression)
    parse_confidence = classify_parse_confidence(expression, constraints)
    target_noun = extract_target_noun(expression, constraints)

    ranked = rank_predictions(predictions)
    before_count = len(ranked)

    empty_filter = CandidateFilterResult(kept_candidates=list(ranked))

    if not ranked:
        result = RerankingResultV2(
            expression=expression, target_noun=target_noun, constraints=constraints,
            parse_confidence=parse_confidence, filter_result=empty_filter, subregion_suppressed_indices=[],
            candidate_count_before_filter=0, candidate_count_after_filter=0, center_mode=center_mode,
            detector_confidence=0.0, spatial_score=None, final_score=0.0, override_margin=min_override_margin,
            margin_met=False, reranking_applied=False, reason="no candidates",
        )
        return ranked, result

    if not enabled or len(ranked) == 1:
        return ranked, _no_op_v2(
            ranked, expression, constraints, target_noun, parse_confidence, empty_filter, [], before_count,
            center_mode, min_override_margin, "reranker disabled" if not enabled else "single candidate",
        )

    baseline_top = ranked[0]

    # Step 1: semantic candidate filtering.
    if enable_candidate_filter:
        filter_result = filter_candidates(ranked, target_noun)
    else:
        filter_result = CandidateFilterResult(kept_candidates=list(ranked))
    working = filter_result.kept_candidates

    # Step 2: sub-region/duplicate suppression.
    suppressed: list[int] = []
    if enable_subregion_suppression:
        working, suppressed = suppress_subregion_candidates(working)

    if not working:
        working = ranked  # never operate on an empty set

    if len(working) == 1:
        return ranked, _no_op_v2(
            ranked, expression, constraints, target_noun, parse_confidence, filter_result, suppressed,
            before_count, center_mode, min_override_margin, "single candidate after filtering",
        )

    # Ordinal: parsed for analysis regardless, but only acted on if enabled.
    if constraints.ordinal is not None:
        if not ordinal_reranking_enabled:
            return ranked, _no_op_v2(
                ranked, expression, constraints, target_noun, parse_confidence, filter_result, suppressed,
                before_count, center_mode, min_override_margin, "ordinal reranking disabled",
            )
        new_working, chosen_idx = _rerank_ordinal_v2(working, constraints)
        if chosen_idx < 0:
            return ranked, _no_op_v2(
                ranked, expression, constraints, target_noun, parse_confidence, filter_result, suppressed,
                before_count, center_mode, min_override_margin,
                f"ordinal_unresolvable: need {constraints.ordinal} candidate(s), have {len(working)}",
            )
        chosen = new_working[0]
        rest = [p for p in ranked if p is not chosen]
        new_order = [chosen, *rest]
        result = RerankingResultV2(
            expression=expression, target_noun=target_noun, constraints=constraints,
            parse_confidence=parse_confidence, filter_result=filter_result, subregion_suppressed_indices=suppressed,
            candidate_count_before_filter=before_count, candidate_count_after_filter=len(working),
            center_mode=center_mode, detector_confidence=chosen.score, spatial_score=None, final_score=chosen.score,
            override_margin=min_override_margin, margin_met=True, reranking_applied=chosen is not baseline_top,
            reason=f"ordinal selection: {constraints.ordinal} from {constraints.ordinal_direction}",
        )
        return new_order, result

    if not constraints.supported:
        return ranked, _no_op_v2(
            ranked, expression, constraints, target_noun, parse_confidence, filter_result, suppressed,
            before_count, center_mode, min_override_margin, "unsupported expression",
        )

    # Step 3: spatial scoring with cluster-relative center.
    geometries = [compute_geometry(p.bbox_xyxy, image_width=image_width, image_height=image_height) for p in working]
    cluster_center = compute_cluster_center(geometries, mode=center_mode) if constraints.center else (0.5, 0.5)

    scored = [
        (p, spatial_score_v2(g, constraints, cluster_center, center_mode=center_mode))
        for p, g in zip(working, geometries)
    ]
    finals = [
        (p, s_score, confidence_weight * p.score + spatial_weight * (s_score or 0.0)) for p, s_score in scored
    ]
    finals.sort(key=lambda t: t[2], reverse=True)
    top_pred, top_spatial, top_final = finals[0]

    baseline_geom = compute_geometry(baseline_top.bbox_xyxy, image_width=image_width, image_height=image_height)
    baseline_spatial = spatial_score_v2(baseline_geom, constraints, cluster_center, center_mode=center_mode)
    baseline_final = confidence_weight * baseline_top.score + spatial_weight * (baseline_spatial or 0.0)

    margin_met = (top_final - baseline_final) >= min_override_margin
    is_different = top_pred.bbox_xyxy != baseline_top.bbox_xyxy or top_pred.score != baseline_top.score
    applied = margin_met and is_different

    if applied:
        rest = [p for p, _, _ in finals[1:]]
        new_order = [top_pred, *rest]
        reason = f"{_describe(constraints)} spatial reranking (margin {top_final - baseline_final:.3f})"
    else:
        new_order = ranked
        if is_different:
            reason = f"override margin not met ({top_final - baseline_final:.3f} < {min_override_margin})"
        else:
            reason = "spatial reranking (no change)"

    result = RerankingResultV2(
        expression=expression, target_noun=target_noun, constraints=constraints, parse_confidence=parse_confidence,
        filter_result=filter_result, subregion_suppressed_indices=suppressed, candidate_count_before_filter=before_count,
        candidate_count_after_filter=len(working), center_mode=center_mode,
        detector_confidence=top_pred.score if applied else baseline_top.score,
        spatial_score=top_spatial if applied else baseline_spatial,
        final_score=top_final if applied else baseline_final,
        override_margin=min_override_margin, margin_met=margin_met, reranking_applied=applied, reason=reason,
    )
    return new_order, result


def _describe(constraints: SpatialConstraints) -> str:
    parts = [p for p in (constraints.vertical, constraints.horizontal) if p]
    if constraints.center:
        parts.append("center")
    return "+".join(parts) if parts else "spatial"


@dataclass
class SpatialRerankerV2:
    confidence_weight: float = DEFAULT_CONFIDENCE_WEIGHT
    spatial_weight: float = DEFAULT_SPATIAL_WEIGHT
    min_override_margin: float = DEFAULT_MIN_OVERRIDE_MARGIN
    ordinal_reranking_enabled: bool = False
    center_mode: str = DEFAULT_CENTER_MODE
    enable_candidate_filter: bool = True
    enable_subregion_suppression: bool = True
    enabled: bool = True

    def __call__(
        self,
        predictions: list[GroundingPrediction],
        expression: str,
        *,
        image_width: float,
        image_height: float,
    ) -> tuple[list[GroundingPrediction], RerankingResultV2]:
        return rerank_v2(
            predictions,
            expression,
            image_width=image_width,
            image_height=image_height,
            confidence_weight=self.confidence_weight,
            spatial_weight=self.spatial_weight,
            min_override_margin=self.min_override_margin,
            ordinal_reranking_enabled=self.ordinal_reranking_enabled,
            center_mode=self.center_mode,
            enable_candidate_filter=self.enable_candidate_filter,
            enable_subregion_suppression=self.enable_subregion_suppression,
            enabled=self.enabled,
        )
