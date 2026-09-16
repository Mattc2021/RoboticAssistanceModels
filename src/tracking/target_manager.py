"""Target acquisition/tracking/verification/reacquisition state machine.

Purely perception-side (per spec: not tied to navigation). Orchestrates a
GroundingModel + reranker (the Day 3.75 semantic pipeline, called exactly
as-is -- no reimplementation) and a TargetTracker (high-frequency, cheap)
so semantic (Grounding DINO) inference only has to run on acquisition,
periodic verification, and reacquisition -- not every frame.

    NO_TARGET --(prompt set)--> ACQUIRING --(DINO hit)--> TRACKING
    TRACKING --(verification interval elapsed)--> VERIFYING
    VERIFYING --(candidate consistent with tracked box)--> TRACKING
    VERIFYING --(no consistent candidate, or tracker also fails)--> LOST
    TRACKING --(tracker fails repeatedly / bbox invalid)--> LOST
    LOST --> REACQUIRING --(DINO hit)--> TRACKING
    (any state) --(prompt changes)--> ACQUIRING, with a new target_id
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from evaluation.grounding_metrics import iou_xyxy
from grounding.base import GroundingModel
from tracking.base_tracker import BoxXYXY, TargetTracker
from tracking.metrics import is_identity_switch, normalized_center_jitter

TrackerFactory = Callable[[], TargetTracker]


class TargetState(str, Enum):
    NO_TARGET = "NO_TARGET"
    ACQUIRING = "ACQUIRING"
    TRACKING = "TRACKING"
    VERIFYING = "VERIFYING"
    LOST = "LOST"
    REACQUIRING = "REACQUIRING"


@dataclass(frozen=True)
class TrackingConfig:
    enabled: bool = True
    semantic_verification_interval_ms: float = 500.0
    max_failed_updates: int = 3
    verification_iou_threshold: float = 0.3
    min_valid_box_size: float = 4.0  # pixels; guards against a degenerate/collapsed box


@dataclass(frozen=True)
class TargetObservation:
    """The perception/navigation contract. Depth/position fields are
    reserved for a future RGB-D stage and are always None today."""

    timestamp: float
    prompt: str | None
    bbox_xyxy: BoxXYXY | None
    source: str  # "grounding" | "tracking" | "reacquisition" | "none"
    detector_confidence: float | None
    reranker_score: float | None
    tracking_active: bool
    tracking_success: bool
    target_id: int
    frame_width: int
    frame_height: int
    state: TargetState
    depth_m: float | None = None
    position_camera_xyz: tuple[float, float, float] | None = None
    position_robot_xyz: tuple[float, float, float] | None = None
    position_map_xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class StepInfo:
    """Per-frame diagnostics for logging, kept separate from
    TargetObservation so that contract stays a clean, stable interface."""

    dino_called: bool
    dino_latency_ms: float
    tracker_latency_ms: float
    semantic_verification: bool
    reacquisition_attempt: bool
    reacquisition_success: bool
    bbox_jitter: float | None
    identity_switch: bool


def _is_bbox_valid(bbox: BoxXYXY | None, width: int, height: int, min_size: float) -> bool:
    if bbox is None:
        return False
    x1, y1, x2, y2 = bbox
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return False
    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        return False  # entirely outside the frame
    return True


class TargetManager:
    def __init__(
        self,
        model: GroundingModel,
        reranker,
        tracker_factory: TrackerFactory,
        config: TrackingConfig | None = None,
    ) -> None:
        self.model = model
        self.reranker = reranker
        self.tracker_factory = tracker_factory
        self.config = config or TrackingConfig()

        self.state = TargetState.NO_TARGET
        self.tracker: TargetTracker | None = None
        self.prompt: str | None = None
        self.target_id = 0

        self._last_dino_time = 0.0
        self._consecutive_tracker_failures = 0
        self._consecutive_verification_mismatches = 0
        self._last_bbox: BoxXYXY | None = None

        # Exposed for callers that want to render/log raw candidates (e.g. a
        # debug overlay) -- last (confidence-ranked) candidates and the
        # RerankingResult from whichever DINO call most recently ran.
        self.last_candidates: list = []
        self.last_reranking_result = None

    def set_prompt(self, prompt: str) -> None:
        """A new prompt always starts a fresh target: no information from
        the old one carries over, per spec."""
        if prompt == self.prompt:
            return
        self.prompt = prompt
        self.state = TargetState.ACQUIRING
        self.target_id += 1
        if self.tracker is not None:
            self.tracker.reset()
        self.tracker = None
        self._last_bbox = None
        self._consecutive_tracker_failures = 0
        self._consecutive_verification_mismatches = 0

    def step(self, frame: np.ndarray, *, now: float | None = None) -> tuple[TargetObservation, StepInfo]:
        now = now if now is not None else time.time()
        height, width = frame.shape[:2]

        if self.prompt is None:
            return self._observation(now, width, height, bbox=None, source="none", active=False, success=False), StepInfo(
                dino_called=False, dino_latency_ms=0.0, tracker_latency_ms=0.0, semantic_verification=False,
                reacquisition_attempt=False, reacquisition_success=False, bbox_jitter=None, identity_switch=False,
            )

        if self.state in (TargetState.NO_TARGET, TargetState.ACQUIRING):
            return self._run_semantic(frame, now, width, height, source="grounding", is_reacquisition=False)

        if self.state == TargetState.LOST:
            self.state = TargetState.REACQUIRING

        if self.state == TargetState.REACQUIRING:
            return self._run_semantic(frame, now, width, height, source="reacquisition", is_reacquisition=True)

        if self.state == TargetState.TRACKING:
            elapsed_ms = (now - self._last_dino_time) * 1000.0
            if elapsed_ms >= self.config.semantic_verification_interval_ms:
                return self._run_verification(frame, now, width, height)
            return self._run_tracking(frame, now, width, height)

        if self.state == TargetState.VERIFYING:
            return self._run_verification(frame, now, width, height)

        return self._observation(now, width, height, bbox=None, source="none", active=False, success=False), StepInfo(
            dino_called=False, dino_latency_ms=0.0, tracker_latency_ms=0.0, semantic_verification=False,
            reacquisition_attempt=False, reacquisition_success=False, bbox_jitter=None, identity_switch=False,
        )

    def _predict(self, frame: np.ndarray, width: int, height: int):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        raw_predictions = self.model.predict(image, self.prompt)
        dino_latency_ms = (time.perf_counter() - t0) * 1000.0
        reranked, reranking_result = self.reranker(
            raw_predictions, self.prompt, image_width=width, image_height=height
        )
        self.last_candidates = reranked
        self.last_reranking_result = reranking_result
        return reranked, reranking_result, dino_latency_ms

    def _run_semantic(self, frame, now, width, height, *, source: str, is_reacquisition: bool):
        reranked, reranking_result, dino_latency_ms = self._predict(frame, width, height)
        self._last_dino_time = now

        if not reranked:
            self.state = TargetState.REACQUIRING if is_reacquisition else TargetState.ACQUIRING
            observation = self._observation(now, width, height, bbox=None, source=source, active=False, success=False)
            step = StepInfo(
                dino_called=True, dino_latency_ms=dino_latency_ms, tracker_latency_ms=0.0,
                semantic_verification=False, reacquisition_attempt=is_reacquisition, reacquisition_success=False,
                bbox_jitter=None, identity_switch=False,
            )
            return observation, step

        top = reranked[0]
        self.tracker = self.tracker_factory()
        self.tracker.initialize(frame, top.bbox_xyxy)
        self.state = TargetState.TRACKING

        jitter = normalized_center_jitter(self._last_bbox, top.bbox_xyxy, image_width=width, image_height=height)
        switch = is_identity_switch(self._last_bbox, top.bbox_xyxy, image_width=width, image_height=height)
        self._last_bbox = top.bbox_xyxy
        self._consecutive_tracker_failures = 0
        self._consecutive_verification_mismatches = 0

        observation = self._observation(
            now, width, height, bbox=top.bbox_xyxy, source=source, active=True, success=True,
            detector_confidence=top.score,
            reranker_score=reranking_result.final_score if reranking_result else None,
        )
        step = StepInfo(
            dino_called=True, dino_latency_ms=dino_latency_ms, tracker_latency_ms=0.0,
            semantic_verification=False, reacquisition_attempt=is_reacquisition, reacquisition_success=is_reacquisition,
            bbox_jitter=jitter, identity_switch=switch,
        )
        return observation, step

    def _run_tracking(self, frame, now, width, height):
        t0 = time.perf_counter()
        ok, bbox = self.tracker.update(frame)
        tracker_latency_ms = (time.perf_counter() - t0) * 1000.0
        valid = ok and _is_bbox_valid(bbox, width, height, self.config.min_valid_box_size)

        if valid:
            self._consecutive_tracker_failures = 0
            jitter = normalized_center_jitter(self._last_bbox, bbox, image_width=width, image_height=height)
            self._last_bbox = bbox
            observation = self._observation(now, width, height, bbox=bbox, source="tracking", active=True, success=True)
            step = StepInfo(
                dino_called=False, dino_latency_ms=0.0, tracker_latency_ms=tracker_latency_ms,
                semantic_verification=False, reacquisition_attempt=False, reacquisition_success=False,
                bbox_jitter=jitter, identity_switch=False,
            )
            return observation, step

        self._consecutive_tracker_failures += 1
        if self._consecutive_tracker_failures >= self.config.max_failed_updates:
            self.state = TargetState.LOST
        observation = self._observation(now, width, height, bbox=None, source="tracking", active=True, success=False)
        step = StepInfo(
            dino_called=False, dino_latency_ms=0.0, tracker_latency_ms=tracker_latency_ms,
            semantic_verification=False, reacquisition_attempt=False, reacquisition_success=False,
            bbox_jitter=None, identity_switch=False,
        )
        return observation, step

    def _run_verification(self, frame, now, width, height):
        reranked, reranking_result, dino_latency_ms = self._predict(frame, width, height)
        self._last_dino_time = now

        best_match, best_iou = None, 0.0
        if self._last_bbox is not None:
            for pred in reranked:
                overlap = iou_xyxy(self._last_bbox, pred.bbox_xyxy)
                if overlap > best_iou:
                    best_iou, best_match = overlap, pred

        if best_match is not None and best_iou >= self.config.verification_iou_threshold:
            # Confirmed -- re-seed the tracker with the fresh, more accurate
            # box to correct any drift accumulated since the last check.
            self.tracker.initialize(frame, best_match.bbox_xyxy)
            jitter = normalized_center_jitter(self._last_bbox, best_match.bbox_xyxy, image_width=width, image_height=height)
            self._last_bbox = best_match.bbox_xyxy
            self._consecutive_verification_mismatches = 0
            self.state = TargetState.TRACKING
            observation = self._observation(
                now, width, height, bbox=best_match.bbox_xyxy, source="grounding", active=True, success=True,
                detector_confidence=best_match.score,
                reranker_score=reranking_result.final_score if reranking_result else None,
            )
            step = StepInfo(
                dino_called=True, dino_latency_ms=dino_latency_ms, tracker_latency_ms=0.0,
                semantic_verification=True, reacquisition_attempt=False, reacquisition_success=False,
                bbox_jitter=jitter, identity_switch=False,
            )
            return observation, step

        # No DINO candidate consistent with where we think the target is.
        # Don't discard a plausible track over one bad semantic read --
        # fall back to the tracker's own estimate, but count the mismatch
        # toward the lost-target threshold (spec: "semantic verification
        # repeatedly fails" is an explicit lost-target condition).
        self._consecutive_verification_mismatches += 1
        t0 = time.perf_counter()
        ok, bbox = self.tracker.update(frame)
        tracker_latency_ms = (time.perf_counter() - t0) * 1000.0
        tracking_ok = ok and _is_bbox_valid(bbox, width, height, self.config.min_valid_box_size)

        jitter = None
        if tracking_ok:
            jitter = normalized_center_jitter(self._last_bbox, bbox, image_width=width, image_height=height)
            self._last_bbox = bbox

        if self._consecutive_verification_mismatches >= self.config.max_failed_updates or not tracking_ok:
            self.state = TargetState.LOST
        else:
            self.state = TargetState.TRACKING

        observation = self._observation(
            now, width, height, bbox=bbox if tracking_ok else None, source="tracking",
            active=True, success=tracking_ok,
        )
        step = StepInfo(
            dino_called=True, dino_latency_ms=dino_latency_ms, tracker_latency_ms=tracker_latency_ms,
            semantic_verification=True, reacquisition_attempt=False, reacquisition_success=False,
            bbox_jitter=jitter, identity_switch=False,
        )
        return observation, step

    def _observation(
        self, now, width, height, *, bbox, source, active, success,
        detector_confidence=None, reranker_score=None,
    ) -> TargetObservation:
        return TargetObservation(
            timestamp=now, prompt=self.prompt, bbox_xyxy=bbox, source=source,
            detector_confidence=detector_confidence, reranker_score=reranker_score,
            tracking_active=active, tracking_success=success, target_id=self.target_id,
            frame_width=width, frame_height=height, state=self.state,
        )
