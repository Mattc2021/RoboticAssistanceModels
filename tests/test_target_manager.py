import numpy as np
import pytest

from grounding.base import GroundingModel, GroundingPrediction
from grounding.spatial_reranker_v2 import SpatialRerankerV2
from tracking.base_tracker import BoxXYXY, TargetTracker
from tracking.target_manager import TargetManager, TargetState, TrackingConfig

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def pred(bbox, score=0.8, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


class ScriptedModel(GroundingModel):
    """Returns one scripted response per call; the last response repeats
    once the script is exhausted."""

    def __init__(self, script: list[list[GroundingPrediction]]):
        self.script = script
        self.calls = 0

    def predict(self, image, text):
        idx = min(self.calls, len(self.script) - 1)
        self.calls += 1
        return self.script[idx]


class ScriptedTracker(TargetTracker):
    """update() replays a scripted sequence of (ok, bbox) results; falls
    back to "stay put at the last initialized box" once exhausted."""

    def __init__(self, update_script: list[tuple[bool, BoxXYXY | None]] | None = None):
        self._active = False
        self._script = update_script or []
        self._idx = 0
        self.init_calls: list[BoxXYXY] = []

    def initialize(self, frame, bbox_xyxy):
        self._active = True
        self.init_calls.append(bbox_xyxy)

    def update(self, frame):
        if self._idx < len(self._script):
            result = self._script[self._idx]
        else:
            result = (True, self.init_calls[-1] if self.init_calls else None)
        self._idx += 1
        return result

    def reset(self):
        self._active = False

    @property
    def active(self):
        return self._active


def make_manager(model, *, tracker_scripts=None, config=None):
    """tracker_scripts: one update-script per tracker the factory creates
    (i.e. one per acquisition/reacquisition), consumed in order."""
    scripts = list(tracker_scripts or [])
    created: list[ScriptedTracker] = []

    def factory():
        script = scripts.pop(0) if scripts else None
        tracker = ScriptedTracker(script)
        created.append(tracker)
        return tracker

    reranker = SpatialRerankerV2()  # real reranker: pure Python, deterministic, no GPU needed
    manager = TargetManager(model, reranker, factory, config or TrackingConfig())
    return manager, created


def test_no_prompt_yields_no_target_observation():
    manager, _ = make_manager(ScriptedModel([[]]))
    obs, step = manager.step(FRAME, now=0.0)
    assert obs.state == TargetState.NO_TARGET
    assert obs.bbox_xyxy is None
    assert step.dino_called is False


def test_initial_acquisition_success():
    box = (100.0, 100.0, 200.0, 200.0)
    model = ScriptedModel([[pred(box, score=0.9)]])
    manager, trackers = make_manager(model)
    manager.set_prompt("a widget")

    obs, step = manager.step(FRAME, now=0.0)

    assert obs.state == TargetState.TRACKING
    assert obs.bbox_xyxy == box
    assert obs.source == "grounding"
    assert obs.target_id == 1
    assert step.dino_called is True
    assert trackers[0].init_calls == [box]


def test_initial_acquisition_failure_stays_acquiring():
    model = ScriptedModel([[]])  # never finds anything
    manager, _ = make_manager(model)
    manager.set_prompt("a widget")

    obs, step = manager.step(FRAME, now=0.0)

    assert obs.state == TargetState.ACQUIRING
    assert obs.bbox_xyxy is None
    assert obs.tracking_active is False


def test_tracking_continues_without_dino_within_verification_interval():
    box = (100.0, 100.0, 200.0, 200.0)
    model = ScriptedModel([[pred(box)]])
    manager, _ = make_manager(model, config=TrackingConfig(semantic_verification_interval_ms=500.0))
    manager.set_prompt("a widget")

    manager.step(FRAME, now=0.0)  # acquisition (1 DINO call)
    obs, step = manager.step(FRAME, now=0.1)  # well within 500ms

    assert step.dino_called is False
    assert obs.source == "tracking"
    assert obs.state == TargetState.TRACKING
    assert model.calls == 1  # DINO was not called again


def test_verification_confirms_and_reseeds_tracker():
    box_a = (100.0, 100.0, 200.0, 200.0)
    box_b = (105.0, 100.0, 205.0, 200.0)  # high IoU with box_a
    model = ScriptedModel([[pred(box_a)], [pred(box_b)]])
    manager, trackers = make_manager(model, config=TrackingConfig(semantic_verification_interval_ms=500.0))
    manager.set_prompt("a widget")

    manager.step(FRAME, now=0.0)  # acquire box_a
    obs, step = manager.step(FRAME, now=0.6)  # past the interval -> verification

    assert step.dino_called is True
    assert step.semantic_verification is True
    assert obs.state == TargetState.TRACKING
    assert obs.bbox_xyxy == box_b
    assert obs.source == "grounding"
    # tracker got re-seeded with the fresh box
    assert trackers[0].init_calls == [box_a, box_b]


def test_verification_mismatch_falls_back_then_eventually_lost():
    box_a = (100.0, 100.0, 200.0, 200.0)
    box_far = (500.0, 400.0, 540.0, 440.0)  # no overlap with box_a
    model = ScriptedModel([[pred(box_a)], [pred(box_far)]])
    config = TrackingConfig(semantic_verification_interval_ms=100.0, max_failed_updates=2)
    manager, trackers = make_manager(model, config=config)
    manager.set_prompt("a widget")

    manager.step(FRAME, now=0.0)  # acquire
    obs1, step1 = manager.step(FRAME, now=0.2)  # verification #1: mismatch, falls back to tracker
    assert step1.semantic_verification is True
    assert obs1.state == TargetState.TRACKING  # 1 mismatch < max_failed_updates
    assert obs1.source == "tracking"

    obs2, step2 = manager.step(FRAME, now=0.4)  # verification #2: mismatch again -> LOST
    assert obs2.state == TargetState.LOST


def test_tracker_repeated_failure_leads_to_lost():
    box = (100.0, 100.0, 200.0, 200.0)
    model = ScriptedModel([[pred(box)]])
    # tracker fails every update; verification interval kept long so we're
    # only exercising the plain-tracking failure path.
    config = TrackingConfig(semantic_verification_interval_ms=10_000.0, max_failed_updates=3)
    manager, trackers = make_manager(
        model, tracker_scripts=[[(False, None), (False, None), (False, None)]], config=config
    )
    manager.set_prompt("a widget")

    manager.step(FRAME, now=0.0)  # acquire
    manager.step(FRAME, now=0.01)  # fail 1
    manager.step(FRAME, now=0.02)  # fail 2
    obs, step = manager.step(FRAME, now=0.03)  # fail 3 -> LOST
    assert obs.state == TargetState.LOST
    assert obs.tracking_success is False


def test_reacquisition_after_lost_keeps_same_target_id():
    box_a = (100.0, 100.0, 200.0, 200.0)
    box_reacquired = (110.0, 110.0, 210.0, 210.0)
    model = ScriptedModel([[pred(box_a)], [pred(box_reacquired)]])
    config = TrackingConfig(semantic_verification_interval_ms=10_000.0, max_failed_updates=1)
    manager, trackers = make_manager(model, tracker_scripts=[[(False, None)]], config=config)
    manager.set_prompt("a widget")

    manager.step(FRAME, now=0.0)  # acquire, target_id=1
    obs_lost, _ = manager.step(FRAME, now=0.01)  # tracker fails once -> LOST (max_failed_updates=1)
    assert obs_lost.state == TargetState.LOST
    first_target_id = obs_lost.target_id

    obs_reacquired, step = manager.step(FRAME, now=0.02)  # LOST -> REACQUIRING -> found
    assert obs_reacquired.state == TargetState.TRACKING
    assert obs_reacquired.source == "reacquisition"
    assert obs_reacquired.target_id == first_target_id  # same target_id preserved
    assert step.reacquisition_attempt is True
    assert step.reacquisition_success is True


def test_prompt_change_resets_tracker_and_increments_target_id():
    box = (100.0, 100.0, 200.0, 200.0)
    model = ScriptedModel([[pred(box)]])
    manager, trackers = make_manager(model)
    manager.set_prompt("a widget")
    manager.step(FRAME, now=0.0)
    assert manager.target_id == 1
    old_tracker = manager.tracker

    manager.set_prompt("a different widget")

    assert manager.target_id == 2
    assert manager.state == TargetState.ACQUIRING
    assert old_tracker.active is False  # reset() was called on the old tracker


def test_setting_same_prompt_twice_is_a_no_op():
    box = (100.0, 100.0, 200.0, 200.0)
    model = ScriptedModel([[pred(box)]])
    manager, _ = make_manager(model)
    manager.set_prompt("a widget")
    manager.step(FRAME, now=0.0)
    target_id_before = manager.target_id

    manager.set_prompt("a widget")  # same prompt again

    assert manager.target_id == target_id_before
    assert manager.state == TargetState.TRACKING  # not reset to ACQUIRING


def test_degenerate_tiny_bbox_from_tracker_counts_as_failure():
    box = (100.0, 100.0, 200.0, 200.0)
    tiny_box = (100.0, 100.0, 101.0, 101.0)  # 1x1px, below min_valid_box_size
    model = ScriptedModel([[pred(box)]])
    config = TrackingConfig(semantic_verification_interval_ms=10_000.0, max_failed_updates=5, min_valid_box_size=4.0)
    manager, _ = make_manager(model, tracker_scripts=[[(True, tiny_box)]], config=config)
    manager.set_prompt("a widget")

    manager.step(FRAME, now=0.0)  # acquire
    obs, step = manager.step(FRAME, now=0.01)  # tracker "succeeds" but bbox is degenerate

    assert obs.tracking_success is False
    assert obs.bbox_xyxy is None
