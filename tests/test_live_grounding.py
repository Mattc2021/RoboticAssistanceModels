import sys
from pathlib import Path

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from grounding.base import GroundingModel, GroundingPrediction
from grounding.spatial_reranker_v2 import SpatialRerankerV2
from tracking.base_tracker import BoxXYXY, TargetTracker
from tracking.target_manager import TargetManager, TrackingConfig

from live_grounding import TerminalController, frame_row, render_overlay, save_screenshot  # noqa: E402

FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def pred(bbox, score=0.8, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


class _ScriptedModel(GroundingModel):
    def __init__(self, response):
        self._response = response

    def predict(self, image, text):
        return self._response


class _StayPutTracker(TargetTracker):
    def __init__(self):
        self._box = None

    def initialize(self, frame, bbox_xyxy):
        self._box = bbox_xyxy

    def update(self, frame):
        return (True, self._box) if self._box else (False, None)

    def reset(self):
        self._box = None

    @property
    def active(self):
        return self._box is not None


def _make_manager_and_step(predictions, prompt="person on the right"):
    model = _ScriptedModel(predictions)
    reranker = SpatialRerankerV2()
    manager = TargetManager(model, reranker, _StayPutTracker, TrackingConfig())
    manager.set_prompt(prompt)
    obs, step = manager.step(FRAME, now=0.0)
    return manager, obs, step


# --- TerminalController._parse (unchanged behavior from Day 4) -------------


def test_parse_plain_text_is_a_new_prompt():
    cmd = TerminalController._parse("red backpack")
    assert cmd.kind == "prompt"
    assert cmd.text == "red backpack"


def test_parse_ok_and_fail_with_category():
    ok_cmd = TerminalController._parse("ok 2")
    assert ok_cmd.kind == "ok"
    assert ok_cmd.num_competing == 2

    fail_cmd = TerminalController._parse("fail wrong_instance")
    assert fail_cmd.kind == "fail"
    assert fail_cmd.category == "WRONG_INSTANCE"


def test_parse_empty_line_is_ignored():
    assert TerminalController._parse("") is None
    assert TerminalController._parse("   ") is None


# --- rendering / logging, driven by a real TargetManager step --------------


def test_render_overlay_with_active_target_does_not_crash():
    predictions = [pred((900.0, 250.0, 1150.0, 620.0), score=0.72)]
    manager, obs, step = _make_manager_and_step(predictions)
    assert obs.bbox_xyxy is not None  # sanity: acquisition actually worked

    annotated = render_overlay(FRAME, obs, step, manager, debug=False, fps=7.1)
    assert annotated.shape == FRAME.shape


def test_render_overlay_debug_mode_does_not_crash():
    predictions = [
        pred((100.0, 200.0, 300.0, 600.0), score=0.55),
        pred((900.0, 250.0, 1150.0, 620.0), score=0.72),
    ]
    manager, obs, step = _make_manager_and_step(predictions)
    annotated = render_overlay(FRAME, obs, step, manager, debug=True, fps=7.1)
    assert annotated.shape == FRAME.shape


def test_render_overlay_handles_no_target():
    manager, obs, step = _make_manager_and_step([])  # no detections -> ACQUIRING, no bbox
    assert obs.bbox_xyxy is None
    annotated = render_overlay(FRAME, obs, step, manager, debug=False, fps=7.1)
    assert annotated.shape == FRAME.shape


def test_frame_row_shape_matches_a_visible_target():
    predictions = [pred((900.0, 250.0, 1150.0, 620.0), score=0.72)]
    manager, obs, step = _make_manager_and_step(predictions)
    row = frame_row(obs, step, frame_id=1, session_id="test_session")

    assert row["target_visible"] is True
    assert row["bbox_center_x"] == (900.0 + 1150.0) / 2.0
    assert row["target_state"] == "TRACKING"
    assert row["dino_called"] is True


def test_frame_row_handles_missing_target():
    manager, obs, step = _make_manager_and_step([])
    row = frame_row(obs, step, frame_id=1, session_id="test_session")

    assert row["target_visible"] is False
    assert row["bbox_center_x"] is None
    assert row["target_state"] == "ACQUIRING"


def test_save_screenshot_writes_expected_files(tmp_path):
    predictions = [pred((900.0, 250.0, 1150.0, 620.0), score=0.72)]
    manager, obs, step = _make_manager_and_step(predictions)
    annotated = render_overlay(FRAME, obs, step, manager, debug=False, fps=7.1)

    shot_dir = save_screenshot(FRAME, annotated, obs, manager, tmp_path)

    assert (shot_dir / "raw.jpg").is_file()
    assert (shot_dir / "annotated.jpg").is_file()
    assert (shot_dir / "info.json").is_file()

    import json

    payload = json.loads((shot_dir / "info.json").read_text())
    assert payload["prompt"] == "person on the right"
    assert payload["selected_target"]["bbox_xyxy"] == [900.0, 250.0, 1150.0, 620.0]
