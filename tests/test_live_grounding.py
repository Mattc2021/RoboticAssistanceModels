import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from grounding.base import GroundingPrediction
from grounding.spatial_reranker_v2 import rerank_v2

from live_grounding import InferenceOutput, TerminalController, render_overlay, save_screenshot  # noqa: E402


def test_parse_plain_text_is_a_new_prompt():
    cmd = TerminalController._parse("red backpack")
    assert cmd.kind == "prompt"
    assert cmd.text == "red backpack"


def test_parse_ok_without_count():
    cmd = TerminalController._parse("ok")
    assert cmd.kind == "ok"
    assert cmd.num_competing is None


def test_parse_ok_with_count():
    cmd = TerminalController._parse("ok 3")
    assert cmd.kind == "ok"
    assert cmd.num_competing == 3


def test_parse_fail_with_category():
    cmd = TerminalController._parse("fail wrong_instance")
    assert cmd.kind == "fail"
    assert cmd.category == "WRONG_INSTANCE"
    assert cmd.num_competing is None


def test_parse_fail_with_category_and_count():
    cmd = TerminalController._parse("fail spatial_failure 4")
    assert cmd.kind == "fail"
    assert cmd.category == "SPATIAL_FAILURE"
    assert cmd.num_competing == 4


def test_parse_fail_unknown_category_defaults_to_other():
    cmd = TerminalController._parse("fail some_nonsense_category")
    assert cmd.kind == "fail"
    assert cmd.category == "OTHER"


def test_parse_quit_and_help():
    assert TerminalController._parse("quit").kind == "quit"
    assert TerminalController._parse("exit").kind == "quit"
    assert TerminalController._parse("help").kind == "help"


def test_parse_empty_line_is_ignored():
    assert TerminalController._parse("") is None
    assert TerminalController._parse("   ") is None


def _fake_output(prompt="person on the right", num_candidates=2) -> InferenceOutput:
    predictions = [
        GroundingPrediction(bbox_xyxy=(100.0, 200.0, 300.0, 600.0), score=0.55, label="person"),
        GroundingPrediction(bbox_xyxy=(900.0, 250.0, 1150.0, 620.0), score=0.72, label="person"),
    ][:num_candidates]
    reranked, rr = rerank_v2(predictions, prompt, image_width=1280.0, image_height=720.0)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    return InferenceOutput(
        frame=frame, prompt=prompt, predictions=predictions, reranked=reranked, reranking_result=rr,
        dino_latency_ms=139.0, reranker_latency_ms=0.09, total_latency_ms=139.09, capture_latency_ms=2.0,
    )


def test_render_overlay_normal_mode_does_not_crash_and_returns_same_shape():
    output = _fake_output()
    annotated = render_overlay(output, debug=False, fps=7.1)
    assert annotated.shape == output.frame.shape


def test_render_overlay_debug_mode_does_not_crash():
    output = _fake_output()
    annotated = render_overlay(output, debug=True, fps=7.1)
    assert annotated.shape == output.frame.shape


def test_render_overlay_handles_zero_candidates():
    output = _fake_output(num_candidates=0)
    annotated = render_overlay(output, debug=False, fps=7.1)
    assert annotated.shape == output.frame.shape


def test_save_screenshot_writes_expected_files(tmp_path):
    output = _fake_output()
    annotated = render_overlay(output, debug=False, fps=7.1)
    shot_dir = save_screenshot(output, annotated, tmp_path)

    assert (shot_dir / "raw.jpg").is_file()
    assert (shot_dir / "annotated.jpg").is_file()
    assert (shot_dir / "info.json").is_file()

    import json

    payload = json.loads((shot_dir / "info.json").read_text())
    assert payload["prompt"] == "person on the right"
    assert len(payload["detections"]) == 2
    assert payload["selected_target"]["label"] == "person"
