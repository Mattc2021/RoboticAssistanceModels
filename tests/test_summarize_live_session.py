import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from summarize_live_session import is_spatial_command, summarize  # noqa: E402


def row(prompt, outcome, *, num_candidates="1", failure_type="", num_competing="", total_latency_ms="140.0"):
    return {
        "prompt": prompt,
        "outcome": outcome,
        "num_candidates": num_candidates,
        "failure_type": failure_type,
        "num_competing_objects": num_competing,
        "total_latency_ms": total_latency_ms,
    }


def test_is_spatial_command():
    assert is_spatial_command("person on the left") is True
    assert is_spatial_command("red backpack") is False


def test_summarize_success_rate():
    rows = [row("a", "SUCCESS"), row("b", "SUCCESS"), row("c", "FAILURE", failure_type="OTHER")]
    metrics = summarize(rows)
    assert metrics["number_commands"] == 3
    assert metrics["live_target_selection_success_rate"] == pytest.approx(2 / 3)
    assert metrics["num_successes"] == 2
    assert metrics["num_failures"] == 1


def test_summarize_single_vs_multi_instance():
    rows = [
        row("a", "SUCCESS", num_competing="0"),
        row("b", "SUCCESS", num_competing="1"),
        row("c", "FAILURE", failure_type="WRONG_INSTANCE", num_competing="3"),
    ]
    metrics = summarize(rows)
    assert metrics["num_single_object_commands"] == 2
    assert metrics["num_multi_instance_commands"] == 1
    assert metrics["single_object_success_rate"] == 1.0
    assert metrics["multi_instance_success_rate"] == 0.0


def test_summarize_failed_detection_and_wrong_instance_rate():
    rows = [
        row("a", "FAILURE", num_candidates="0", failure_type="NO_DETECTION"),
        row("b", "FAILURE", num_candidates="2", failure_type="WRONG_INSTANCE"),
        row("c", "SUCCESS", num_candidates="1"),
    ]
    metrics = summarize(rows)
    assert metrics["failed_detection_rate"] == pytest.approx(1 / 3)
    assert metrics["wrong_instance_rate"] == pytest.approx(1 / 2)  # of the 2 failures
    assert metrics["failure_breakdown"] == {"NO_DETECTION": 1, "WRONG_INSTANCE": 1}


def test_summarize_latency_percentiles():
    rows = [row("a", "SUCCESS", total_latency_ms=str(v)) for v in [100.0, 150.0, 200.0]]
    metrics = summarize(rows)
    assert metrics["median_latency_ms"] == pytest.approx(150.0)
    assert metrics["effective_fps"] == pytest.approx(1000.0 / 150.0)


def test_summarize_spatial_command_subset():
    rows = [
        row("left person", "SUCCESS"),
        row("red hat", "FAILURE", failure_type="ATTRIBUTE_FAILURE"),
    ]
    metrics = summarize(rows)
    assert metrics["num_spatial_commands"] == 1
    assert metrics["spatial_command_success_rate"] == 1.0
