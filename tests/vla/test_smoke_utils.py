"""Fast unit tests for src/vla/smoke_test.py's pure logic -- no dataset
download, no model load. The heavy end-to-end path is covered by
tests/vla/test_smoke_integration.py (marked vla_integration).
"""
import json

from vla.smoke_test import SmokeTestSummary, inspect_dataset, write_summary


class _FakeTensor:
    def __init__(self, shape, dtype="float32"):
        self.shape = shape
        self.dtype = dtype


class _FakeDataset:
    num_episodes = 5
    num_frames = 123

    def __getitem__(self, index):
        return {
            "observation.images.top": _FakeTensor((3, 480, 640)),
            "observation.state": _FakeTensor((6,)),
            "action": _FakeTensor((6,)),
            "task": "pick up the cube",
        }


def test_summary_ok_true_with_no_errors():
    summary = SmokeTestSummary()
    assert summary.ok is True


def test_summary_ok_false_with_errors():
    summary = SmokeTestSummary(errors=["dataset load failed: timeout"])
    assert summary.ok is False


def test_write_summary_produces_valid_json(tmp_path):
    summary = SmokeTestSummary(environment_pass=True, training_steps=100, final_loss=0.5)
    path = tmp_path / "summary.json"
    write_summary(summary, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["environment_pass"] is True
    assert loaded["training_steps"] == 100
    assert loaded["final_loss"] == 0.5


def test_inspect_dataset_extracts_keys_and_shapes():
    info = inspect_dataset(_FakeDataset())
    assert info["num_episodes"] == 5
    assert info["num_frames"] == 123
    assert "observation.images.top" in info["observation_keys"]
    assert "observation.state" in info["observation_keys"]
    assert info["action_key_present"] is True
    assert info["task_present"] is True
    assert info["sample_shapes"]["observation.state"]["shape"] == [6]
