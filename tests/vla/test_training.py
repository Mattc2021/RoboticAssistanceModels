import json

import pytest
import yaml

from vla.training import episode_ids_for_split, episode_indices_for_split, validate_training_dataset_metadata


def _write_splits(path, manifest):
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")


def _write_provenance(dataset_root, mapping):
    dataset_root.mkdir(parents=True, exist_ok=True)
    (dataset_root / "rover_provenance.json").write_text(json.dumps(mapping), encoding="utf-8")


def test_episode_ids_for_split(tmp_path):
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a", "b"], "validation": ["c"], "test": ["d"]})
    assert episode_ids_for_split(splits_path, "train") == ["a", "b"]
    assert episode_ids_for_split(splits_path, "test") == ["d"]


def test_episode_ids_for_split_unknown_split_raises(tmp_path):
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a"]})
    with pytest.raises(ValueError, match="not found"):
        episode_ids_for_split(splits_path, "validation")


def test_episode_indices_for_split_maps_via_provenance(tmp_path):
    dataset_root = tmp_path / "ds"
    _write_provenance(dataset_root, {
        "0": {"episode_id": "a"}, "1": {"episode_id": "b"}, "2": {"episode_id": "c"},
    })
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a", "c"], "validation": ["b"]})

    assert episode_indices_for_split(dataset_root, splits_path, "train") == [0, 2]
    assert episode_indices_for_split(dataset_root, splits_path, "validation") == [1]


def test_episode_indices_for_split_missing_episode_raises(tmp_path):
    dataset_root = tmp_path / "ds"
    _write_provenance(dataset_root, {"0": {"episode_id": "a"}})
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a", "does_not_exist"]})

    with pytest.raises(ValueError, match="not present in the dataset"):
        episode_indices_for_split(dataset_root, splits_path, "train")

def test_validate_training_dataset_metadata_accepts_schema2():
    schema, fields = validate_training_dataset_metadata({
        "schema_version": "2.0",
        "action_fields": ["left_wheel_velocity_mps", "right_wheel_velocity_mps"],
    })
    assert schema == "2.0"
    assert fields == ("left_wheel_velocity_mps", "right_wheel_velocity_mps")


def test_validate_training_dataset_metadata_accepts_schema3_physical():
    """Schema 3.0's action is reused verbatim from schema 1.0
    (linear_velocity_mps/angular_velocity_radps) -- training mechanics
    accept it with zero schema-3.0-specific code, exactly as schema 1.0/2.0
    already worked."""
    schema, fields = validate_training_dataset_metadata({
        "schema_version": "3.0",
        "action_fields": ["linear_velocity_mps", "angular_velocity_radps"],
    })
    assert schema == "3.0"
    assert fields == ("linear_velocity_mps", "angular_velocity_radps")


def test_validate_training_dataset_metadata_rejects_schema_action_mismatch():
    with pytest.raises(ValueError, match="do not match schema"):
        validate_training_dataset_metadata({
            "schema_version": "2.0",
            "action_fields": ["linear_velocity_mps", "angular_velocity_radps"],
        })


def test_validate_training_dataset_metadata_rejects_unknown_schema():
    with pytest.raises(ValueError, match="unsupported dataset schema_version"):
        validate_training_dataset_metadata({
            "schema_version": "999",
            "action_fields": ["x", "y"],
        })
