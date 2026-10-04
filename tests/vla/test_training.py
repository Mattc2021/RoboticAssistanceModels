import json

import pytest
import yaml

from vla.training import episode_ids_for_split, episode_indices_for_split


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
