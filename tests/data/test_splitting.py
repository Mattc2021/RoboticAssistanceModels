from data.splitting import (
    group_key_to_split,
    load_split_manifest,
    split_by_group,
    write_split_manifest,
)


def _sequence_frames(sequence_id: str, n: int) -> list[dict]:
    return [{"sequence_id": sequence_id, "frame_id": str(i)} for i in range(n)]


def test_frames_from_one_sequence_never_cross_splits():
    """The critical Day 5 rule: every frame belonging to one sequence must
    land in the same split -- never split by individual frame."""
    records = _sequence_frames("seq_a", 20) + _sequence_frames("seq_b", 20) + _sequence_frames("seq_c", 20)
    assignment = split_by_group(records, group_by="sequence_id")

    lookup = group_key_to_split(assignment)
    for sequence_id in ("seq_a", "seq_b", "seq_c"):
        frames = [r for r in records if r["sequence_id"] == sequence_id]
        splits_seen = {lookup[sequence_id] for _ in frames}
        assert len(splits_seen) == 1


def test_every_group_value_assigned_exactly_once():
    records = [{"sequence_id": f"seq_{i}"} for i in range(50)]
    assignment = split_by_group(records, group_by="sequence_id")
    all_assigned = [v for values in assignment.values() for v in values]
    assert sorted(all_assigned) == sorted(f"seq_{i}" for i in range(50))
    assert len(all_assigned) == len(set(all_assigned))


def test_split_is_deterministic_across_runs():
    records = [{"sequence_id": f"seq_{i}"} for i in range(50)]
    a = split_by_group(records, group_by="sequence_id")
    b = split_by_group(records, group_by="sequence_id")
    assert a == b


def test_different_salt_produces_different_split():
    records = [{"sequence_id": f"seq_{i}"} for i in range(50)]
    a = split_by_group(records, group_by="sequence_id", salt="")
    b = split_by_group(records, group_by="sequence_id", salt="other")
    assert a != b


def test_unsupported_group_key_raises():
    try:
        split_by_group([{"frame_id": "1"}], group_by="frame_id")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_ratios_must_sum_to_one():
    try:
        split_by_group([{"sequence_id": "a"}], group_by="sequence_id", ratios={"train": 0.5, "test": 0.2})
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_write_and_load_split_manifest_roundtrip(tmp_path):
    assignment = {"train": ["seq_a", "seq_b"], "validation": ["seq_c"], "test": []}
    path = tmp_path / "splits.yaml"
    write_split_manifest(path, assignment)
    loaded = load_split_manifest(path)
    assert loaded == assignment


def test_load_split_manifest_missing_file_returns_empty(tmp_path):
    assert load_split_manifest(tmp_path / "does_not_exist.yaml") == {}


def test_group_key_to_split_inverts_correctly():
    assignment = {"train": ["a", "b"], "test": ["c"]}
    lookup = group_key_to_split(assignment)
    assert lookup == {"a": "train", "b": "train", "c": "test"}
