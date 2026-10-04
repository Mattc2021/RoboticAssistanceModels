"""End-to-end test of the Task 3 pipeline: generate -> split -> summarize,
at a small scale, run as the real CLIs (main() with a patched argv) rather
than calling internal functions directly, so this exercises exactly what a
person running these scripts would run.
"""
import importlib.util
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_script_main(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_generate_split_summarize_pipeline(tmp_path, monkeypatch):
    generate_main = _load_script_main("generate_vla_demonstrations")
    split_main = _load_script_main("create_vla_splits")
    summarize_main = _load_script_main("summarize_vla_dataset")

    episodes_dir = tmp_path / "episodes"
    splits_path = tmp_path / "splits.yaml"

    monkeypatch.setattr(sys, "argv", [
        "generate_vla_demonstrations.py", "--count", "8", "--seed", "123", "--output", str(episodes_dir),
    ])
    assert generate_main() == 0

    episode_dirs = sorted(p.parent for p in episodes_dir.glob("*/metadata.yaml"))
    assert len(episode_dirs) == 8

    monkeypatch.setattr(sys, "argv", [
        "create_vla_splits.py", "--episodes-dir", str(episodes_dir), "--output", str(splits_path),
    ])
    assert split_main() == 0
    assert splits_path.is_file()

    monkeypatch.setattr(sys, "argv", [
        "summarize_vla_dataset.py", "--episodes-dir", str(episodes_dir), "--splits", str(splits_path),
    ])
    assert summarize_main() == 0


def test_generate_refuses_to_overwrite_without_flag(tmp_path, monkeypatch):
    generate_main = _load_script_main("generate_vla_demonstrations")
    episodes_dir = tmp_path / "episodes"

    monkeypatch.setattr(sys, "argv", [
        "generate_vla_demonstrations.py", "--count", "3", "--output", str(episodes_dir),
    ])
    assert generate_main() == 0

    monkeypatch.setattr(sys, "argv", [
        "generate_vla_demonstrations.py", "--count", "3", "--output", str(episodes_dir),
    ])
    assert generate_main() == 1


def test_splits_have_no_leakage_at_small_scale(tmp_path, monkeypatch):
    generate_main = _load_script_main("generate_vla_demonstrations")
    split_main = _load_script_main("create_vla_splits")

    episodes_dir = tmp_path / "episodes"
    splits_path = tmp_path / "splits.yaml"

    monkeypatch.setattr(sys, "argv", [
        "generate_vla_demonstrations.py", "--count", "20", "--seed", "7", "--output", str(episodes_dir),
    ])
    assert generate_main() == 0

    monkeypatch.setattr(sys, "argv", [
        "create_vla_splits.py", "--episodes-dir", str(episodes_dir), "--output", str(splits_path),
    ])
    assert split_main() == 0

    import yaml
    manifest = yaml.safe_load(splits_path.read_text(encoding="utf-8"))
    all_ids = [eid for ids in manifest.values() for eid in ids]
    assert len(all_ids) == len(set(all_ids)) == 20
