import pytest
import yaml

from vla.recipe import DEFAULT_RECIPE_PATH, load_training_recipe


def _write_recipe(path, training_overrides=None, contract_config="configs/vla.physical_rover.yaml"):
    training = {
        "chunk_size": 10, "n_action_steps": 10, "learning_rate": 1e-4,
        "optimizer": "smolvla_preset", "mask_action_timestep_padding": True,
        "mask_padded_action_dims": True, "inference_num_steps": 10,
    }
    training.update(training_overrides or {})
    raw = {"contract_config": contract_config, "training": training}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_load_training_recipe_real_values(tmp_path):
    path = _write_recipe(tmp_path / "recipe.yaml")
    recipe = load_training_recipe(path)
    assert recipe.chunk_size == 10
    assert recipe.n_action_steps == 10
    assert recipe.learning_rate == 1e-4
    assert recipe.optimizer_preset == "smolvla"
    assert recipe.mask_padded_action_dims is True
    assert recipe.inference_num_steps == 10
    assert recipe.contract_config_path == "configs/vla.physical_rover.yaml"
    assert recipe.source_path == str(path)


def test_load_training_recipe_rejects_disabled_timestep_mask(tmp_path):
    path = _write_recipe(tmp_path / "recipe.yaml", {"mask_action_timestep_padding": False})
    with pytest.raises(ValueError, match="mask_action_timestep_padding"):
        load_training_recipe(path)


def test_load_training_recipe_rejects_unknown_optimizer_label(tmp_path):
    path = _write_recipe(tmp_path / "recipe.yaml", {"optimizer": "bogus"})
    with pytest.raises(ValueError, match="optimizer"):
        load_training_recipe(path)


def test_load_training_recipe_default_path_is_the_real_canonical_file():
    # The actual shipped recipe must itself load cleanly -- this is the config real training
    # runs/scripts/train_rover_vla.py's --recipe flag point at by default.
    recipe = load_training_recipe(DEFAULT_RECIPE_PATH)
    assert recipe.chunk_size == 10
    assert recipe.n_action_steps == 10
    assert recipe.learning_rate == 1e-4
    assert recipe.optimizer_preset == "smolvla"
    assert recipe.mask_padded_action_dims is True
    assert recipe.inference_num_steps == 10
