from pathlib import Path

import pytest

from rondo import config

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("stage,steps,offset,weight,progress,stagnation,compactions", [
    (1, 30, 0, 1.0, "final", None, 2),
    (2, 20, 30, 1.0, "final", 20, 0),
    (3, 82, 50, 0.0, "peak", 20, 0),
])
def test_neso_stage_configs_load_and_differ_only_by_stage(
    tmp_path, stage, steps, offset, weight, progress, stagnation, compactions
):
    source = (ROOT / f"examples/neso/stage{stage}/config.yaml").read_text()
    directory = tmp_path / f"stage{stage}"
    directory.mkdir()
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = directory / "config.yaml"
    path.write_text(source)
    cfg = config.load(path)

    assert (cfg.steps, cfg.step_offset) == (steps, offset)
    assert cfg.display_name == f"neso-stage-{stage}" and cfg.description
    assert cfg.turn_advantage_weight == weight
    assert cfg.trajectory_progress == progress
    assert cfg.progress_stagnation_limit == stagnation
    assert cfg.max_compactions == compactions
    assert cfg.lora_rank == 128 and cfg.optimization_batch_size == 128
    assert cfg.loss_fn == "ppo" and cfg.loss_fn_config == {
        "clip_low_threshold": 0.8, "clip_high_threshold": 1.28,
    }
    assert (cfg.adam_beta1, cfg.adam_beta2, cfg.adam_weight_decay) == (0.9, 0.98, 0.0)
    assert cfg.reasoning_effort == "medium" and cfg.reasoning_budget == 8192
    if stage > 1:
        assert cfg.init_from.startswith("trio://") and cfg.curriculum_from
    else:
        assert cfg.init_from is None and cfg.curriculum_from is None


def test_curriculum_from_is_not_used_during_resume(tmp_path):
    source = (ROOT / "examples/neso/stage1/config.yaml").read_text()
    source = source.replace("curriculum_from: null", "curriculum_from: runs/stage-1")
    source = source.replace("resume: null", "resume: runs/stage-2")
    directory = tmp_path / "stage1"
    directory.mkdir()
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = directory / "config.yaml"
    path.write_text(source)
    with pytest.raises(ValueError, match="resume restores its own curriculum"):
        config.load(path)
