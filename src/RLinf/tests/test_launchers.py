"""Exercise the release entry points without GPU workers or provider calls."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run import ROOT, main
from utils.benchmarks import LIBERO, ROBOTWIN, METAWORLD


@pytest.mark.parametrize("stage", ["prepare", "finetune", "inference"])
@pytest.mark.parametrize(
    "options,config,platform",
    [
        *[ (["libero", "--suite", k], v, "LIBERO") for k, v in LIBERO.items() ],
        *[ (["robotwin", "--task", k], v, "ALOHA") for k, v in ROBOTWIN.items() ],
        (["metaworld"], METAWORLD, "LIBERO"),
    ],
)
def test_entrypoint(stage, options, config, platform, monkeypatch, capsys):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setenv("VLM_API_KEY", "offline-test-only")
    assert main([stage, *options, "--dry-run"]) == 0
    cmd = shlex.split(capsys.readouterr().out)
    assert config in cmd and platform in cmd
    assert (ROOT / "src/RLinf/examples/embodiment/config" / (config + ".yaml")).is_file()
    assert "offline-test-only" not in cmd
    if stage == "prepare":
        assert "scripts/vlm_eval/run_initial_rubric_generation.py" in cmd
    elif stage == "finetune":
        assert cmd[1].endswith("/run_embodiment.sh")
    else:
        assert cmd[1].endswith("/eval_embodiment.sh")
        assert "algorithm.use_rubrics_reward=false" in cmd


@pytest.mark.parametrize("argv", [["robotwin"], ["metaworld", "--suite", "goal"],
                                  ["libero", "--task", "move_can_pot"]])
def test_invalid_task_combination(argv):
    with pytest.raises(SystemExit, match="2"):
        main(["finetune", *argv, "--dry-run"])


def test_train_shell_forwards_hydra_overrides_and_exit_code(tmp_path, monkeypatch):
    # Exercise the actual shell launcher without starting RLinf.
    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" "$MODEL_PATH" "$ROBOTWIN_PATH"\nexit 17\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("RUBRICS_RESULTS_DIR", str(tmp_path))
    monkeypatch.delenv("RESUME_DIR", raising=False)
    monkeypatch.delenv("ROBOTWIN_PATH", raising=False)
    overrides = ["rubrics.direct_vlm=true", "rubrics.evolving.enabled=false"]
    assert main(["finetune", "libero", "--model-path", "/test policy", "--", *overrides]) == 17
    text = next(tmp_path.rglob("run_embodiment.log")).read_text().splitlines()
    assert text[-4:] == [*overrides, "/test policy", str(ROOT / "src/RoboTwin")]


def test_import_compatibility():
    from model import rubrics, vlm_scorer, evolver
    from utils import video_utils
    from vlm_eval import rubrics as old_rubrics, video_utils as old_video
    from rlinf.algorithms.rewards.rubrics import RubricsEvolver, VLMScorer

    assert old_rubrics is rubrics and old_video is video_utils
    assert RubricsEvolver is evolver.RubricsEvolver
    assert VLMScorer is vlm_scorer.VLMScorer


def test_task_outputs_follow_the_benchmark_config():
    from vlm_eval.generate_evolved_rubrics import _default_output_path

    for key, relative in [
        ("metaworld_reach", "metaworld/metaworld_reach_evolved.json"),
        ("libero_object_task_0", "libero_object_task_0_evolved.json"),
        ("robotwin_move_can_pot", "robotwin_move_can_pot_evolved.json"),
    ]:
        assert Path(_default_output_path(None, None, key)) == ROOT / "rubrics_configs/evolving" / relative


@pytest.mark.parametrize("stage", ["prepare", "finetune", "inference"])
def test_cli_resolves_from_another_directory(stage, tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run.py"), stage, "metaworld", "--dry-run"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    argv = shlex.split(result.stdout)
    assert (ROOT / argv[1]).is_file()
    assert METAWORLD in argv


def test_local_benchmark_paths():
    from rlinf.utils.libero_collision import default_libero_task_objects_dir
    from vlm_eval import collect_initial_rollouts as collect
    from vlm_eval import generate_evolved_rubrics as gen

    assert len(list(default_libero_task_objects_dir().glob("*.json"))) == 40
    assert Path(gen.METAWORLD_TASK_DESCRIPTION_FILE).is_file()
    assert Path(gen.DEFAULT_BATCH_FILE_CLIENT).is_file()
    assert (collect.CONFIG_DIR / (METAWORLD + ".yaml")).is_file()
