import json
from pathlib import Path

import pytest
import numpy as np
from omegaconf import OmegaConf

from rlinf.envs.metaworld.metaworld_env import MetaWorldEnv
from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer
from rlinf.algorithms.rewards.rubrics.processor import RubricsRewardProcessor
from rlinf.algorithms.rewards.rubrics.evolver import RubricsEvolver
from vlm_eval.generate_evolved_rubrics import _infer_suite_from_task_key, _load_task_description


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def rubric_dir(tmp_path):
    tasks = json.loads((ROOT / "rlinf/envs/metaworld/metaworld_config.json").read_text())
    for task in tasks["TASK_DESCRIPTIONS"]:
        key = "metaworld_" + task.replace("-", "_")
        dummy = {"task_key": key, "task": "synthetic lookup test",
                 "dimensions": {"subgoal_progress": {"anchors": {}},
                               "environmental_constraints": {"points": []},
                               "motion_specification": {"points": []},
                               "interaction_quality": {"points": []}}}
        (tmp_path / f"{key}_evolved.json").write_text(json.dumps(dummy))
    return tmp_path


def test_metaworld_task_key_description_and_rubric_lookup(rubric_dir):
    key = "metaworld_button_press_topdown_v3"
    assert _infer_suite_from_task_key(key) == "metaworld"
    assert _load_task_description(key).startswith("Press a button")

    scorer = VLMScorer(api_base="http://localhost", api_key="test", model="test")
    scorer.load_rubric_configs(str(rubric_dir))
    assert len(scorer.rubric_configs_by_key) == 50
    config = scorer.get_rubric_config(task_key=key)
    assert config is not None
    assert config["task_key"] == key
    assert set(config["dimensions"]) == {
        "subgoal_progress",
        "environmental_constraints",
        "motion_specification",
        "interaction_quality",
    }


def test_metaworld_config_covers_all_tasks():
    tasks = json.loads((ROOT / "rlinf/envs/metaworld/metaworld_config.json").read_text())
    config = OmegaConf.load(ROOT / "examples/embodiment/config/metaworld_50_ppo_openpi_pi05_rubrics.yaml")
    assert set(config.rubrics.required_task_keys) == {
        "metaworld_" + task.replace("-", "_") for task in tasks["TASK_DESCRIPTIONS"]
    }


def test_metaworld_artifact_frame_normalization():
    env = MetaWorldEnv.__new__(MetaWorldEnv)
    frame = env._normalize_artifact_frame(np.ones((8, 9, 4), dtype=np.float32))
    assert frame.shape == (8, 9, 3)
    assert frame.dtype == np.uint8
    assert int(frame[0, 0, 0]) == 255


def test_metaworld_evolvers_are_keyed_per_task(rubric_dir):
    scorer = VLMScorer(api_base="http://localhost", api_key="test", model="test")
    scorer.load_rubric_configs(str(rubric_dir))
    cfg = OmegaConf.create(
        {
            "env": {"train": {"task_suite_name": "metaworld_50"}},
            "runner": {"logger": {"log_path": "/tmp/rlinf-rubrics-test"}},
            "rubrics": {
                "evolving": {"enabled": True, "save_snapshots_to_log": False},
                "save_log": False,
            },
        }
    )
    processor = RubricsRewardProcessor(cfg, scorer)
    assert len(processor.evolvers) == 50
    assert "metaworld_push_v3" in processor.evolvers
    assert "metaworld_push_back_v3" in processor.evolvers


def test_metaworld_evolver_snapshot_is_task_scoped(tmp_path, rubric_dir):
    config = json.loads(
        (rubric_dir / "metaworld_push_v3_evolved.json").read_text()
    )
    cfg = OmegaConf.create({"snapshot_dir": str(tmp_path), "evolution_interval": 1})
    evolver = RubricsEvolver(cfg, scorer=None, initial_rubric_config=config)
    evolver._save_snapshot(7)
    paths = list((tmp_path / "metaworld_push_v3").glob("*.json"))
    assert len(paths) == 1
    assert paths[0].name == "metaworld_push_v3_step000007.json"
