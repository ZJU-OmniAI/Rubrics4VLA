"""Checks for the standalone MetaWorld collection entry point."""

import argparse
import os

from omegaconf import OmegaConf

from rlinf.envs.metaworld.metaworld_env import MetaWorldEnv
from toolkits.collect_metaworld_pi05 import build_selection, model_config, write_json
from vlm_eval.video_utils import load_videos_from_prepared_dir


def test_collection_inherits_pi05_sampling_defaults(tmp_path):
    config = model_config(argparse.Namespace(model_path=tmp_path))
    assert config.openpi.config_name == "pi05_metaworld"
    assert config.openpi.num_steps == 5
    assert config.openpi.action_chunk == 5
    assert config.openpi.action_env_dim == 4
    assert config.openpi.noise_method == "flow_sde"


def test_collection_index_is_readable_by_rubric_initializer(tmp_path):
    records = []
    for task_id, key, success in [
        (0, "metaworld_assembly_v3", False),
        (40, "metaworld_reach_v3", True),
    ]:
        folder = tmp_path / key
        folder.mkdir()
        (folder / "trial_000.mp4").touch()
        records.append(
            {
                "task_key": key,
                "task_id": task_id,
                "task_description": key,
                "video_path": f"{key}/trial_000.mp4",
                "trial_id": 0,
                "success_once": success,
            }
        )
    write_json(tmp_path / "selection_info.json", build_selection(records))
    loaded = load_videos_from_prepared_dir(str(tmp_path))
    assert loaded["metaworld_assembly_v3"][0]["success"] is False
    assert loaded["metaworld_reach_v3"][0]["success"] is True
    assert loaded["metaworld_reach_v3"][0]["task_id"] == 40


def test_render_device_can_differ_from_reset_partition(monkeypatch):
    env = MetaWorldEnv.__new__(MetaWorldEnv)
    env.cfg = OmegaConf.create({"init_params": {"egl_device_id": 3}})
    env.seed_offset = 0
    monkeypatch.setattr(env, "get_env_fn_params", lambda: [{"env_name": "reach-v3"}])
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "0")
    fake_env = object()
    monkeypatch.setattr(
        "rlinf.envs.metaworld.metaworld_env.gym.make", lambda *a, **kw: fake_env
    )
    assert env.get_env_fns()[0]() is fake_env
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "3"
