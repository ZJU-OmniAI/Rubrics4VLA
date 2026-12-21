# Copyright 2026 The Rubrics4VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests using real wrappers/recorders with CPU simulator doubles."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlinf.envs.libero.libero_env import LiberoEnv
from rlinf.envs.robotwin.robotwin_env import RoboTwinEnv
from rlinf.utils.behavior_diagnostics import BehaviorDiagnosticsRecorder


def recorder(tmp_path, env_type, horizon=1):
    return BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "output_dir": str(tmp_path),
            "save_episode_records": True,
            "write_trace_files": True,
            "action_metrics": False,
            "runtime_metrics": False,
            "object_metrics": True,
            "collision_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=horizon,
        env_type=env_type,
    )


class LiberoSimulator:
    """Final reset settling position and subsequent policy positions differ."""

    def __init__(self):
        self.positions = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        self.policy_step = False

    def step(self, actions, env_idx=None):
        ids = np.arange(2) if env_idx is None else env_idx
        if self.policy_step:
            self.positions[0, 0] = 0.2
        infos = [
            {"target_position": self.positions[i].copy(), "goal_position": np.zeros(3)}
            for i in ids
        ]
        return (
            [{} for _ in ids],
            np.zeros(len(ids)),
            np.zeros(len(ids), dtype=bool),
            infos,
        )


def make_libero():
    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 2
    env._is_start = False
    env._enable_behavior_object_info = True
    env.env = LiberoSimulator()
    env.cfg = SimpleNamespace(
        reset_gripper_open=False, max_episode_steps=10, reward_coef=1.0
    )
    env._reconfigure = lambda *args: None
    env._wrap_obs = lambda obs: {}
    env._build_rubrics_artifact_info = lambda *args: {}
    env.current_raw_obs = None
    env._elapsed_steps = np.zeros(2, dtype=int)
    env._episode_closed_mask = np.zeros(2, dtype=bool)
    env.prev_step_reward = np.zeros(2)
    env.use_rel_reward = True
    env.use_step_penalty = False
    env.ignore_terminations = False
    env.auto_reset = False
    env.rubrics_capture = {}
    env._init_metrics()
    return env


def test_libero_reset_initial_distance_survives_first_action_and_trace_export(tmp_path):
    env = make_libero()
    env.reset(reset_state_ids=[0, 0])
    env.env.policy_step = True
    _, _, _, _, info = env.step(np.zeros((2, 7)))
    rec = recorder(tmp_path, "libero")
    records = rec.record_chunk(
        stage_id=0,
        chunk_actions=np.zeros((1, 1, 7)),
        terminations=[[True]],
        infos_list=[info],
        auto_reset=False,
    )
    assert records[0]["behavior_metrics"][
        "object_target_progress_mean"
    ] == pytest.approx(0.8)
    with np.load(tmp_path / records[0]["behavior_trace_path"]) as trace:
        assert trace["initial_target_positions"][0, 0] == 1.0
        assert trace["target_positions"][0, 0] == 0.2


def test_libero_partial_reset_keeps_other_episode_initial_position():
    env = make_libero()
    env.reset(reset_state_ids=[0, 0])
    env.env.positions[:, 0] = [0.2, 3.0]
    env.reset(env_idx=[1], reset_state_ids=[1])
    assert env._behavior_initial_positions[0]["target_position"][0] == 1.0
    assert env._behavior_initial_positions[1]["target_position"][0] == 3.0


class RoboTwinSimulator:
    def __init__(self, success=True):
        self.position = 1.0
        self.success = success

    def reset(self, **kwargs):
        self.position = 1.0

    def get_obs(self):
        return {}

    def step(self, actions):
        self.position = 0.2
        return (
            {},
            [float(self.success)],
            [self.success],
            [False],
            [{"success": self.success}],
        )


def make_robotwin(
    success=True, auto_reset=True, ignore_terminations=True, max_steps=200
):
    env = RoboTwinEnv.__new__(RoboTwinEnv)
    env.num_envs = 1
    env._is_start = False
    env.cfg = SimpleNamespace(
        max_episode_steps=max_steps, reward_coef=1.0, is_eval=False
    )
    env.venv = RoboTwinSimulator(success)
    env.reset_state_ids = torch.tensor([0])
    env._extract_obs_image = lambda obs: obs
    env._append_behavior_collision_info = lambda info: info
    env._extract_robotwin_object_trace_for_env = lambda idx: {
        "target_position": np.array([env.venv.position, 0.0, 0.0]),
        "goal_position": np.zeros(3),
    }
    env.enable_behavior_object_info = True
    env.enable_behavior_collision_info = False
    env.auto_reset = auto_reset
    env.ignore_terminations = ignore_terminations
    env.record_metrics = True
    env.use_custom_reward = True
    env.use_rel_reward = True
    env.prev_step_reward = torch.zeros(1)
    env._elapsed_steps = torch.zeros(1, dtype=torch.long)
    env._init_metrics()
    env.reset()
    return env


@pytest.mark.parametrize("auto_reset", [True, False])
def test_robotwin_success_closes_once_before_outer_truncation(tmp_path, auto_reset):
    env = make_robotwin(auto_reset=auto_reset)
    rec = recorder(tmp_path, "robotwin", horizon=25)
    actions = torch.zeros(1, 25, 14)
    records = []
    for index in range(8):
        _, _, terminated, truncated, ended, infos = env.chunk_step(actions)
        assert not terminated.any()  # Outer batching still ignores termination.
        assert bool(ended.any()) == (index == 0)
        records.extend(
            rec.record_chunk(
                stage_id=0,
                chunk_actions=actions,
                terminations=terminated,
                truncations=truncated,
                episode_ends=ended,
                infos_list=infos,
                auto_reset=auto_reset,
                close_after_done=True,
            )
        )
    assert len(records) == 1
    assert records[0]["success"] == 1.0
    assert records[0]["episode_length"] == 25  # Never 200 after ignored success.
    assert records[0]["behavior_metrics"][
        "object_target_progress_mean"
    ] == pytest.approx(0.8)


def test_robotwin_immediate_auto_reset_keeps_terminal_initial_state(tmp_path):
    env = make_robotwin(ignore_terminations=False)
    rec = recorder(tmp_path, "robotwin", horizon=25)
    actions = torch.zeros(1, 25, 14)
    records = []
    for _ in range(2):
        _, _, terminated, truncated, ended, infos = env.chunk_step(actions)
        assert ended[0, -1]
        records.extend(
            rec.record_chunk(
                stage_id=0,
                chunk_actions=actions,
                terminations=terminated,
                truncations=truncated,
                episode_ends=ended,
                infos_list=infos,
                auto_reset=True,
            )
        )
    assert len(records) == 2
    assert all(r["episode_length"] == 25 for r in records)
    assert all(
        r["behavior_metrics"]["object_target_progress_mean"] == pytest.approx(0.8)
        for r in records
    )


def test_robotwin_failed_episode_still_ends_at_horizon(tmp_path):
    env = make_robotwin(success=False, max_steps=50)
    rec = recorder(tmp_path, "robotwin", horizon=25)
    actions = torch.zeros(1, 25, 14)
    records = []
    for _ in range(2):
        _, _, terminated, truncated, ended, infos = env.chunk_step(actions)
        records.extend(
            rec.record_chunk(
                stage_id=0,
                chunk_actions=actions,
                terminations=terminated,
                truncations=truncated,
                episode_ends=ended,
                infos_list=infos,
                auto_reset=True,
                close_after_done=True,
            )
        )
    assert len(records) == 1
    assert records[0]["success"] == 0.0
    assert records[0]["episode_length"] == 50


def test_robotwin_partial_reset_preserves_other_episode_state():
    env = make_robotwin()
    env.num_envs = 2
    env._init_metrics()
    env._elapsed_steps = torch.tensor([75, 75])
    env.prev_step_reward = torch.ones(2)
    env._episode_closed_mask = torch.tensor([True, True])
    env._behavior_initial_positions = {
        0: {"target_position": np.array([2.0, 0.0, 0.0]), "goal_position": np.zeros(3)},
        1: {"target_position": np.array([3.0, 0.0, 0.0]), "goal_position": np.zeros(3)},
    }
    env.reset(env_idx=[1], env_seeds=[1])
    assert env._episode_closed_mask.tolist() == [True, False]
    assert env._elapsed_steps.tolist() == [75, 0]
    assert env._behavior_initial_positions[0]["target_position"][0] == 2.0
    assert env._behavior_initial_positions[1]["target_position"][0] == 1.0
