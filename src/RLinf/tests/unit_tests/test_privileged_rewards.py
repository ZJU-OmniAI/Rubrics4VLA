# Copyright 2026 The Rubrics4VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Appendix H equations and real wrapper boundaries with CPU simulator doubles."""

import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.envs.libero.libero_env import LiberoEnv
from rlinf.envs.libero.privileged_reward import (
    PrivilegedReward,
    extract_goal_distance,
    validate_privileged_training_config,
)
from rlinf.envs.libero.venv import _worker
from rlinf.utils.behavior_diagnostics import BehaviorDiagnosticsRecorder
from rlinf.utils.libero_collision import classify_unique_collision_events
from toolkits.prepare_privileged_step_reference import reference_steps

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "alpha": 1.0,
    "beta": 1.0,
    "eta": 0.5,
    "distance_epsilon": 0.01,
    "joint_distance_epsilon": 0.02,
    "reference_steps": 3.0,
    "step_temperature": 2.0,
}


def spec(mode, **kwargs):
    return PrivilegedReward(dict(DEFAULTS, mode=mode, **kwargs))


@pytest.mark.parametrize(
    "d0,dT,expected",
    [(1, 0.5, 0.5), (1, 0, 1), (1, 2, -1), (1, 10, -1), (0, 0, 0), (0.001, 0, 0.1)],
)
def test_distance_formula(d0, dT, expected):
    reward = spec("distance")
    assert reward.terminal(False, steps=4, task_id=0, d0=d0, dT=dT) == pytest.approx(
        expected
    )
    assert reward.terminal(True, steps=4, task_id=0, d0=d0, dT=dT) == pytest.approx(
        1 + expected
    )


def test_joint_epsilon_and_no_out_and_back_bonus():
    reward = spec("distance")
    assert reward.terminal(
        False, steps=4, task_id=0, d0=0.001, dT=0, distance_kind="joint"
    ) == pytest.approx(0.05)
    assert reward.terminal(False, steps=4, task_id=0, d0=1, dT=1) == 0
    with pytest.raises(ValueError):
        reward.terminal(False, steps=4, task_id=0, d0=1, dT=float("nan"))


@pytest.mark.parametrize("count", [0, 1, 2, 1000])
@pytest.mark.parametrize("success", [False, True])
def test_collision_formula(count, success):
    assert spec("collision").terminal(
        success, steps=4, task_id=0, collisions=count
    ) == pytest.approx(float(success) - count / (count + 1))


def test_step_formula_success_gate_and_task_parameters():
    reward = spec("step", task_reference_steps={"0": 5}, task_step_temperature={"0": 1})
    values = [reward.terminal(True, steps=t, task_id=0) for t in (1, 5, 10)]
    assert values[0] > values[1] == 1 > values[2]
    assert all(0.5 < value < 1.5 for value in values)
    assert reward.terminal(True, steps=3, task_id=1) == 1
    assert reward.terminal(False, steps=1, task_id=0) == 0
    assert reward.terminal(False, steps=100, task_id=0) == 0


@pytest.mark.parametrize(
    "mode,field,value",
    [
        ("distance", "alpha", -1),
        ("distance", "distance_epsilon", 0),
        ("distance", "joint_distance_epsilon", float("nan")),
        ("collision", "beta", -1),
        ("step", "eta", 0),
        ("step", "eta", 1),
    ],
)
def test_invalid_weights(mode, field, value):
    with pytest.raises(ValueError):
        spec(mode, **{field: value})


@pytest.mark.parametrize(
    "predicate,joints,boundary,kind",
    [
        ("open", [0.0, -0.08], -0.14, "joint"),
        ("turnon", [0.3], 0.5, "joint"),
        ("open", [-0.3], -0.14, "joint"),
        ("turnon", [2.5], 0.5, "joint"),
    ],
)
def test_joint_distance_uses_success_half_line_not_sampling_interval(
    predicate, joints, boundary, kind
):
    parent = SimpleNamespace(
        object_properties={
            "articulation": {
                "default_open_ranges": [-0.16, -0.14],
                "default_turnon_ranges": [0.5, 2.1],
            }
        }
    )
    obj = SimpleNamespace(joints=list(range(len(joints))))
    env = SimpleNamespace(
        parsed_problem={"goal_state": [(predicate, "target")]},
        object_states_dict={"target": SimpleNamespace(parent_name="parent")},
        get_object=lambda name: obj if name == "target" else parent,
        sim=SimpleNamespace(
            model=SimpleNamespace(get_joint_qpos_addr=lambda joint: joint),
            data=SimpleNamespace(qpos=np.asarray(joints)),
        ),
    )
    result = extract_goal_distance(env, {})
    expected = min(
        max(0, q - boundary) if predicate == "open" else max(0, boundary - q)
        for q in joints
    )
    assert result == {
        "privileged_goal_distance": pytest.approx(expected),
        "privileged_distance_kind": kind,
    }


def test_moving_placement_goal_and_unsupported_predicates():
    env = SimpleNamespace(parsed_problem={"goal_state": [("in", "bowl", "drawer")]})
    result = extract_goal_distance(
        env, {"target_position": [1, 0, 0], "goal_position": [0.4, 0, 0]}
    )
    assert result["privileged_goal_distance"] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        extract_goal_distance(env, {})
    env.parsed_problem["goal_state"] = [("close", "drawer")]
    with pytest.raises(ValueError):
        extract_goal_distance(env, {})


def contact(step):
    return {
        "step": step,
        "body1": "robot0_link7",
        "body2": "table",
        "body2_type": "scene",
    }


class Simulator:
    """Two asynchronous episodes: first succeeds at step two; second times out."""

    def __init__(self):
        self.counts = np.zeros(2, dtype=int)
        self.policy = False
        self.calls = []

    def reset(self, env_idx):
        self.counts[env_idx] = 0
        self.policy = False

    def step(self, actions, env_idx=None):
        ids = np.arange(2) if env_idx is None else np.asarray(env_idx)
        if self.policy:
            self.counts[ids] += 1
            self.calls.append(ids.tolist())
        obs, successes, infos = [], [], []
        for env_id in ids:
            t = self.counts[env_id]
            d = 1 - 0.2 * t
            obs.append({"d": d})
            successes.append(env_id == 0 and t >= 2)
            infos.append(
                {
                    "privileged_goal_distance": d,
                    "privileged_distance_kind": "position",
                    "target_position": np.array([d, 0, 0]),
                    "goal_position": np.zeros(3),
                    "collision_events": [contact(int(t))] if t in (1, 3) else [],
                }
            )
        return obs, np.zeros(len(ids)), np.asarray(successes), infos


def make_env(mode, auto_reset=False):
    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 2
    env.cfg = OmegaConf.create(
        {
            "privileged_reward": dict(DEFAULTS, mode=mode),
            "task_suite_name": "libero_goal",
            "ignore_terminations": False,
            "use_step_penalty": False,
            "reset_gripper_open": False,
            "max_episode_steps": 3,
            "reward_coef": 2.0,
            "is_eval": False,
        }
    )
    env._init_privileged_reward(env.cfg)
    env._enable_behavior_object_info = True
    env.env = Simulator()
    env.task_ids = np.array([0, 1])
    env.task_descriptions = ["mock 0", "mock 1"]
    env.reset_state_ids = np.array([0, 1])
    env.use_fixed_reset_state_ids = True
    env._is_start = False
    env._reconfigure = lambda reset_ids, env_idx: env.env.reset(env_idx)
    env._wrap_obs = lambda observations: {"states": copy.deepcopy(observations)}
    env._build_rubrics_artifact_info = lambda observations: {}
    env._elapsed_steps = np.zeros(2, dtype=int)
    env._episode_closed_mask = np.zeros(2, dtype=bool)
    env.prev_step_reward = np.zeros(2)
    env.use_rel_reward = True
    env.use_step_penalty = False
    env.ignore_terminations = False
    env.auto_reset = auto_reset
    env.current_raw_obs = None
    env.rubrics_capture = {}
    env._init_metrics()
    env.reset(reset_state_ids=[0, 1])
    env.env.policy = True
    return env


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("distance", [1.4, 0.6]),
        ("collision", [0.5, -2 / 3]),
        ("step", [1 + 0.5 * math.tanh(0.5), 0]),
    ],
)
def test_terminal_reward_once_actual_steps_and_padding(mode, expected):
    env = make_env(mode)
    obs, rewards, terms, truncs, ends, infos = env.chunk_step(torch.zeros(2, 5, 7))
    np.testing.assert_allclose(rewards.sum(dim=1), np.array(expected) * 2, rtol=1e-6)
    assert rewards[0, :].nonzero().flatten().tolist() == [1]
    assert ends.tolist() == [
        [False, True, False, False, False],
        [False, False, True, False, False],
    ]
    assert env.env.counts.tolist() == env.elapsed_steps.tolist() == [2, 3]
    assert env.env.calls == [[0, 1], [0, 1], [1]]
    assert terms[0, 1] and truncs[1, 2]
    assert obs[-1]["states"] == [{"d": 0.6}, {"d": pytest.approx(0.4)}]
    assert "privileged_goal_distance" not in obs[-1]
    assert infos[-1]["episode"]["privileged_reward"].tolist() == pytest.approx(expected)
    assert env.chunk_step(torch.zeros(2, 5, 7))[1].sum() == 0


def test_partial_reset_preserves_other_episode_and_initial_distance():
    env = make_env("distance")
    env.step(torch.zeros(2, 7), auto_reset=False)
    env.reset(env_idx=[0], reset_state_ids=[0])
    assert env.elapsed_steps.tolist() == [0, 1]
    assert env._privileged_initial_distance.tolist() == [1, 1]
    assert env._privileged_last_infos[1]["privileged_goal_distance"] == 0.8
    env.env.policy = True
    result = env.chunk_step(torch.zeros(2, 3, 7))
    assert result[1].sum(dim=1).tolist() == pytest.approx([2.8, 1.2])


def test_chunk_auto_reset_keeps_terminal_info_and_final_observations():
    env = make_env("distance", auto_reset=True)
    obs, rewards, terms, truncs, ends, infos = env.chunk_step(torch.zeros(2, 5, 7))
    assert infos[-1]["final_info"]["episode"]["episode_len"].tolist() == [2, 3]
    assert infos[-1]["final_info"]["episode"][
        "privileged_reward"
    ].tolist() == pytest.approx([1.4, 0.6])
    assert infos[-1]["final_observation"]["states"][0]["d"] == 0.6
    assert obs[-1]["states"][0]["d"] == 1
    assert terms.tolist() == [[False, False, False, False, True], [False] * 5]
    assert truncs.tolist() == [[False] * 5, [False, False, False, False, True]]
    assert rewards.sum().item() == pytest.approx(4)
    assert ends.sum().item() == 2
    assert env.elapsed_steps.tolist() == [0, 0]
    assert not env._privileged_closed.any()


def test_contact_enter_option_preserves_recontacts_and_legacy_pair_default(tmp_path):
    events = [contact(1), contact(1), contact(3)]
    kwargs = {"task_suite_name": "libero_goal", "task_id": 0}
    assert len(classify_unique_collision_events(events, **kwargs)[1]) == 1
    assert (
        len(
            classify_unique_collision_events(
                events, **kwargs, count_contact_enters=True
            )[1]
        )
        == 2
    )
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "output_dir": str(tmp_path),
            "collision_count_mode": "contact_enter",
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=5,
        env_type="libero",
    )
    trace = recorder._episode_collision_trace(
        {"collision_raw_events": events},
        {"task_id": 0, "task_suite_name": "libero_goal"},
    )
    assert trace["collision_count"] == 2


@pytest.mark.parametrize("mode", ["distance", "collision", "step"])
def test_hydra_presets_and_conflict_checks(mode, monkeypatch):
    monkeypatch.setenv("EMBODIED_PATH", str(ROOT / "examples/embodiment"))
    monkeypatch.setenv("MODEL_PATH", "/tmp/test-policy")
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name=f"libero_goal_ppo_openpi_privileged_{mode}")
        baseline = compose(config_name="libero_goal_ppo_openpi_rubrics_evolving_full")
    for section in ("actor", "rollout", "cluster"):
        assert OmegaConf.to_container(cfg[section]) == OmegaConf.to_container(
            baseline[section]
        )
    before = OmegaConf.to_container(baseline.algorithm)
    after = OmegaConf.to_container(cfg.algorithm)
    before.pop("use_rubrics_reward")
    after.pop("use_rubrics_reward")
    assert before == after
    validate_privileged_training_config(cfg)
    assert cfg.env.train.privileged_reward.mode == mode
    assert cfg.algorithm.use_rubrics_reward is False
    assert cfg.env.train.max_episode_steps == 320
    assert cfg.behavior_diagnostics.collision_count_mode == "contact_enter"
    cfg.algorithm.use_rubrics_reward = True
    with pytest.raises(ValueError, match="overwrite"):
        validate_privileged_training_config(cfg)
    cfg.algorithm.use_rubrics_reward = False
    cfg.env.train.ignore_terminations = True
    with pytest.raises(ValueError, match="ignore_terminations"):
        validate_privileged_training_config(cfg)


def test_worker_extracts_distance_only_in_selected_mode():
    class Pipe:
        def __init__(self):
            self.commands = iter(
                [
                    ("step", np.zeros(7)),
                    ("setattr", {"key": "privileged_reward_mode", "value": "distance"}),
                    ("step", np.zeros(7)),
                    ("close", None),
                ]
            )
            self.sent = []

        def recv(self):
            return next(self.commands)

        def send(self, data):
            self.sent.append(data)

        def close(self):
            pass

    class Env:
        parsed_problem = {"goal_state": [("on", "bowl", "plate")]}
        objects_dict = {}

        def step(self, action):
            return {"bowl_pos": [1, 0, 0], "plate_pos": [0.25, 0, 0]}, 0, False, {}

        def close(self):
            pass

    pipe = Pipe()
    _worker(SimpleNamespace(close=lambda: None), pipe, SimpleNamespace(data=Env))
    assert pipe.sent[0][-1] == {}
    assert pipe.sent[1][-1] == {
        "privileged_goal_distance": 0.75,
        "privileged_distance_kind": "position",
    }
    assert "privileged_goal_distance" not in pipe.sent[1][0]


def test_reference_cli_output_composes_with_documented_hydra_override(
    tmp_path, monkeypatch
):
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(
        json.dumps({"task_id": 0, "success": 1, "episode_length": 123}) + "\n"
    )
    output = tmp_path / "privileged_reward/libero_goal_reference.yaml"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "toolkits/prepare_privileged_step_reference.py"),
            str(episodes),
            "--fallback-steps",
            "160",
            "--output",
            str(output),
        ],
        check=True,
    )
    monkeypatch.setenv("EMBODIED_PATH", str(ROOT / "examples/embodiment"))
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(
            config_name="libero_goal_ppo_openpi_privileged_step",
            overrides=[
                f"hydra.searchpath=[file://{tmp_path}]",
                "privileged_reward@env.train.privileged_reward=libero_goal_reference",
            ],
        )
    reward = PrivilegedReward(cfg.env.train.privileged_reward)
    assert reward.task_value("reference_steps", 0) == 123
    assert reward.task_value("reference_steps", 1) == 160


def test_step_reference_medians_failures_and_fallback():
    records = [
        {"task_id": 0, "success": 1, "episode_length": t} for t in [10, 20, 25, 100]
    ]
    records.append({"task_id": 1, "success": 0, "episode_length": 300})
    assert reference_steps(records, 160) == dict(
        {str(i): 160.0 for i in range(10)}, **{"0": 22.5}
    )
    with pytest.raises(ValueError):
        reference_steps([], 0)
