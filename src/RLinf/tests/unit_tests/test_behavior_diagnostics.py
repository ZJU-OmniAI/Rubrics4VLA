import json
import math

import numpy as np
import pytest

from rlinf.utils.behavior_diagnostics import (
    BehaviorDiagnosticsRecorder,
    DefaultNoopAdapter,
    LiberoBehaviorAdapter,
    RoboTwinBehaviorAdapter,
    aggregate_behavior_summaries,
    compute_action_metrics,
    compute_object_metrics,
    compute_runtime_metrics,
)
from rlinf.envs.robotwin.robotwin_env import RoboTwinEnv
from rlinf.envs.utils import list_of_dict_to_dict_of_list


def test_env_worker_sets_attr_on_inner_env_not_wrapper_proxy():
    from rlinf.workers.env.env_worker import EnvWorker

    class InnerEnv:
        def __init__(self):
            self.enable_behavior_object_info = False

    class Wrapper:
        def __init__(self, env):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)

    inner = InnerEnv()
    wrapper = Wrapper(inner)

    updated = EnvWorker._set_env_attr_if_present(
        wrapper,
        "enable_behavior_object_info",
        True,
    )

    assert updated is True
    assert "enable_behavior_object_info" not in wrapper.__dict__
    assert inner.enable_behavior_object_info is True


def test_env_worker_can_set_robotwin_collision_attr_on_inner_env():
    from rlinf.workers.env.env_worker import EnvWorker

    class InnerEnv:
        def __init__(self):
            self.enable_behavior_collision_info = False

    class Wrapper:
        def __init__(self, env):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)

    inner = InnerEnv()
    wrapper = Wrapper(inner)

    updated = EnvWorker._set_env_attr_if_present(
        wrapper,
        "enable_behavior_collision_info",
        True,
    )

    assert updated is True
    assert "enable_behavior_collision_info" not in wrapper.__dict__
    assert inner.enable_behavior_collision_info is True


def test_action_finite_differences():
    actions = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [3.0, 0.0],
            [6.0, 0.0],
        ]
    )
    metrics = compute_action_metrics(
        actions,
        query_steps=[],
        action_scale=None,
        window_size=2,
        low_motion_threshold=0.01,
        success=1.0,
        horizon=2,
    )

    assert metrics["action_delta_mean"] == 2.0
    assert metrics["action_acceleration_mean"] == 1.0
    assert metrics["action_jerk_mean"] == 0.0


def test_action_scale_and_boundary_metrics():
    actions = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [4.0, 0.0],
            [8.0, 0.0],
        ]
    )
    metrics = compute_action_metrics(
        actions,
        query_steps=[0, 2, 99],
        action_scale=[2.0, 1.0],
        window_size=2,
        low_motion_threshold=0.01,
        success=1.0,
        horizon=4,
    )

    assert metrics["action_magnitude_mean"] == np.mean([0.0, 1.0, 2.0, 4.0])
    assert metrics["chunk_boundary_jump_mean"] == 1.0
    assert metrics["chunk_boundary_jump_sqrt_h_mean"] == 0.5
    assert math.isclose(
        metrics["boundary_to_non_boundary_ratio"],
        1.0 / (np.mean([1.0, 2.0]) + 1.0e-8),
    )


def test_low_motion_failure():
    actions = np.array([[0.0], [0.001], [0.002]])
    failed = compute_action_metrics(
        actions,
        query_steps=[],
        low_motion_threshold=0.01,
        success=0.0,
        horizon=1,
    )
    succeeded = compute_action_metrics(
        actions,
        query_steps=[],
        low_motion_threshold=0.01,
        success=1.0,
        horizon=1,
    )

    assert failed["low_motion_failure"] == 1.0
    assert succeeded["low_motion_failure"] == 0.0


def test_short_episode_returns_nan_for_unavailable_metrics():
    metrics = compute_action_metrics(
        np.array([[1.0, 2.0]]),
        query_steps=[],
        success=0.0,
        horizon=1,
    )

    assert math.isnan(metrics["action_delta_mean"])
    assert math.isnan(metrics["action_acceleration_mean"])
    assert math.isnan(metrics["action_jerk_mean"])


def test_runtime_metrics():
    metrics = compute_runtime_metrics([0.1, 0.2, 0.3])

    assert math.isclose(metrics["inference_latency_mean"], 0.2)
    assert math.isclose(metrics["inference_latency_p50"], 0.2)
    assert math.isclose(metrics["inference_latency_p95"], 0.29)


def test_empty_runtime_metrics_unavailable():
    metrics = compute_runtime_metrics([])

    assert math.isnan(metrics["inference_latency_mean"])
    assert math.isnan(metrics["inference_latency_p50"])
    assert math.isnan(metrics["inference_latency_p95"])


def test_object_metrics_target_and_distractors():
    object_trace = {
        "target_positions": np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        ),
        "goal_positions": np.array([1.0, 0.0, 0.0]),
        "gripper_positions": np.array(
            [
                [-1.0, 0.0, 0.0],
                [-0.2, 0.0, 0.0],
                [0.9, 0.0, 0.0],
            ]
        ),
        "distractor_positions": np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
                [[0.0, 0.1, 0.0], [1.0, 1.1, 0.0]],
                [[0.0, 0.3, 0.0], [1.0, 1.2, 0.0]],
            ]
        ),
    }

    metrics = compute_object_metrics(object_trace)

    assert metrics["object_metrics_available"] == 1.0
    assert metrics["object_target_progress_mean"] == 1.0
    assert metrics["object_progress_reversals_mean"] == 0.0
    assert metrics["object_target_path_length_mean"] == 1.0
    assert math.isclose(metrics["object_target_directness_mean"], 1.0 / (1.0 + 1.0e-8))
    assert math.isclose(metrics["object_wrong_motion_mean"], 0.25)
    assert math.isclose(metrics["object_wrong_path_mean"], 0.25)
    assert metrics["gripper_target_distance_initial_mean"] == 1.0
    assert math.isclose(metrics["gripper_target_distance_final_mean"], 0.1)
    assert math.isclose(metrics["gripper_target_distance_min_mean"], 0.1)
    assert math.isclose(metrics["gripper_target_progress_mean"], 0.9)
    assert math.isclose(metrics["gripper_path_length_mean"], 1.9)


def test_noop_adapter_and_missing_object_metrics():
    adapter = DefaultNoopAdapter()
    trace = adapter.extract_chunk(env=None, infos_list=None, env_id=0, executed_len=1)
    metrics = compute_object_metrics(trace)

    assert trace == {}
    assert metrics["object_metrics_available"] == 0.0
    assert math.isnan(metrics["object_target_progress_mean"])


def test_object_metrics_target_path_without_goal():
    object_trace = {
        "target_positions": np.array(
            [
                [0.0, 0.0, 0.0],
                [0.3, 0.0, 0.0],
                [0.3, 0.4, 0.0],
            ]
        )
    }

    metrics = compute_object_metrics(object_trace)

    assert metrics["object_metrics_available"] == 1.0
    assert math.isnan(metrics["object_target_progress_mean"])
    assert math.isnan(metrics["object_progress_auc_mean"])
    assert math.isclose(metrics["object_target_path_length_mean"], 0.7)
    assert math.isclose(
        metrics["object_target_directness_mean"],
        0.5 / (0.7 + 1.0e-8),
    )


def test_libero_adapter_reads_standard_position_fields():
    adapter = LiberoBehaviorAdapter()
    trace = adapter.extract_chunk(
        env=None,
        infos_list=[
            {
                "target_position": np.array([0.0, 0.0, 0.0]),
                "goal_position": np.array([1.0, 0.0, 0.0]),
                "gripper_position": np.array([-1.0, 0.0, 0.0]),
                "distractor_positions": np.array([[2.0, 0.0, 0.0]]),
            },
            {
                "target_position": np.array([0.5, 0.0, 0.0]),
                "goal_position": np.array([1.0, 0.0, 0.0]),
                "gripper_position": np.array([0.0, 0.0, 0.0]),
                "distractor_positions": np.array([[2.1, 0.0, 0.0]]),
            },
        ],
        env_id=0,
        executed_len=2,
    )

    assert trace["target_positions"].shape == (2, 3)
    assert trace["goal_positions"].shape == (2, 3)
    assert trace["gripper_positions"].shape == (2, 3)
    assert trace["distractor_positions"].shape == (2, 1, 3)


def test_robotwin_adapter_reads_final_info_standard_fields():
    adapter = RoboTwinBehaviorAdapter()
    trace = adapter.extract_chunk(
        env=None,
        infos_list=[
            {
                "final_info": {
                    "target_position": [np.array([0.0, 0.0, 0.0])],
                    "goal_position": [np.array([1.0, 0.0, 0.0])],
                    "gripper_position": [np.array([-1.0, 0.0, 0.0])],
                    "distractor_positions": [np.array([[2.0, 0.0, 0.0]])],
                },
            }
        ],
        env_id=0,
        executed_len=4,
    )

    assert trace["target_positions"].shape == (1, 3)
    assert trace["goal_positions"].shape == (1, 3)
    assert trace["gripper_positions"].shape == (1, 3)
    assert trace["distractor_positions"].shape == (1, 1, 3)


class _FakePose:
    def __init__(self, position):
        self.p = np.asarray(position, dtype=np.float64)


class _FakeActor:
    def __init__(self, position, function_points=None):
        self._position = np.asarray(position, dtype=np.float64)
        self._function_points = {
            key: np.asarray(value, dtype=np.float64)
            for key, value in (function_points or {}).items()
        }

    def get_pose(self):
        return _FakePose(self._position)

    def get_functional_point(self, index, kind=None):
        del kind
        return _FakePose(self._function_points[index])


class _FakeLink:
    def __init__(self, name, per_scene_id=None):
        self._name = name
        self._per_scene_id = per_scene_id

    def get_name(self):
        return self._name

    def get_per_scene_id(self):
        if self._per_scene_id is None:
            raise AttributeError("missing fake per-scene id")
        return self._per_scene_id


class _FakeNamedActor(_FakeActor):
    def __init__(
        self,
        name,
        position,
        link_names=None,
        function_points=None,
        per_scene_id=None,
    ):
        super().__init__(position, function_points=function_points)
        self._name = name
        self._per_scene_id = per_scene_id
        self._links = [
            _FakeLink(link_name, None if per_scene_id is None else per_scene_id + idx + 1)
            for idx, link_name in enumerate(link_names or [])
        ]

    def get_name(self):
        return self._name

    def get_per_scene_id(self):
        if self._per_scene_id is None:
            raise AttributeError("missing fake per-scene id")
        return self._per_scene_id

    def get_links(self):
        return self._links


class _FakePlace:
    def __init__(self, entity, target):
        self.entity = entity
        self.target = target
        self.is_function_point = None


class _FakeSerial:
    def __init__(self, subtasks):
        self.subtasks = subtasks


class _FakeReward:
    def __init__(self, task):
        self.task = task


class _FakeTask:
    pass


class _FakeRobot:
    def __init__(self, left_tcp=None, right_tcp=None):
        self._left_tcp = left_tcp
        self._right_tcp = right_tcp

    def get_left_tcp_pose(self):
        return _FakePose(self._left_tcp)

    def get_right_tcp_pose(self):
        return _FakePose(self._right_tcp)


def test_optional_behavior_info_keys_do_not_require_first_env():
    infos = list_of_dict_to_dict_of_list(
        [
            {},
            {
                "target_position": np.array([0.2, 0.0, 0.8]),
                "behavior_object_source": "reward_place",
            },
        ],
        strict=False,
    )

    assert infos["target_position"][0] is None
    assert np.allclose(infos["target_position"][1], [0.2, 0.0, 0.8])
    assert infos["behavior_object_source"] == [None, "reward_place"]


def test_robotwin_env_extracts_reward_trace_without_starting_sim():
    target = _FakeActor([0.2, 0.0, 0.8])
    goal = _FakeActor([1.0, 0.0, 0.8], function_points={1: [0.8, 0.0, 0.8]})
    distractor = _FakeActor([-0.2, 0.1, 0.8])
    task = _FakeTask()
    task.reward = _FakeReward(_FakeSerial([_FakePlace(target, (goal, 1))]))
    task.target = target
    task.goal = goal
    task.distractor = distractor
    task.robot = _FakeRobot(left_tcp=[0.25, 0.0, 0.8], right_tcp=[1.5, 0.0, 0.8])

    env = RoboTwinEnv.__new__(RoboTwinEnv)
    env.num_envs = 1
    env.enable_behavior_object_info = True
    env.venv = type("FakeVenv", (), {"envs": [type("SubEnv", (), {"task": task})()]})()

    infos = env._append_behavior_object_info({})

    assert np.allclose(infos["target_position"][0], [0.2, 0.0, 0.8])
    assert np.allclose(infos["goal_position"][0], [0.8, 0.0, 0.8])
    assert np.allclose(infos["gripper_position"][0], [0.25, 0.0, 0.8])
    assert infos["distractor_positions"][0].shape == (1, 3)
    assert np.allclose(infos["distractor_positions"][0][0], [-0.2, 0.1, 0.8])
    assert infos["behavior_object_source"][0] == "reward_place"


def test_robotwin_env_filters_raw_collision_events():
    target = _FakeNamedActor("021_cup", [0.2, 0.0, 0.8], link_names=["base0"])
    goal = _FakeNamedActor("003_plate", [1.0, 0.0, 0.8], link_names=["base0"])
    task = _FakeTask()
    task.reward = _FakeReward(_FakeSerial([_FakePlace(target, goal)]))

    env = RoboTwinEnv.__new__(RoboTwinEnv)
    env.num_envs = 1
    env.enable_behavior_collision_info = True
    env.venv = type("FakeVenv", (), {"envs": [type("SubEnv", (), {"task": task})()]})()

    infos = env._append_behavior_collision_info(
        {
            "raw_collision_events": [
                [
                    {
                        "step": 5,
                        "control_step": 1,
                        "body1": "fl_link7",
                        "body2": "021_cup_collision",
                        "body1_type": "gripper",
                        "body2_type": "object",
                    },
                    {
                        "step": 5,
                        "control_step": 2,
                        "body1": "021_cup/base0",
                        "body2": "003_plate/base0",
                        "body1_type": "object",
                        "body2_type": "object",
                    },
                    {
                        "step": 5,
                        "control_step": 3,
                        "body1": "fl_link1",
                        "body2": "table",
                        "body1_type": "robot",
                        "body2_type": "scene",
                    },
                ]
            ]
        }
    )

    assert infos["collision"] == [True]
    assert infos["collision_count"] == [1]
    assert len(infos["all_contact_events"][0]) == 3
    assert {
        (event["body1_type"], event["body2_type"])
        for event in infos["all_contact_events"][0]
    } == {
        ("target", "gripper"),
        ("goal", "target"),
        ("robot", "scene"),
    }
    assert infos["collision_events"][0][0]["body1"] == "fl_link1"
    assert infos["collision_events"][0][0]["body2"] == "table"


def test_robotwin_collision_filter_uses_entity_ids_for_messy_body_names():
    target = _FakeNamedActor(
        "021_cup", [0.2, 0.0, 0.8], link_names=["base"], per_scene_id=100
    )
    goal = _FakeNamedActor(
        "003_plate", [1.0, 0.0, 0.8], link_names=["base"], per_scene_id=200
    )
    distractor = _FakeNamedActor(
        "071_can", [-1.0, 0.0, 0.8], link_names=["base"], per_scene_id=300
    )
    task = _FakeTask()
    task.reward = _FakeReward(_FakeSerial([_FakePlace(target, goal)]))

    env = RoboTwinEnv.__new__(RoboTwinEnv)
    env.num_envs = 1
    env.enable_behavior_collision_info = True
    env.venv = type("FakeVenv", (), {"envs": [type("SubEnv", (), {"task": task})()]})()

    infos = env._append_behavior_collision_info(
        {
            "raw_collision_events": [
                [
                    {
                        "step": 1,
                        "control_step": 1,
                        "body1": "base",
                        "body2": "base",
                        "body1_entity_id": target.get_links()[0].get_per_scene_id(),
                        "body2_entity_id": goal.get_links()[0].get_per_scene_id(),
                        "body1_type": "object",
                        "body2_type": "object",
                    },
                    {
                        "step": 2,
                        "control_step": 2,
                        "body1": "fr_link1",
                        "body2": "base",
                        "body2_entity_id": target.get_links()[0].get_per_scene_id(),
                        "body1_type": "robot",
                        "body2_type": "object",
                    },
                    {
                        "step": 3,
                        "control_step": 3,
                        "body1": "fr_link2",
                        "body2": "base",
                        "body2_entity_id": distractor.get_links()[0].get_per_scene_id(),
                        "body1_type": "robot",
                        "body2_type": "object",
                    },
                ]
            ],
            "raw_collision_control_steps": [4],
        }
    )

    assert infos["collision"] == [True]
    assert infos["collision_count"] == [1]
    assert infos["collision_control_steps"] == [4]
    assert len(infos["all_contact_events"][0]) == 3
    event = infos["collision_events"][0][0]
    assert event["body1"] == "base"
    assert event["body2"] == "fr_link2"
    assert event["body1_type"] == "distractor"
    assert event["body2_type"] == "robot"


def test_robotwin_collision_filter_fills_missing_goal_entity_from_fallback():
    cup = _FakeNamedActor("021_cup", [0.2, 0.0, 0.8])
    coaster = _FakeNamedActor("019_coaster", [1.0, 0.0, 0.8])

    task = type("place_empty_cup", (), {})()
    task.reward = _FakeReward(
        _FakeSerial(
            [
                _FakePlace(cup, np.array([1.0, 0.0, 0.8])),
            ]
        )
    )
    task.cup = cup
    task.coaster = coaster

    env = RoboTwinEnv.__new__(RoboTwinEnv)
    env.num_envs = 1
    env.enable_behavior_collision_info = True
    env.venv = type("FakeVenv", (), {"envs": [type("SubEnv", (), {"task": task})()]})()

    infos = env._append_behavior_collision_info(
        {
            "raw_collision_events": [
                [
                    {
                        "step": 1,
                        "control_step": 1,
                        "body1": "021_cup",
                        "body2": "019_coaster",
                        "body1_entity_id": id(cup),
                        "body2_entity_id": id(coaster),
                        "body1_type": "object",
                        "body2_type": "object",
                    },
                    {
                        "step": 2,
                        "control_step": 2,
                        "body1": "021_cup",
                        "body2": "table",
                        "body1_entity_id": id(cup),
                        "body1_type": "object",
                        "body2_type": "scene",
                    },
                ]
            ],
            "raw_collision_control_steps": [2],
        }
    )

    assert infos["collision"] == [True]
    assert infos["collision_count"] == [1]
    assert infos["collision_events"][0][0]["body1"] == "021_cup"
    assert infos["collision_events"][0][0]["body2"] == "table"


def test_robotwin_collision_filter_accepts_unbatched_event_list():
    task = _FakeTask()
    task.reward = _FakeReward(_FakeSerial([]))

    env = RoboTwinEnv.__new__(RoboTwinEnv)
    env.num_envs = 1
    env.enable_behavior_collision_info = True
    env.venv = type("FakeVenv", (), {"envs": [type("SubEnv", (), {"task": task})()]})()

    infos = env._append_behavior_collision_info(
        {
            "raw_collision_events": [
                {
                    "step": 1,
                    "control_step": 1,
                    "body1": "fl_link1",
                    "body2": "table",
                    "body1_type": "robot",
                    "body2_type": "scene",
                }
            ],
            "raw_collision_control_steps": 1,
        }
    )

    assert infos["collision"] == [True]
    assert infos["collision_count"] == [1]
    assert infos["collision_events"][0][0]["body2"] == "table"


def test_aggregate_summaries_renames_rates_and_runtime():
    metrics = aggregate_behavior_summaries(
        [
            {
                "metric_values": {
                    "low_motion_failure": [0.0, 1.0],
                    "object_metrics_available": [1.0, 0.0],
                    "collision": [0.0, 1.0],
                    "collision_count_mean": [0.0, 2.0],
                    "action_delta_mean": [1.0, 3.0],
                },
                "latencies_s": [0.1, 0.3],
                "episode_count": 2,
                "outcome_metric_values": {
                    "success": {
                        "low_motion_failure": [0.0],
                        "object_metrics_available": [1.0],
                        "collision": [0.0],
                        "collision_count_mean": [0.0],
                        "action_delta_mean": [1.0],
                    },
                    "failure": {
                        "low_motion_failure": [1.0],
                        "object_metrics_available": [0.0],
                        "collision": [1.0],
                        "collision_count_mean": [2.0],
                        "action_delta_mean": [3.0],
                    },
                },
                "outcome_latencies_s": {
                    "success": [0.1],
                    "failure": [0.3],
                },
                "outcome_episode_counts": {
                    "success": 1,
                    "failure": 1,
                },
                "object_trace_episode_counts": {
                    "target": 2,
                    "goal": 1,
                    "gripper": 1,
                    "distractor": 0,
                },
                "outcome_object_trace_episode_counts": {
                    "success": {
                        "target": 1,
                        "goal": 1,
                        "gripper": 1,
                        "distractor": 0,
                    },
                    "failure": {
                        "target": 1,
                        "goal": 0,
                        "gripper": 0,
                        "distractor": 0,
                    },
                },
            }
        ]
    )

    assert metrics["behavior/low_motion_failure_rate"] == 0.5
    assert metrics["behavior/object_metrics_available_rate"] == 0.5
    assert metrics["behavior/collision_rate"] == 0.5
    assert metrics["behavior/collision_count_mean"] == 1.0
    assert metrics["behavior/action_delta_mean"] == 2.0
    assert math.isclose(metrics["behavior/inference_latency_mean"], 0.2)
    assert metrics["behavior/object_trace_target_rate"] == 1.0
    assert metrics["behavior/object_trace_goal_rate"] == 0.5
    assert metrics["behavior/object_trace_gripper_rate"] == 0.5
    assert metrics["behavior/object_trace_distractor_rate"] == 0.0
    assert metrics["behavior/success/episode_count"] == 1.0
    assert metrics["behavior/failure/episode_count"] == 1.0
    assert metrics["behavior/success/action_delta_mean"] == 1.0
    assert metrics["behavior/failure/action_delta_mean"] == 3.0
    assert metrics["behavior/success/low_motion_failure_rate"] == 0.0
    assert metrics["behavior/failure/low_motion_failure_rate"] == 1.0
    assert metrics["behavior/success/object_metrics_available_rate"] == 1.0
    assert metrics["behavior/failure/object_metrics_available_rate"] == 0.0
    assert metrics["behavior/success/collision_rate"] == 0.0
    assert metrics["behavior/failure/collision_rate"] == 1.0
    assert metrics["behavior/success/collision_count_mean"] == 0.0
    assert metrics["behavior/failure/collision_count_mean"] == 2.0
    assert metrics["behavior/success/inference_latency_mean"] == 0.1
    assert metrics["behavior/failure/inference_latency_mean"] == 0.3
    assert metrics["behavior/success/object_trace_target_rate"] == 1.0
    assert metrics["behavior/failure/object_trace_goal_rate"] == 0.0


def test_recorder_disabled_has_no_side_effects(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {"enabled": False, "output_dir": str(tmp_path)},
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=2,
        env_type="libero",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.zeros((1, 2, 1)),
        terminations=np.array([[False, True]]),
        infos_list=[{}, {"episode": {"success": np.array([1.0])}}],
        latencies_s=[0.01],
    )

    assert completed == []
    assert recorder.summary()["episode_count"] == 0
    assert not (tmp_path / "episodes.jsonl").exists()
    assert not (tmp_path / "traces").exists()


def test_recorder_enabled_writes_episode_record_and_trace(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": True,
            "output_dir": str(tmp_path),
            "object_metrics": False,
            "window_size": 2,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=2,
        env_type="libero",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0]]]),
        terminations=np.array([[False, True]]),
        infos_list=[{}, {"episode": {"success": np.array([1.0])}}],
        latencies_s=[0.02],
    )

    assert len(completed) == 1
    record = completed[0]
    assert record["behavior_metrics"]["action_delta_mean"] == 1.0
    assert record["behavior_trace_path"] == "traces/rank0_stage0_env0_ep000001.npz"
    assert record["object_metrics_available"] is False

    jsonl_path = tmp_path / "episodes.jsonl"
    assert jsonl_path.exists()
    saved_record = json.loads(jsonl_path.read_text().strip())
    assert saved_record["behavior_metrics"]["action_delta_mean"] == 1.0

    trace_path = tmp_path / record["behavior_trace_path"]
    assert trace_path.exists()
    trace = np.load(trace_path)
    assert trace["actions"].shape == (2, 1)
    assert trace["query_steps"].tolist() == [0]


def test_recorder_records_collision_metrics_without_trace_files(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": True,
            "write_trace_files": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
            "action_metrics": False,
            "runtime_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=3,
        env_type="libero",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0], [2.0]]]),
        episode_ends=np.array([[False, True, False]]),
        infos_list=[
            {
                "collision": [False],
                "collision_count": [0],
                "collision_events": [[]],
            },
            {
                "episode": {"success_at_end": np.array([1.0])},
                "collision": [True],
                "collision_count": [1],
                "collision_events": [
                    [
                        {
                            "step": 2,
                            "body1": "robot0_gripper",
                            "body2": "table",
                            "body1_type": "robot",
                            "body2_type": "fixture",
                        }
                    ]
                ],
            },
            {
                "collision": [True],
                "collision_count": [1],
                "collision_events": [
                    [
                        {
                            "step": 3,
                            "body1": "robot0_gripper",
                            "body2": "wall",
                            "body1_type": "robot",
                            "body2_type": "fixture",
                        }
                    ]
                ],
            },
        ],
    )

    assert len(completed) == 1
    record = completed[0]
    assert record["behavior_trace_path"] is None
    assert record["behavior_metrics"]["collision"] == 1.0
    assert record["behavior_metrics"]["collision_count_mean"] == 1.0
    assert record["behavior_metrics"]["collision_step_rate"] == 0.5
    assert record["collision"] is True
    assert record["collision_count"] == 1
    assert record["raw_collision_count"] == 1
    assert record["collision_events"][0]["body2"] == "table"
    assert not (tmp_path / "traces").exists()

    jsonl_path = tmp_path / "episodes.jsonl"
    saved_record = json.loads(jsonl_path.read_text().strip())
    assert saved_record["collision_count"] == 1
    assert saved_record["behavior_trace_path"] is None

    summary = recorder.summary()
    assert summary["metric_values"]["collision"] == [1.0]
    assert summary["outcome_metric_values"]["success"]["collision"] == [1.0]


def test_recorder_keeps_robotwin_filtered_collision_events(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
            "action_metrics": False,
            "runtime_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=1,
        env_type="robotwin",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0]]]),
        episode_ends=np.array([[True]]),
        infos_list=[
            {
                "episode": {"success_at_end": np.array([0.0])},
                "collision": [True],
                "collision_count": [1],
                "all_contact_events": [
                    [
                        {
                            "step": 1,
                            "body1": "021_cup",
                            "body2": "003_plate",
                            "body1_type": "target",
                            "body2_type": "goal",
                        },
                        {
                            "step": 1,
                            "body1": "fl_link1",
                            "body2": "table",
                            "body1_type": "robot",
                            "body2_type": "scene",
                        },
                    ]
                ],
                "collision_events": [
                    [
                        {
                            "step": 1,
                            "body1": "fl_link1",
                            "body2": "table",
                            "body1_type": "robot",
                            "body2_type": "scene",
                        }
                    ]
                ],
            }
        ],
    )

    assert completed[0]["behavior_metrics"]["collision"] == 1.0
    assert completed[0]["collision_count"] == 1
    assert completed[0]["raw_collision_count"] == 2
    assert completed[0]["unique_contact_count"] == 2
    assert completed[0]["collision_events"][0]["body2"] == "table"
    assert len(completed[0]["all_contact_events"]) == 2
    summary = recorder.summary()
    assert summary["outcome_metric_values"]["failure"]["collision"] == [1.0]


def test_recorder_uses_robotwin_entity_ids_and_control_step_denominator(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
            "action_metrics": False,
            "runtime_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=1,
        env_type="robotwin",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0]]]),
        episode_ends=np.array([[True]]),
        infos_list=[
            {
                "episode": {"success_at_end": np.array([0.0])},
                "collision": [True],
                "collision_count": [2],
                "collision_control_steps": [4],
                "collision_events": [
                    [
                        {
                            "step": 1,
                            "control_step": 1,
                            "body1": "base",
                            "body2": "table",
                            "body1_entity_id": 11,
                            "body2_entity_id": 1,
                            "body1_type": "distractor",
                            "body2_type": "scene",
                        },
                        {
                            "step": 2,
                            "control_step": 2,
                            "body1": "base",
                            "body2": "table",
                            "body1_entity_id": 12,
                            "body2_entity_id": 1,
                            "body1_type": "distractor",
                            "body2_type": "scene",
                        },
                    ]
                ],
            }
        ],
    )

    record = completed[0]
    assert record["collision_count"] == 2
    assert record["raw_collision_count"] == 2
    assert record["behavior_metrics"]["collision_step_rate"] == 0.5


def test_recorder_non_autoreset_filters_post_done_pseudo_episodes(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=2,
        env_type="libero",
    )

    first = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0]]]),
        episode_ends=np.array([[False, True]]),
        infos_list=[{}, {"episode": {"success": np.array([1.0])}}],
        auto_reset=False,
    )
    second = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[2.0], [3.0]]]),
        episode_ends=np.array([[True, False]]),
        infos_list=[{"episode": {"success": np.array([1.0])}}, {}],
        auto_reset=False,
    )

    assert len(first) == 1
    assert second == []
    assert recorder.summary()["episode_count"] == 1


def test_recorder_uses_episode_end_step_for_success_and_length(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=3,
        env_type="libero",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0], [2.0]]]),
        episode_ends=np.array([[False, True, False]]),
        infos_list=[
            {"episode": {"success_at_end": np.array([0.0])}},
            {"episode": {"success_at_end": np.array([1.0])}},
            {"episode": {"success_at_end": np.array([0.0])}},
        ],
        auto_reset=True,
    )

    assert len(completed) == 1
    assert completed[0]["success"] == 1.0
    assert completed[0]["episode_length"] == 2


def test_recorder_splits_metrics_by_success_and_failure(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
            "window_size": 2,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=2,
        env_type="libero",
    )

    recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0]]]),
        episode_ends=np.array([[False, True]]),
        infos_list=[{}, {"episode": {"success_at_end": np.array([1.0])}}],
        latencies_s=[0.1],
    )
    recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [3.0]]]),
        episode_ends=np.array([[False, True]]),
        infos_list=[{}, {"episode": {"success_at_end": np.array([0.0])}}],
        latencies_s=[0.3],
    )

    summary = recorder.summary()

    assert summary["outcome_episode_counts"] == {"success": 1, "failure": 1}
    assert summary["outcome_metric_values"]["success"]["action_delta_mean"] == [1.0]
    assert summary["outcome_metric_values"]["failure"]["action_delta_mean"] == [3.0]
    assert summary["outcome_latencies_s"]["success"] == [0.1]
    assert summary["outcome_latencies_s"]["failure"] == [0.3]


def test_recorder_closes_after_behavior_done_until_real_reset(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=2,
        env_type="libero",
    )

    first = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0]]]),
        terminations=np.array([[False, False]]),
        truncations=np.array([[False, False]]),
        episode_ends=np.array([[False, True]]),
        infos_list=[
            {"episode": {"success_at_end": np.array([0.0])}},
            {"episode": {"success_at_end": np.array([1.0])}},
        ],
        auto_reset=True,
        close_after_done=True,
    )
    ignored = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[2.0], [3.0]]]),
        terminations=np.array([[False, False]]),
        truncations=np.array([[False, False]]),
        episode_ends=np.array([[False, False]]),
        infos_list=[{}, {}],
        auto_reset=True,
        close_after_done=True,
    )
    reopened = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[4.0], [5.0]]]),
        terminations=np.array([[False, False]]),
        truncations=np.array([[False, True]]),
        episode_ends=np.array([[False, False]]),
        infos_list=[{}, {}],
        auto_reset=True,
        close_after_done=True,
    )
    second = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[6.0], [7.0]]]),
        episode_ends=np.array([[False, True]]),
        infos_list=[
            {"episode": {"success_at_end": np.array([0.0])}},
            {"episode": {"success_at_end": np.array([1.0])}},
        ],
        auto_reset=True,
        close_after_done=True,
    )

    assert len(first) == 1
    assert ignored == []
    assert reopened == []
    assert len(second) == 1
    assert recorder.summary()["episode_count"] == 2


def test_recorder_falls_back_to_truncation_when_episode_ends_are_false(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=3,
        env_type="libero",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0], [1.0], [2.0]]]),
        terminations=np.array([[False, False, False]]),
        truncations=np.array([[False, False, True]]),
        episode_ends=np.array([[False, False, False]]),
        infos_list=[{}, {}, {}],
        auto_reset=True,
        close_after_done=True,
    )

    assert len(completed) == 1
    assert completed[0]["success"] == 0.0
    assert completed[0]["episode_length"] == 3


class _FakeVectorChild:
    pass


class _FakeMetadataEnv:
    def __init__(self):
        self.task_ids = np.array([3])
        self.task_descriptions = ["put the bowl on the plate"]
        self.cfg = {"task_suite_name": "libero_goal"}
        self.env = _FakeVectorChild()


def test_recorder_metadata_prefers_outer_env_with_task_fields(tmp_path):
    recorder = BehaviorDiagnosticsRecorder(
        {
            "enabled": True,
            "save_episode_records": False,
            "output_dir": str(tmp_path),
            "object_metrics": False,
        },
        worker_rank=0,
        num_stages=1,
        num_envs_per_stage=1,
        horizon=1,
        env_type="libero",
    )

    completed = recorder.record_chunk(
        stage_id=0,
        chunk_actions=np.array([[[0.0]]]),
        episode_ends=np.array([[True]]),
        infos_list=[{"episode": {"success": np.array([1.0])}}],
        env=_FakeMetadataEnv(),
        auto_reset=False,
    )

    assert completed[0]["task_id"] == 3
    assert completed[0]["task_key"] == "libero_goal_task_3"
    assert completed[0]["task_description"] == "put the bowl on the plate"


class _FakeLiberoInnerEnv:
    def __init__(self):
        self.parsed_problem = {
            "goal_state": [["on", "bowl_1", "plate_1"]],
        }
        self.objects_dict = {
            "bowl_1": object(),
            "plate_1": object(),
            "cream_cheese_1": object(),
        }


class _FakeLiberoWrapper:
    def __init__(self):
        self.env = _FakeLiberoInnerEnv()


class _FakeLiberoUnwrappedWrapper:
    def __init__(self):
        self.unwrapped = _FakeLiberoInnerEnv()


def test_libero_worker_object_info_from_obs_positions():
    from rlinf.envs.libero.venv import _extract_libero_behavior_object_info

    obs = {
        "bowl_1_pos": np.array([0.0, 0.0, 0.1]),
        "plate_1_pos": np.array([1.0, 0.0, 0.1]),
        "cream_cheese_1_pos": np.array([2.0, 0.0, 0.1]),
        "robot0_eef_pos": np.array([-1.0, 0.0, 0.2]),
    }

    info = _extract_libero_behavior_object_info(_FakeLiberoWrapper(), obs)

    assert np.allclose(info["target_position"], [0.0, 0.0, 0.1])
    assert np.allclose(info["goal_position"], [1.0, 0.0, 0.1])
    assert np.allclose(info["gripper_position"], [-1.0, 0.0, 0.2])
    assert info["distractor_positions"].shape == (1, 3)
    assert np.allclose(info["distractor_positions"][0], [2.0, 0.0, 0.1])
    assert info["behavior_object_source"] == "on"


def test_libero_worker_object_info_from_unwrapped_chain():
    from rlinf.envs.libero.venv import _extract_libero_behavior_object_info

    obs = {
        "bowl_1_pos": np.array([0.0, 0.0, 0.1]),
        "plate_1_pos": np.array([1.0, 0.0, 0.1]),
    }

    info = _extract_libero_behavior_object_info(_FakeLiberoUnwrappedWrapper(), obs)

    assert np.allclose(info["target_position"], [0.0, 0.0, 0.1])
    assert np.allclose(info["goal_position"], [1.0, 0.0, 0.1])
    assert info["behavior_object_source"] == "on"


def test_libero_worker_object_info_target_only_for_non_position_goals():
    from rlinf.envs.libero.venv import _extract_libero_behavior_object_info

    wrapper = _FakeLiberoWrapper()
    wrapper.env.parsed_problem = {"goal_state": [["open", "drawer_1"]]}
    wrapper.env.objects_dict = {"drawer_1": object()}
    obs = {
        "drawer_1_pos": np.array([0.2, 0.3, 0.4]),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
    }

    info = _extract_libero_behavior_object_info(wrapper, obs)

    assert np.allclose(info["target_position"], [0.2, 0.3, 0.4])
    assert np.allclose(info["gripper_position"], [0.1, 0.2, 0.3])
    assert "goal_position" not in info
    assert info["behavior_object_source"] == "open"



def test_eval_collision_artifacts_still_record_environment_events(tmp_path):
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from rlinf.workers.env.env_worker import EnvWorker
    cfg = OmegaConf.create({"runner": {"logger": {"log_path": str(tmp_path)}},
                           "env": {"eval": {"env_type": "robotwin", "video_cfg": {
                               "video_base_dir": str(tmp_path / "videos"), "save_episode_clips": False}}},
                           "episode_video_log": {"save_eval_full_trajectory": True}})
    worker = SimpleNamespace(cfg=cfg, _get_eval_episode_full_video_path=lambda **kw: str(tmp_path / "eval.mp4"))
    event = {"body1": "robot", "body2": "table", "body1_type": "robot", "body2_type": "object"}
    EnvWorker._save_eval_collision_artifacts(worker, [
        {"env_id": 0, "task_id": 0, "success": True, "collision_events": [event], "frames": []}])
    record = json.loads((tmp_path / "collision_eval/collisions.jsonl").read_text())
    assert record["collision_count"] == 1
    assert record["collision"] is True
    assert record["collision_events"][0]["body2"] == "table"
