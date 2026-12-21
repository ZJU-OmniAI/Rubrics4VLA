# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Behavioral rollout diagnostics for embodied evaluation."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any

import numpy as np

from rlinf.utils.libero_collision import classify_unique_collision_events

try:
    import torch
except ImportError:  # pragma: no cover - torch is normally available in RLinf.
    torch = None


_EPS = 1.0e-8
_OUTCOME_BUCKETS = ("success", "failure")
_RUNTIME_METRIC_KEYS = {
    "inference_latency_mean",
    "inference_latency_p50",
    "inference_latency_p95",
}
_RATE_RENAMES = {
    "low_motion_failure": "low_motion_failure_rate",
    "object_metrics_available": "object_metrics_available_rate",
    "collision": "collision_rate",
}
_OBJECT_TRACE_KEYS = ("target", "goal", "gripper", "distractor", "stage_flags")
_METAWORLD_TASK_METRIC_KEYS = (
    "near_object",
    "grasp_success",
    "grasp_reward",
    "in_place_reward",
    "obj_to_target",
    "unscaled_reward",
)


def behavior_diagnostics_output_dir(base_output_dir: str, eval_step: int | str | None) -> str:
    if eval_step is None:
        return base_output_dir
    step_name = str(eval_step).replace(os.sep, "_")
    if os.altsep is not None:
        step_name = step_name.replace(os.altsep, "_")
    return os.path.join(base_output_dir, f"eval_step_{step_name}")


def _cfg_get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        try:
            return cfg.get(key, default)
        except Exception:
            pass
    return getattr(cfg, key, default)


def _to_numpy(value: Any, *, dtype=np.float64) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=dtype)
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if dtype is not None and arr.size > 0:
        arr = arr.astype(dtype, copy=False)
    return arr


def _finite_or_nan(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else float("nan")


def _nanmean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).any():
        return float("nan")
    return float(np.nanmean(values))


def _normalize_actions(actions: np.ndarray, action_scale: Any) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[:, None]
    if actions.size == 0:
        return actions.reshape(0, actions.shape[-1] if actions.ndim > 1 else 1)

    if action_scale is None:
        scale = np.ones((actions.shape[-1],), dtype=np.float64)
    else:
        scale = np.asarray(action_scale, dtype=np.float64)
        if scale.ndim == 0:
            scale = np.full((actions.shape[-1],), float(scale), dtype=np.float64)
        scale = np.broadcast_to(scale, (actions.shape[-1],)).astype(np.float64)
        scale = np.where(np.abs(scale) < _EPS, 1.0, scale)
    return actions / scale


def _mean_l2(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    if values.ndim == 1:
        values = values[:, None]
    return float(np.linalg.norm(values, axis=-1).mean())


def compute_action_metrics(
    actions: Any,
    query_steps: Any,
    *,
    action_scale: Any = None,
    window_size: int = 5,
    low_motion_threshold: float = 0.01,
    success: float | bool = 0.0,
    horizon: int = 1,
) -> dict[str, float]:
    """Compute episode-level action dynamics diagnostics.

    Args:
        actions: Executed action stream with shape ``[T, action_dim]``.
        query_steps: Low-level action indices where a new policy query/chunk begins.
        action_scale: Optional scalar or per-dimension normalizer.
        window_size: Sliding-window size for local action variation.
        low_motion_threshold: Threshold for failed low-motion episodes.
        success: Episode success flag.
        horizon: Policy chunk horizon.

    Returns:
        Metrics without the ``behavior/`` logging prefix.
    """

    actions_np = _normalize_actions(_to_numpy(actions), action_scale)
    if actions_np.ndim != 2:
        actions_np = actions_np.reshape(actions_np.shape[0], -1)
    n_steps = int(actions_np.shape[0])
    horizon = max(1, int(horizon or 1))
    window_size = max(1, int(window_size or 1))

    metrics = {
        "action_magnitude_mean": _mean_l2(actions_np),
        "action_delta_mean": float("nan"),
        "action_acceleration_mean": float("nan"),
        "action_jerk_mean": float("nan"),
        "action_window_std_mean": float("nan"),
        "chunk_boundary_jump_mean": float("nan"),
        "chunk_boundary_jump_sqrt_h_mean": float("nan"),
        "boundary_to_non_boundary_ratio": float("nan"),
        "low_motion_failure": 0.0,
    }

    if n_steps >= 2:
        delta = np.diff(actions_np, n=1, axis=0)
        delta_norm = np.linalg.norm(delta, axis=-1)
        metrics["action_delta_mean"] = float(delta_norm.mean())
        metrics["low_motion_failure"] = float(
            float(success) <= 0.0 and float(delta_norm.mean()) < low_motion_threshold
        )

        query_steps_np = _to_numpy(query_steps, dtype=np.int64).reshape(-1)
        boundary_values = []
        non_boundary_values = []
        query_step_set = set()
        for step in query_steps_np.tolist():
            step = int(step)
            if 0 < step < n_steps:
                query_step_set.add(step)
                boundary_values.append(float(np.linalg.norm(actions_np[step] - actions_np[step - 1])))
        for step in range(1, n_steps):
            if step not in query_step_set:
                non_boundary_values.append(float(np.linalg.norm(actions_np[step] - actions_np[step - 1])))
        if boundary_values:
            boundary_mean = float(np.mean(boundary_values))
            metrics["chunk_boundary_jump_mean"] = boundary_mean
            metrics["chunk_boundary_jump_sqrt_h_mean"] = boundary_mean / math.sqrt(horizon)
            if non_boundary_values:
                metrics["boundary_to_non_boundary_ratio"] = boundary_mean / (
                    float(np.mean(non_boundary_values)) + _EPS
                )

    if n_steps >= 3:
        acceleration = np.diff(actions_np, n=2, axis=0)
        metrics["action_acceleration_mean"] = _mean_l2(acceleration)

    if n_steps >= 4:
        jerk = np.diff(actions_np, n=3, axis=0)
        metrics["action_jerk_mean"] = _mean_l2(jerk)

    if n_steps >= window_size:
        window_values = []
        for end_idx in range(window_size, n_steps + 1):
            window = actions_np[end_idx - window_size : end_idx]
            window_values.append(float(np.linalg.norm(np.std(window, axis=0))))
        metrics["action_window_std_mean"] = float(np.mean(window_values))

    return metrics


def compute_runtime_metrics(latencies_s: Any) -> dict[str, float]:
    """Compute runtime diagnostics from policy-query latencies."""

    latencies = _to_numpy(latencies_s, dtype=np.float64).reshape(-1)
    latencies = latencies[np.isfinite(latencies)]
    if latencies.size == 0:
        return {
            "inference_latency_mean": float("nan"),
            "inference_latency_p50": float("nan"),
            "inference_latency_p95": float("nan"),
        }
    return {
        "inference_latency_mean": float(np.mean(latencies)),
        "inference_latency_p50": float(np.percentile(latencies, 50)),
        "inference_latency_p95": float(np.percentile(latencies, 95)),
    }


def compute_collision_metrics(
    collision_trace: dict[str, Any] | None,
) -> dict[str, float]:
    """Compute episode-level collision diagnostics from env info events."""

    if not collision_trace:
        return {
            "collision": 0.0,
            "collision_count_mean": 0.0,
            "collision_step_rate": float("nan"),
        }

    count = int(collision_trace.get("collision_count", 0) or 0)
    steps = int(collision_trace.get("steps", 0) or 0)
    collision_steps = int(collision_trace.get("collision_steps", 0) or 0)
    return {
        "collision": float(count > 0),
        "collision_count_mean": float(count),
        "collision_step_rate": (
            float(collision_steps) / float(steps) if steps > 0 else float("nan")
        ),
    }


def _optional_positions(trace: dict[str, Any], key: str) -> np.ndarray | None:
    value = trace.get(key)
    if value is None:
        return None
    arr = _to_numpy(value, dtype=np.float64)
    if arr.size == 0:
        return None
    return arr


def compute_object_metrics(object_trace: dict[str, Any] | None) -> dict[str, float]:
    """Compute target/distractor object diagnostics when object traces are available."""

    metrics = {
        "object_metrics_available": 0.0,
        "object_target_progress_mean": float("nan"),
        "object_progress_auc_mean": float("nan"),
        "object_progress_reversals_mean": float("nan"),
        "object_target_path_length_mean": float("nan"),
        "object_target_directness_mean": float("nan"),
        "object_wrong_motion_mean": float("nan"),
        "object_wrong_path_mean": float("nan"),
        "gripper_target_distance_initial_mean": float("nan"),
        "gripper_target_distance_final_mean": float("nan"),
        "gripper_target_distance_min_mean": float("nan"),
        "gripper_target_progress_mean": float("nan"),
        "gripper_path_length_mean": float("nan"),
        "interaction_jitter_amplification": float("nan"),
    }
    if not object_trace:
        return metrics

    target = _optional_positions(object_trace, "target_positions")
    if target is not None:
        target = target.reshape(target.shape[0], -1)
        if target.shape[0] >= 2:
            steps = np.linalg.norm(np.diff(target, axis=0), axis=-1)
            path_length = float(np.sum(steps))
            net_displacement = float(np.linalg.norm(target[-1] - target[0]))
            metrics["object_target_path_length_mean"] = path_length
            metrics["object_target_directness_mean"] = net_displacement / (
                path_length + _EPS
            )
            metrics["object_metrics_available"] = 1.0

    target_for_gripper = target
    goal = _optional_positions(object_trace, "goal_positions")
    if target is not None and goal is not None:
        target_for_goal = target
        if goal.ndim == 1:
            goal = np.broadcast_to(goal.reshape(1, -1), target_for_goal.shape)
        else:
            goal = goal.reshape(goal.shape[0], -1)
            n = min(target_for_goal.shape[0], goal.shape[0])
            target_for_goal = target_for_goal[:n]
            goal = goal[:n]

        if target_for_goal.shape[0] >= 1 and target_for_goal.shape[-1] == goal.shape[-1]:
            dist = np.linalg.norm(target_for_goal - goal, axis=-1)
            d0 = float(dist[0])
            initial_target = _optional_positions(object_trace, "initial_target_positions")
            initial_goal = _optional_positions(object_trace, "initial_goal_positions")
            if initial_target is not None and initial_goal is not None:
                initial_target = initial_target.reshape(-1, target_for_goal.shape[-1])[0]
                initial_goal = initial_goal.reshape(-1, goal.shape[-1])[0]
                d0 = float(np.linalg.norm(initial_target - initial_goal))
            metrics["object_target_progress_mean"] = float(d0 - float(dist[-1]))
            metrics["object_progress_auc_mean"] = float(np.mean((d0 - dist) / (d0 + _EPS)))
            if dist.shape[0] >= 2:
                metrics["object_progress_reversals_mean"] = float(
                    np.sum(dist[1:] > dist[:-1] + 1.0e-6)
                )
            metrics["object_metrics_available"] = 1.0

    distractors = _optional_positions(object_trace, "distractor_positions")
    if distractors is not None:
        if distractors.ndim == 2:
            distractors = distractors[:, None, :]
        if distractors.ndim >= 3 and distractors.shape[0] >= 2 and distractors.shape[1] > 0:
            flat = distractors.reshape(distractors.shape[0], distractors.shape[1], -1)
            metrics["object_wrong_motion_mean"] = float(
                np.linalg.norm(flat[-1] - flat[0], axis=-1).mean()
            )
            metrics["object_wrong_path_mean"] = float(
                np.linalg.norm(np.diff(flat, axis=0), axis=-1).sum(axis=0).mean()
            )
            metrics["object_metrics_available"] = 1.0

    gripper = _optional_positions(object_trace, "gripper_positions")
    if gripper is not None:
        gripper = gripper.reshape(gripper.shape[0], -1)
        if gripper.shape[0] >= 2:
            metrics["gripper_path_length_mean"] = float(
                np.linalg.norm(np.diff(gripper, axis=0), axis=-1).sum()
            )
            metrics["object_metrics_available"] = 1.0
        if target_for_gripper is not None:
            n = min(gripper.shape[0], target_for_gripper.shape[0])
            gripper_aligned = gripper[:n]
            target_aligned = target_for_gripper[:n]
            if n >= 1 and gripper_aligned.shape[-1] == target_aligned.shape[-1]:
                if n >= 3:
                    object_jitter = _mean_l2(np.diff(target_aligned, n=2, axis=0))
                    gripper_jitter = _mean_l2(np.diff(gripper_aligned, n=2, axis=0))
                    # A static target has zero jitter; a moving target with a
                    # zero-jitter gripper has an undefined ratio, reported as NaN.
                    if object_jitter == 0.0:
                        metrics["interaction_jitter_amplification"] = 0.0
                    elif gripper_jitter > _EPS:
                        metrics["interaction_jitter_amplification"] = object_jitter / gripper_jitter
                dist = np.linalg.norm(gripper_aligned - target_aligned, axis=-1)
                metrics["gripper_target_distance_initial_mean"] = float(dist[0])
                metrics["gripper_target_distance_final_mean"] = float(dist[-1])
                metrics["gripper_target_distance_min_mean"] = float(np.min(dist))
                metrics["gripper_target_progress_mean"] = float(dist[0] - dist[-1])
                metrics["object_metrics_available"] = 1.0

    stage_flags = object_trace.get("stage_flags") or {}
    if isinstance(stage_flags, dict):
        for stage in ("grasp", "lift", "transport", "place"):
            values = stage_flags.get(stage)
            if values is None:
                continue
            arr = _to_numpy(values, dtype=np.float64).reshape(-1)
            if arr.size > 0:
                metrics[f"object_stage_{stage}_rate"] = float(np.any(arr > 0.5))
                metrics["object_metrics_available"] = 1.0

    return metrics


class BehaviorObjectAdapter:
    """Best-effort object-state adapter interface."""

    def extract_chunk(
        self,
        *,
        env: Any,
        infos_list: Any,
        env_id: int,
        executed_len: int,
    ) -> dict[str, Any]:
        return {}


class DefaultNoopAdapter(BehaviorObjectAdapter):
    pass


class _StandardInfoBehaviorAdapter(BehaviorObjectAdapter):
    _TARGET_KEYS = ("target_positions", "target_position", "target_pos")
    _GOAL_KEYS = ("goal_positions", "goal_position", "goal_pos")
    _GRIPPER_KEYS = ("gripper_positions", "gripper_position", "gripper_pos")
    _DISTRACTOR_KEYS = (
        "distractor_positions",
        "distractor_position",
        "wrong_object_positions",
    )

    def extract_chunk(
        self,
        *,
        env: Any,
        infos_list: Any,
        env_id: int,
        executed_len: int,
    ) -> dict[str, Any]:
        del env
        if not infos_list:
            return {}
        target = _extract_info_sequence(infos_list, self._TARGET_KEYS, env_id, executed_len)
        goal = _extract_info_sequence(infos_list, self._GOAL_KEYS, env_id, executed_len)
        gripper = _extract_info_sequence(
            infos_list,
            self._GRIPPER_KEYS,
            env_id,
            executed_len,
        )
        distractors = _extract_info_sequence(
            infos_list,
            self._DISTRACTOR_KEYS,
            env_id,
            executed_len,
            preserve_unbatched_matrix=True,
        )
        trace = {}
        for name in ("target", "goal"):
            initial = _extract_info_sequence(
                infos_list,
                (f"initial_{name}_positions", f"initial_{name}_position"),
                env_id,
                executed_len,
            )
            if initial is not None:
                trace[f"initial_{name}_positions"] = initial[:1]
        if target is not None:
            trace["target_positions"] = target
        if goal is not None:
            trace["goal_positions"] = goal
        if gripper is not None:
            trace["gripper_positions"] = gripper
        if distractors is not None:
            trace["distractor_positions"] = distractors
        stage_flags = _extract_stage_flags(infos_list, env_id, executed_len)
        if stage_flags:
            trace["stage_flags"] = stage_flags
        return trace


class LiberoBehaviorAdapter(_StandardInfoBehaviorAdapter):
    """LIBERO adapter.

    LIBERO versions expose object state differently, so v1 accepts standard object
    trace keys from ``info`` and otherwise falls back to unavailable metrics.
    """


class RoboTwinBehaviorAdapter(_StandardInfoBehaviorAdapter):
    """RoboTwin adapter reading standard object trace fields emitted by RoboTwinEnv."""


class MetaWorldBehaviorAdapter(_StandardInfoBehaviorAdapter):
    """MetaWorld adapter reading MuJoCo state fields emitted by MetaWorldEnv."""

    def extract_chunk(
        self,
        *,
        env: Any,
        infos_list: Any,
        env_id: int,
        executed_len: int,
    ) -> dict[str, Any]:
        trace = super().extract_chunk(
            env=env,
            infos_list=infos_list,
            env_id=env_id,
            executed_len=executed_len,
        )
        task_metrics = {}
        for key in _METAWORLD_TASK_METRIC_KEYS:
            values = _extract_scalar_sequence(
                infos_list,
                key,
                env_id,
                executed_len,
            )
            if values is not None:
                task_metrics[key] = values
        if task_metrics:
            trace["task_metrics"] = task_metrics
        return trace


class ManiSkillBehaviorAdapter(DefaultNoopAdapter):
    pass


def make_behavior_object_adapter(env_type: str | None) -> BehaviorObjectAdapter:
    env_type = str(env_type or "").lower()
    if "libero" in env_type:
        return LiberoBehaviorAdapter()
    if "robotwin" in env_type:
        return RoboTwinBehaviorAdapter()
    if "metaworld" in env_type:
        return MetaWorldBehaviorAdapter()
    if "maniskill" in env_type:
        return ManiSkillBehaviorAdapter()
    return DefaultNoopAdapter()


def _extract_info_sequence(
    infos_list: Any,
    keys: tuple[str, ...],
    env_id: int,
    executed_len: int,
    preserve_unbatched_matrix: bool = False,
) -> np.ndarray | None:
    values = []
    for step_info in list(infos_list)[:executed_len]:
        if not isinstance(step_info, dict):
            continue
        value = None
        for source in _info_sources(step_info):
            for key in keys:
                if key in source:
                    value = source[key]
                    break
            if value is not None:
                break
        if value is None:
            continue
        value = _position_value_for_env(
            value,
            env_id,
            preserve_unbatched_matrix=preserve_unbatched_matrix,
        )
        arr = _to_numpy(value, dtype=np.float64)
        if arr.size > 0:
            values.append(arr)
    if not values:
        return None
    try:
        return np.stack(values, axis=0)
    except ValueError:
        return None


def _extract_scalar_sequence(
    infos_list: Any,
    key: str,
    env_id: int,
    executed_len: int,
) -> np.ndarray | None:
    values = []
    for step_info in list(infos_list)[:executed_len]:
        if not isinstance(step_info, dict):
            continue
        value = None
        for source in _info_sources(step_info):
            if key in source:
                value = _value_for_env(source[key], env_id)
                break
        if value is None:
            continue
        arr = _to_numpy(value, dtype=np.float64).reshape(-1)
        if arr.size > 0 and math.isfinite(float(arr[0])):
            values.append(float(arr[0]))
    if not values:
        return None
    return np.asarray(values, dtype=np.float64)


def _info_sources(step_info: dict[str, Any]) -> list[dict[str, Any]]:
    sources = [step_info]
    episode_info = step_info.get("episode")
    if isinstance(episode_info, dict):
        sources.append(episode_info)
    final_info = step_info.get("final_info")
    if isinstance(final_info, dict):
        sources.append(final_info)
        final_episode = final_info.get("episode")
        if isinstance(final_episode, dict):
            sources.append(final_episode)
    return sources


def _extract_stage_flags(
    infos_list: Any,
    env_id: int,
    executed_len: int,
) -> dict[str, np.ndarray]:
    values_by_stage: dict[str, list[float]] = defaultdict(list)
    if not infos_list:
        return {}
    for step_info in list(infos_list)[:executed_len]:
        if not isinstance(step_info, dict):
            continue
        flags = None
        for source in _info_sources(step_info):
            maybe_flags = _value_for_env(source.get("stage_flags"), env_id)
            if isinstance(maybe_flags, dict):
                flags = maybe_flags
                break
        if not isinstance(flags, dict):
            continue
        for stage, values in flags.items():
            value = _value_for_env(values, env_id)
            if value is None:
                continue
            arr = _to_numpy(value, dtype=np.float64).reshape(-1)
            if arr.size > 0:
                values_by_stage[str(stage)].append(float(arr[0]))
    return {
        stage: np.asarray(values, dtype=np.float64)
        for stage, values in values_by_stage.items()
        if values
    }


def _extract_collision_trace(
    infos_list: Any,
    env_id: int,
    executed_len: int,
) -> dict[str, Any]:
    trace = {
        "raw_events": [],
        "all_contact_events": [],
        "fallback_count": 0,
        "collision_steps": 0,
        "steps": 0,
    }
    if not infos_list:
        return trace

    for step_info in list(infos_list)[:executed_len]:
        if not isinstance(step_info, dict):
            continue
        trace["steps"] += 1

        source = None
        for candidate in _info_sources(step_info):
            if any(
                key in candidate
                for key in ("collision_events", "collision_count", "collision")
            ):
                source = candidate
                break
        if source is None:
            continue

        step_events = _collision_events_for_env(
            source.get("collision_events"),
            env_id,
        )
        step_all_contact_events = _collision_events_for_env(
            source.get("all_contact_events"),
            env_id,
        )
        step_count = _collision_count_for_env(source.get("collision_count"), env_id)
        step_collision = _collision_bool_for_env(source.get("collision"), env_id)
        control_steps = _collision_count_for_env(
            source.get("collision_control_steps"),
            env_id,
        )

        if step_events:
            trace["raw_events"].extend(step_events)
        if step_all_contact_events:
            trace["all_contact_events"].extend(step_all_contact_events)
        if step_count is not None:
            trace["fallback_count"] += max(0, int(step_count))
        elif step_events:
            trace["fallback_count"] += len(step_events)
        elif step_collision:
            trace["fallback_count"] += 1

        if step_collision or step_events or (step_count is not None and step_count > 0):
            trace["collision_steps"] += 1
        if control_steps is not None and control_steps > 0:
            trace["steps"] += max(0, int(control_steps)) - 1

    return trace


def _collision_events_for_env(value: Any, env_id: int) -> list[dict[str, Any]]:
    if value is None:
        return []
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            value = value.item()
        elif value.dtype == object:
            value = value.tolist()
        elif value.shape[0] > env_id:
            value = value[env_id]
        elif value.shape[0] > 0:
            value = value[0]
        else:
            return []
    if isinstance(value, dict):
        return [_jsonable_collision_event(value)]
    if isinstance(value, (list, tuple)):
        if not value:
            return []
        if all(isinstance(item, dict) for item in value):
            return [_jsonable_collision_event(item) for item in value]
        item = value[env_id] if len(value) > env_id else value[0]
        return _collision_events_for_env(item, 0)
    return []


def _collision_count_for_env(value: Any, env_id: int) -> int | None:
    value = _value_for_env(value, env_id)
    if value is None:
        return None
    try:
        arr = np.asarray(value).reshape(-1)
    except Exception:
        return None
    if arr.size == 0:
        return None
    try:
        return int(arr[0])
    except (TypeError, ValueError):
        return None


def _collision_bool_for_env(value: Any, env_id: int) -> bool:
    value = _value_for_env(value, env_id)
    if value is None:
        return False
    try:
        arr = np.asarray(value).reshape(-1)
    except Exception:
        return bool(value)
    if arr.size == 0:
        return False
    return bool(arr[0])


def _jsonable_collision_event(event: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): _jsonable_collision_value(value)
        for key, value in event.items()
    }


def _jsonable_collision_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _value_for_env(value: Any, env_id: int) -> Any:
    if value is None:
        return None
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.shape[0] > env_id:
            return value[env_id]
        return value[0] if value.shape[0] > 0 else None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        if len(value) > env_id:
            return value[env_id]
        return value[0]
    return value


def _position_value_for_env(
    value: Any,
    env_id: int,
    preserve_unbatched_matrix: bool = False,
) -> Any:
    """Extract one env's value while preserving unbatched position vectors."""

    if value is None:
        return None
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.ndim == 1 and value.size in {2, 3, 4, 6, 7}:
            return value
        if (
            preserve_unbatched_matrix
            and value.ndim == 2
            and value.shape[-1] in {2, 3, 4, 6, 7}
        ):
            return value
        if value.shape[0] > env_id:
            return value[env_id]
        return value[0] if value.shape[0] > 0 else None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError):
            arr = None
        if (
            arr is not None
            and arr.ndim == 1
            and arr.size in {2, 3, 4, 6, 7}
            and np.issubdtype(arr.dtype, np.number)
        ):
            return value
        if (
            arr is not None
            and
            preserve_unbatched_matrix
            and arr.ndim == 2
            and arr.shape[-1] in {2, 3, 4, 6, 7}
            and np.issubdtype(arr.dtype, np.number)
        ):
            return value
        if len(value) > env_id:
            return value[env_id]
        return value[0]
    return value


class BehaviorDiagnosticsRecorder:
    """Collect and write behavior diagnostics for EnvWorker eval episodes."""

    def __init__(
        self,
        cfg: Any,
        *,
        worker_rank: int,
        num_stages: int,
        num_envs_per_stage: int,
        horizon: int,
        env_type: str,
        logger: Any = None,
    ):
        self.cfg = cfg
        self.worker_rank = int(worker_rank)
        self.num_stages = int(num_stages)
        self.num_envs_per_stage = int(num_envs_per_stage)
        self.horizon = max(1, int(horizon or 1))
        self.env_type = env_type
        self.logger = logger
        self.enabled = bool(_cfg_get(cfg, "enabled", False))
        self.save_episode_records = bool(_cfg_get(cfg, "save_episode_records", True))
        self.base_output_dir = str(_cfg_get(cfg, "output_dir", "behavior_diagnostics"))
        self.output_dir = self.base_output_dir
        self.eval_step: int | str | None = None
        self.action_metrics_enabled = bool(_cfg_get(cfg, "action_metrics", True))
        self.runtime_metrics_enabled = bool(_cfg_get(cfg, "runtime_metrics", True))
        self.object_metrics_enabled = bool(_cfg_get(cfg, "object_metrics", True))
        self.collision_metrics_enabled = bool(_cfg_get(cfg, "collision_metrics", True))
        self.collision_count_mode = _cfg_get(cfg, "collision_count_mode", "unique_pair")
        if self.collision_count_mode not in {"unique_pair", "contact_enter"}:
            raise ValueError("collision_count_mode must be unique_pair or contact_enter")
        self.collision_task_suite_name = _cfg_get(cfg, "collision_task_suite_name", None)
        self.collision_task_objects_dir = _cfg_get(cfg, "collision_task_objects_dir", None)
        self.write_trace_files = bool(_cfg_get(cfg, "write_trace_files", True))
        self.low_motion_threshold = float(_cfg_get(cfg, "low_motion_threshold", 0.01))
        self.window_size = int(_cfg_get(cfg, "window_size", 5))
        self.action_scale = _cfg_get(cfg, "action_scale", None)
        self.object_adapter = (
            make_behavior_object_adapter(env_type)
            if self.object_metrics_enabled
            else DefaultNoopAdapter()
        )
        self._warned_object_unavailable = False
        self.reset()

    def set_eval_step(self, eval_step: int | str | None) -> None:
        self.eval_step = eval_step
        self.output_dir = behavior_diagnostics_output_dir(
            self.base_output_dir,
            eval_step,
        )

    def reset(self) -> None:
        self.buffers = {
            (stage_id, env_id): self._new_buffer()
            for stage_id in range(self.num_stages)
            for env_id in range(self.num_envs_per_stage)
        }
        self.metric_values: dict[str, list[float]] = defaultdict(list)
        self.latency_values: list[float] = []
        self.episode_count = 0
        self.object_trace_episode_counts = self._new_object_trace_counts()
        self.outcome_metric_values: dict[str, dict[str, list[float]]] = {
            bucket: defaultdict(list) for bucket in _OUTCOME_BUCKETS
        }
        self.outcome_latency_values: dict[str, list[float]] = {
            bucket: [] for bucket in _OUTCOME_BUCKETS
        }
        self.outcome_episode_counts = {bucket: 0 for bucket in _OUTCOME_BUCKETS}
        self.outcome_object_trace_episode_counts = {
            bucket: self._new_object_trace_counts() for bucket in _OUTCOME_BUCKETS
        }

    def reset_episode_buffers(
        self,
        *,
        stage_id: int | None = None,
        env_ids: Any = None,
    ) -> None:
        stage_ids = range(self.num_stages) if stage_id is None else [int(stage_id)]
        if env_ids is None:
            env_id_list = list(range(self.num_envs_per_stage))
        else:
            env_id_list = [int(env_id) for env_id in np.atleast_1d(env_ids).tolist()]
        for stage in stage_ids:
            for env_id in env_id_list:
                self.buffers[(int(stage), int(env_id))] = self._new_buffer()

    def _new_buffer(self) -> dict[str, Any]:
        return {
            "actions": [],
            "query_steps": [],
            "latencies_s": [],
            "object_trace": defaultdict(list),
            "stage_flags": defaultdict(list),
            "task_metrics": defaultdict(list),
            "collision_raw_events": [],
            "collision_all_contact_events": [],
            "collision_fallback_count": 0,
            "collision_steps": 0,
            "collision_total_steps": 0,
            "closed": False,
        }

    @staticmethod
    def _new_object_trace_counts() -> dict[str, int]:
        return {key: 0 for key in _OBJECT_TRACE_KEYS}

    def record_chunk(
        self,
        *,
        stage_id: int,
        chunk_actions: Any,
        terminations: Any = None,
        truncations: Any = None,
        episode_ends: Any = None,
        infos_list: Any = None,
        env: Any = None,
        latencies_s: Any = None,
        auto_reset: bool = True,
        close_after_done: bool = False,
    ) -> list[dict[str, Any]]:
        if not self.enabled:
            return []

        actions = _to_numpy(chunk_actions, dtype=np.float64)
        if actions.ndim == 2:
            actions = actions[:, None, :]
        if actions.ndim < 3:
            return []
        batch_size, horizon = int(actions.shape[0]), int(actions.shape[1])
        done_flags = self._done_flags(
            terminations,
            truncations,
            episode_ends,
            batch_size,
            horizon,
        )
        reset_flags = self._done_flags(
            terminations,
            truncations,
            None,
            batch_size,
            horizon,
        )
        latencies = self._latencies_for_batch(latencies_s, batch_size)
        completed_records = []

        for env_id in range(batch_size):
            key = (int(stage_id), int(env_id))
            buffer = self.buffers.setdefault(key, self._new_buffer())
            if buffer.get("closed", False):
                if bool(auto_reset) and reset_flags[env_id].any():
                    self.buffers[key] = self._new_buffer()
                continue

            row_done = np.asarray(done_flags[env_id], dtype=bool)
            done_indices = np.flatnonzero(row_done)
            done = bool(done_indices.size > 0)
            reset_in_chunk = bool(reset_flags[env_id].any())
            executed_len = int(done_indices[0] + 1) if done else horizon
            executed_len = max(0, min(executed_len, horizon))
            if executed_len <= 0:
                continue

            buffer["query_steps"].append(len(buffer["actions"]))
            buffer["actions"].extend(actions[env_id, :executed_len].tolist())
            if latencies is not None and env_id < len(latencies):
                latency = float(latencies[env_id])
                if math.isfinite(latency):
                    buffer["latencies_s"].append(latency)
                    self.latency_values.append(latency)

            object_trace = self.object_adapter.extract_chunk(
                env=env,
                infos_list=infos_list,
                env_id=env_id,
                executed_len=executed_len,
            )
            self._append_object_trace(buffer, object_trace)
            if self.collision_metrics_enabled:
                self._append_collision_trace(
                    buffer,
                    _extract_collision_trace(
                        infos_list,
                        env_id,
                        executed_len,
                    ),
                )

            if done:
                success = self._extract_success(
                    infos_list,
                    env_id,
                    default=False,
                    step_index=executed_len - 1,
                )
                metadata = self._episode_metadata(
                    env,
                    env_id,
                    infos_list=infos_list,
                    step_index=executed_len - 1,
                )
                record = self._finalize_episode(
                    stage_id=int(stage_id),
                    env_id=int(env_id),
                    success=success,
                    metadata=metadata,
                    keep_closed=(
                        not bool(auto_reset)
                        or (bool(close_after_done) and not reset_in_chunk)
                    ),
                )
                completed_records.append(record)

        return completed_records

    def _done_flags(
        self,
        terminations: Any,
        truncations: Any,
        episode_ends: Any,
        batch_size: int,
        horizon: int,
    ) -> np.ndarray:
        flags = np.zeros((batch_size, horizon), dtype=bool)

        episode_end_arr = self._coerce_done_array(
            episode_ends,
            batch_size=batch_size,
            horizon=horizon,
        )
        if episode_end_arr is not None:
            flags |= episode_end_arr

        for value in (terminations, truncations):
            arr = self._coerce_done_array(
                value,
                batch_size=batch_size,
                horizon=horizon,
            )
            if arr is not None:
                flags |= arr
        return flags

    def _coerce_done_array(
        self,
        value: Any,
        *,
        batch_size: int,
        horizon: int,
    ) -> np.ndarray | None:
        if value is None:
            return None
        arr = _to_numpy(value, dtype=None)
        if arr.size == 0:
            return None
        arr = arr.astype(bool)
        if arr.ndim == 1:
            arr = arr[:, None]
        flags = np.zeros((batch_size, horizon), dtype=bool)
        rows = min(batch_size, arr.shape[0])
        cols = min(horizon, arr.shape[1])
        flags[:rows, :cols] = arr[:rows, :cols]
        return flags

    def _latencies_for_batch(self, latencies_s: Any, batch_size: int) -> np.ndarray | None:
        if latencies_s is None:
            return None
        arr = _to_numpy(latencies_s, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return None
        if arr.size == 1:
            return np.full((batch_size,), float(arr[0]), dtype=np.float64)
        if arr.size < batch_size:
            return np.pad(arr, (0, batch_size - arr.size), mode="edge")
        return arr[:batch_size]

    def _append_object_trace(self, buffer: dict[str, Any], object_trace: dict[str, Any]) -> None:
        if not object_trace:
            if self.object_metrics_enabled and not self._warned_object_unavailable:
                if self.logger is not None:
                    self.logger.warning(
                        "[BehaviorDiagnostics] object trace unavailable; "
                        "object metrics will be skipped until env infos expose standard fields"
                    )
                self._warned_object_unavailable = True
            return
        # Initial positions are separate from the post-action trace: adding a
        # reset sample to only some traces would misalign the jitter calculation.
        for key in ("initial_target_positions", "initial_goal_positions"):
            value = object_trace.get(key)
            if value is not None and not buffer["object_trace"][key]:
                arr = _to_numpy(value, dtype=np.float64)
                if arr.size:
                    buffer["object_trace"][key].extend(arr[:1].tolist())
        for key in (
            "target_positions",
            "goal_positions",
            "gripper_positions",
            "distractor_positions",
        ):
            value = object_trace.get(key)
            if value is not None:
                arr = _to_numpy(value, dtype=np.float64)
                if arr.size > 0:
                    buffer["object_trace"][key].extend(arr.tolist())
        stage_flags = object_trace.get("stage_flags") or {}
        if isinstance(stage_flags, dict):
            for stage, values in stage_flags.items():
                arr = _to_numpy(values, dtype=np.float64).reshape(-1)
                if arr.size > 0:
                    buffer["stage_flags"][stage].extend(arr.tolist())
        task_metrics = object_trace.get("task_metrics") or {}
        if isinstance(task_metrics, dict):
            for name, values in task_metrics.items():
                arr = _to_numpy(values, dtype=np.float64).reshape(-1)
                if arr.size > 0:
                    buffer["task_metrics"][name].extend(arr.tolist())

    def _append_collision_trace(
        self,
        buffer: dict[str, Any],
        collision_trace: dict[str, Any],
    ) -> None:
        if not collision_trace:
            return
        buffer["collision_raw_events"].extend(
            collision_trace.get("raw_events") or []
        )
        buffer["collision_all_contact_events"].extend(
            collision_trace.get("all_contact_events") or []
        )
        buffer["collision_fallback_count"] += int(
            collision_trace.get("fallback_count", 0) or 0
        )
        buffer["collision_steps"] += int(
            collision_trace.get("collision_steps", 0) or 0
        )
        buffer["collision_total_steps"] += int(collision_trace.get("steps", 0) or 0)

    def _extract_success(
        self,
        infos_list: Any,
        env_id: int,
        default: bool = False,
        step_index: int | None = None,
    ) -> float:
        if not infos_list:
            return float(default)
        if isinstance(infos_list, (list, tuple)):
            if not infos_list:
                return float(default)
            if step_index is None:
                info = infos_list[-1]
            else:
                idx = max(0, min(int(step_index), len(infos_list) - 1))
                info = infos_list[idx]
        else:
            info = infos_list
        sources = []
        if isinstance(info, dict) and isinstance(info.get("final_info"), dict):
            sources.append(info["final_info"])
        if isinstance(info, dict):
            sources.append(info)
        for source in sources:
            episode = source.get("episode") if isinstance(source, dict) else None
            if isinstance(episode, dict):
                for key in ("success_at_end", "success_once", "success"):
                    if key in episode:
                        value = _value_for_env(episode[key], env_id)
                        if value is not None:
                            return float(bool(np.asarray(value).reshape(-1)[0]))
            for key in ("success", "is_success"):
                if key in source:
                    value = _value_for_env(source[key], env_id)
                    if value is not None:
                        return float(bool(np.asarray(value).reshape(-1)[0]))
        return float(default)

    def _episode_metadata(
        self,
        env: Any,
        env_id: int,
        *,
        infos_list: Any = None,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        raw_env = _find_env_with_any_attr(
            env,
            ("task_ids", "task_descriptions", "task_keys"),
        ) or _unwrap_env(env)
        task_id = None
        task_description = None
        task_key = None

        # Auto-reset may already have moved raw_env to the next task.  The
        # terminal task metadata is preserved in final_info by vector envs.
        if infos_list:
            if isinstance(infos_list, (list, tuple)):
                idx = len(infos_list) - 1 if step_index is None else max(
                    0, min(int(step_index), len(infos_list) - 1)
                )
                step_info = infos_list[idx]
            else:
                step_info = infos_list
            sources = []
            if isinstance(step_info, dict):
                final_info = step_info.get("final_info")
                if isinstance(final_info, dict):
                    sources.append(final_info)
                sources.append(step_info)
            for source in sources:
                for key, target in (
                    ("task_ids", "task_id"),
                    ("task_id", "task_id"),
                    ("task_descriptions", "task_description"),
                    ("task_description", "task_description"),
                    ("task_keys", "task_key"),
                    ("task_key", "task_key"),
                ):
                    if key not in source:
                        continue
                    value = _value_for_env(source[key], env_id)
                    if value is None:
                        continue
                    if target == "task_id" and task_id is None:
                        task_id = value
                    elif target == "task_description" and task_description is None:
                        task_description = value
                    elif target == "task_key" and task_key is None:
                        task_key = value

        if task_id is None:
            task_id = _indexed_attr(raw_env, "task_ids", env_id)
        if task_description is None:
            task_description = _indexed_attr(raw_env, "task_descriptions", env_id)
        if task_key is None:
            task_key = _indexed_attr(raw_env, "task_keys", env_id)
        suite_name = _cfg_get(getattr(raw_env, "cfg", None), "task_suite_name", None)
        if task_key is None and task_id is not None:
            if suite_name:
                task_key = f"{suite_name}_task_{int(task_id)}"
        return {
            "task_key": task_key,
            "task_id": int(task_id) if task_id is not None else None,
            "task_description": task_description,
            "task_suite_name": suite_name,
        }

    def _episode_collision_trace(
        self,
        buffer: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        raw_events = list(buffer.get("collision_raw_events") or [])
        explicit_all_contact_events = list(
            buffer.get("collision_all_contact_events") or []
        )
        task_suite_name = (
            self.collision_task_suite_name
            or metadata.get("task_suite_name")
            or _suite_name_from_task_key(metadata.get("task_key"))
        )
        task_id = metadata.get("task_id")
        if raw_events:
            if "libero" in str(self.env_type or "").lower():
                all_contact_events, collision_events = classify_unique_collision_events(
                    raw_events,
                    task_suite_name=task_suite_name,
                    task_id=task_id,
                    task_objects_dir=self.collision_task_objects_dir,
                    count_contact_enters=self.collision_count_mode == "contact_enter",
                )
            else:
                collision_events = _unique_collision_events(raw_events)
                all_contact_events = (
                    _unique_collision_events(explicit_all_contact_events)
                    if explicit_all_contact_events
                    else list(collision_events)
                )
        else:
            all_contact_events = (
                _unique_collision_events(explicit_all_contact_events)
                if explicit_all_contact_events
                else []
            )
            collision_events = []

        fallback_count = int(buffer.get("collision_fallback_count", 0) or 0)
        collision_count = len(collision_events) if raw_events else fallback_count
        if raw_events:
            collision_steps = len(_collision_step_keys(collision_events))
        else:
            collision_steps = int(buffer.get("collision_steps", 0) or 0)
        return {
            "raw_events": raw_events,
            "raw_collision_count": len(all_contact_events)
            if all_contact_events
            else len(raw_events),
            "all_contact_events": all_contact_events,
            "unique_contact_count": len(all_contact_events),
            "collision_events": collision_events,
            "collision_count": int(collision_count),
            "collision_steps": int(collision_steps),
            "steps": int(buffer.get("collision_total_steps", 0) or 0),
        }

    def _finalize_episode(
        self,
        *,
        stage_id: int,
        env_id: int,
        success: float,
        metadata: dict[str, Any],
        keep_closed: bool = False,
    ) -> dict[str, Any]:
        key = (stage_id, env_id)
        buffer = self.buffers.get(key, self._new_buffer())
        actions = np.asarray(buffer["actions"], dtype=np.float64)
        query_steps = np.asarray(buffer["query_steps"], dtype=np.int64)
        latencies = np.asarray(buffer["latencies_s"], dtype=np.float64)
        object_trace = {
            trace_key: np.asarray(values, dtype=np.float64)
            for trace_key, values in buffer["object_trace"].items()
            if values
        }
        if buffer["stage_flags"]:
            object_trace["stage_flags"] = {
                stage: np.asarray(values, dtype=np.float64)
                for stage, values in buffer["stage_flags"].items()
                if values
            }
        task_metrics_trace = {
            name: np.asarray(values, dtype=np.float64)
            for name, values in buffer["task_metrics"].items()
            if values
        }
        collision_trace = self._episode_collision_trace(buffer, metadata)

        metrics = {}
        if self.action_metrics_enabled:
            metrics.update(
                compute_action_metrics(
                    actions,
                    query_steps,
                    action_scale=self.action_scale,
                    window_size=self.window_size,
                    low_motion_threshold=self.low_motion_threshold,
                    success=success,
                    horizon=self.horizon,
                )
            )
        if self.runtime_metrics_enabled:
            metrics.update(compute_runtime_metrics(latencies))
        if self.object_metrics_enabled:
            metrics.update(compute_object_metrics(object_trace))
            if "metaworld" in str(self.env_type or "").lower():
                metrics.update(compute_metaworld_task_metrics(task_metrics_trace))
        if self.collision_metrics_enabled:
            metrics.update(compute_collision_metrics(collision_trace))

        self.episode_count += 1
        if self.object_metrics_enabled:
            trace_presence = {
                "target": "target_positions" in object_trace,
                "goal": "goal_positions" in object_trace,
                "gripper": "gripper_positions" in object_trace,
                "distractor": "distractor_positions" in object_trace,
                "stage_flags": bool(object_trace.get("stage_flags")),
            }
        else:
            trace_presence = {}

        outcome_key = "success" if float(success) > 0.5 else "failure"
        self.outcome_episode_counts[outcome_key] += 1
        for value in latencies.reshape(-1):
            value = float(value)
            if math.isfinite(value):
                self.outcome_latency_values[outcome_key].append(value)
        for trace_key, present in trace_presence.items():
            if present:
                self.object_trace_episode_counts[trace_key] += 1
                self.outcome_object_trace_episode_counts[outcome_key][trace_key] += 1
        for metric_key, value in metrics.items():
            value = _finite_or_nan(value)
            if math.isfinite(value):
                self.metric_values[metric_key].append(value)
                self.outcome_metric_values[outcome_key][metric_key].append(value)

        trace_rel_path = None
        record = {
            "worker_rank": self.worker_rank,
            "stage_id": stage_id,
            "env_id": env_id,
            "task_key": metadata.get("task_key"),
            "task_id": metadata.get("task_id"),
            "task_description": metadata.get("task_description"),
            "success": float(success),
            "episode_length": int(actions.shape[0]) if actions.ndim > 0 else 0,
            "behavior_metrics": _jsonable_metrics(metrics),
            "behavior_trace_path": None,
            "object_metrics_available": bool(
                metrics.get("object_metrics_available", 0.0) > 0.5
            ),
        }
        if self.collision_metrics_enabled:
            record.update(
                {
                    "collision": bool(collision_trace.get("collision_count", 0) > 0),
                    "collision_count": int(collision_trace.get("collision_count", 0)),
                    "raw_collision_count": int(
                        collision_trace.get("raw_collision_count", 0)
                    ),
                    "unique_contact_count": int(
                        collision_trace.get("unique_contact_count", 0)
                    ),
                    "collision_events": collision_trace.get("collision_events", []),
                    "all_contact_events": collision_trace.get("all_contact_events", []),
                }
            )
        if self.save_episode_records:
            if self.write_trace_files:
                trace_rel_path = self._write_trace(
                    stage_id=stage_id,
                    env_id=env_id,
                    actions=actions,
                    query_steps=query_steps,
                    latencies=latencies,
                    object_trace=object_trace,
                    task_metrics_trace=task_metrics_trace,
                )
                record["behavior_trace_path"] = trace_rel_path
            self._write_episode_record(
                record=record,
            )

        self.buffers[key] = self._new_buffer()
        if keep_closed:
            self.buffers[key]["closed"] = True
        return record

    def _write_trace(
        self,
        *,
        stage_id: int,
        env_id: int,
        actions: np.ndarray,
        query_steps: np.ndarray,
        latencies: np.ndarray,
        object_trace: dict[str, Any],
        task_metrics_trace: dict[str, Any],
    ) -> str:
        trace_dir = os.path.join(self.output_dir, "traces")
        os.makedirs(trace_dir, exist_ok=True)
        trace_name = (
            f"rank{self.worker_rank}_stage{stage_id}_env{env_id}_"
            f"ep{self.episode_count:06d}.npz"
        )
        trace_path = os.path.join(trace_dir, trace_name)
        payload = {
            "actions": actions,
            "query_steps": query_steps,
            "latencies_s": latencies,
        }
        for key in (
            "target_positions",
            "goal_positions",
            "gripper_positions",
            "distractor_positions",
            "initial_target_positions",
            "initial_goal_positions",
        ):
            if key in object_trace:
                payload[key] = np.asarray(object_trace[key])
        for key, values in task_metrics_trace.items():
            payload[f"metaworld_{key}"] = np.asarray(values)
        np.savez_compressed(trace_path, **payload)
        return os.path.join("traces", trace_name)

    def _write_episode_record(
        self,
        *,
        record: dict[str, Any],
    ) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, "episodes.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        return {
            "episode_count": int(self.episode_count),
            "metric_values": {
                key: list(values) for key, values in self.metric_values.items()
            },
            "latencies_s": list(self.latency_values),
            "outcome_metric_values": {
                bucket: {
                    key: list(values)
                    for key, values in self.outcome_metric_values[bucket].items()
                }
                for bucket in _OUTCOME_BUCKETS
            },
            "outcome_latencies_s": {
                bucket: list(self.outcome_latency_values[bucket])
                for bucket in _OUTCOME_BUCKETS
            },
            "outcome_episode_counts": dict(self.outcome_episode_counts),
            "outcome_object_trace_episode_counts": {
                bucket: dict(self.outcome_object_trace_episode_counts[bucket])
                for bucket in _OUTCOME_BUCKETS
            },
            "output_dir": self.output_dir,
            "eval_step": self.eval_step,
            "worker_rank": self.worker_rank,
            "object_trace_episode_counts": dict(self.object_trace_episode_counts),
        }


def _unwrap_env(env: Any) -> Any:
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        next_env = getattr(current, "env", None)
        if next_env is None:
            return current
        current = next_env
    return env


def _find_env_with_any_attr(env: Any, attrs: tuple[str, ...]) -> Any:
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if any(hasattr(current, attr) for attr in attrs):
            return current
        current = getattr(current, "env", None)
    return None


def _indexed_attr(obj: Any, name: str, index: int) -> Any:
    value = getattr(obj, name, None)
    if value is None:
        return None
    try:
        item = value[index]
    except Exception:
        return None
    if torch is not None and isinstance(item, torch.Tensor):
        item = item.detach().cpu().numpy()
    if isinstance(item, np.ndarray):
        if item.shape == ():
            return item.item()
        if item.size == 1:
            return item.reshape(-1)[0].item()
    if isinstance(item, np.generic):
        return item.item()
    return item


def _suite_name_from_task_key(task_key: Any) -> str | None:
    if not task_key:
        return None
    text = str(task_key)
    marker = "_task_"
    if marker not in text:
        return None
    return text.split(marker, 1)[0]


def _unique_collision_events(raw_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events = []
    seen_pairs = set()
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        body1 = event.get("body1")
        body2 = event.get("body2")
        if not body1 or not body2:
            continue
        pair_key = _collision_pair_key(event)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        endpoints = sorted(
            (
                {
                    "name": str(body1),
                    "entity_id": _collision_event_entity_id(event, "body1"),
                    "type": event.get("body1_type"),
                },
                {
                    "name": str(body2),
                    "entity_id": _collision_event_entity_id(event, "body2"),
                    "type": event.get("body2_type"),
                },
            ),
            key=lambda item: (
                item["name"],
                -1 if item["entity_id"] is None else item["entity_id"],
            ),
        )
        normalized = _jsonable_collision_event(event)
        normalized["body1"] = endpoints[0]["name"]
        normalized["body2"] = endpoints[1]["name"]
        normalized["body1_type"] = _jsonable_collision_value(endpoints[0]["type"])
        normalized["body2_type"] = _jsonable_collision_value(endpoints[1]["type"])
        if endpoints[0]["entity_id"] is not None:
            normalized["body1_entity_id"] = endpoints[0]["entity_id"]
        if endpoints[1]["entity_id"] is not None:
            normalized["body2_entity_id"] = endpoints[1]["entity_id"]
        events.append(normalized)
    return events


def unique_collision_events(raw_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return normalized contact pairs without environment-specific labels."""
    return _unique_collision_events(raw_events)


def compute_metaworld_task_metrics(
    task_metrics_trace: dict[str, Any] | None,
) -> dict[str, float]:
    """Summarize MetaWorld's task-native evaluation signals per episode."""
    metrics = {}
    for name, values in (task_metrics_trace or {}).items():
        arr = _to_numpy(values, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        prefix = f"metaworld_{name}"
        metrics[f"{prefix}_mean"] = float(np.mean(arr))
        metrics[f"{prefix}_final"] = float(arr[-1])
        metrics[f"{prefix}_max"] = float(np.max(arr))
        if name == "grasp_success":
            metrics["metaworld_grasp_success_once"] = float(np.any(arr > 0.5))
            metrics["metaworld_grasp_success_step_rate"] = float(np.mean(arr > 0.5))
        elif name == "obj_to_target":
            metrics["metaworld_obj_to_target_initial"] = float(arr[0])
            metrics["metaworld_obj_to_target_min"] = float(np.min(arr))
            metrics["metaworld_obj_to_target_progress"] = float(arr[0] - arr[-1])
    return metrics


def _collision_pair_key(event: dict[str, Any]) -> tuple[tuple[str, int | None], ...]:
    return tuple(
        sorted(
            (
                (str(event.get("body1")), _collision_event_entity_id(event, "body1")),
                (str(event.get("body2")), _collision_event_entity_id(event, "body2")),
            ),
            key=lambda item: (item[0], -1 if item[1] is None else item[1]),
        )
    )


def _collision_event_entity_id(event: dict[str, Any], key: str) -> int | None:
    value = event.get(f"{key}_entity_id")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _collision_step_keys(events: list[dict[str, Any]]) -> set[Any]:
    keys = set()
    for event in events:
        step = event.get("control_step", event.get("step"))
        if step is not None:
            keys.add(step)
    return keys


def _jsonable_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    output = {}
    for key, value in metrics.items():
        value = float(value)
        output[key] = value if math.isfinite(value) else None
    return output


def _aggregate_metric_values(
    *,
    metrics: dict[str, float],
    values_by_key: dict[str, list[float]],
    latencies: list[float],
    prefix: str,
) -> None:
    for key, values in values_by_key.items():
        if key in _RUNTIME_METRIC_KEYS and latencies:
            continue
        output_key = _RATE_RENAMES.get(key, key)
        metrics[f"{prefix}{output_key}"] = (
            float(np.mean(values)) if values else float("nan")
        )

    if latencies:
        runtime = compute_runtime_metrics(latencies)
        for key, value in runtime.items():
            metrics[f"{prefix}{key}"] = value


def _aggregate_object_trace_rates(
    *,
    metrics: dict[str, float],
    summaries: list[dict[str, Any]],
    prefix: str,
    episode_count: int,
    summary_counts_key: str,
    bucket: str | None = None,
) -> None:
    if episode_count <= 0:
        return
    object_counts = defaultdict(int)
    for summary in summaries:
        if bucket is None:
            counts = summary.get(summary_counts_key) or {}
        else:
            counts_by_bucket = summary.get(summary_counts_key) or {}
            counts = counts_by_bucket.get(bucket) or {}
        for key, value in counts.items():
            object_counts[str(key)] += int(value)
    for key in _OBJECT_TRACE_KEYS:
        metrics[f"{prefix}object_trace_{key}_rate"] = (
            float(object_counts.get(key, 0)) / float(episode_count)
        )


def aggregate_behavior_summaries(summaries: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate EnvWorker behavior summaries into runner metrics."""

    values_by_key: dict[str, list[float]] = defaultdict(list)
    latencies = []
    for summary in summaries:
        for key, values in (summary.get("metric_values") or {}).items():
            for value in values:
                value = float(value)
                if math.isfinite(value):
                    values_by_key[key].append(value)
        for value in summary.get("latencies_s") or []:
            value = float(value)
            if math.isfinite(value):
                latencies.append(value)

    metrics = {}
    _aggregate_metric_values(
        metrics=metrics,
        values_by_key=values_by_key,
        latencies=latencies,
        prefix="behavior/",
    )

    episode_count = sum(int(summary.get("episode_count", 0)) for summary in summaries)
    _aggregate_object_trace_rates(
        metrics=metrics,
        summaries=summaries,
        prefix="behavior/",
        episode_count=episode_count,
        summary_counts_key="object_trace_episode_counts",
    )

    for bucket in _OUTCOME_BUCKETS:
        bucket_values_by_key: dict[str, list[float]] = defaultdict(list)
        bucket_latencies = []
        for summary in summaries:
            outcome_values = summary.get("outcome_metric_values") or {}
            for key, values in (outcome_values.get(bucket) or {}).items():
                for value in values:
                    value = float(value)
                    if math.isfinite(value):
                        bucket_values_by_key[key].append(value)
            outcome_latencies = summary.get("outcome_latencies_s") or {}
            for value in outcome_latencies.get(bucket) or []:
                value = float(value)
                if math.isfinite(value):
                    bucket_latencies.append(value)

        bucket_prefix = f"behavior/{bucket}/"
        _aggregate_metric_values(
            metrics=metrics,
            values_by_key=bucket_values_by_key,
            latencies=bucket_latencies,
            prefix=bucket_prefix,
        )

        bucket_episode_count = sum(
            int((summary.get("outcome_episode_counts") or {}).get(bucket, 0))
            for summary in summaries
        )
        metrics[f"{bucket_prefix}episode_count"] = float(bucket_episode_count)
        _aggregate_object_trace_rates(
            metrics=metrics,
            summaries=summaries,
            prefix=bucket_prefix,
            episode_count=bucket_episode_count,
            summary_counts_key="outcome_object_trace_episode_counts",
            bucket=bucket,
        )

    return metrics


def merge_behavior_metrics_into_eval(
    cfg: Any,
    eval_metrics: dict[str, Any],
    eval_metrics_list: list[dict[str, Any]],
    eval_step: int | str | None = None,
) -> dict[str, Any]:
    """Attach aggregated behavior diagnostics to runner eval metrics."""

    behavior_summaries = [
        results.get("__behavior_summary__")
        for results in eval_metrics_list
        if isinstance(results, dict) and results.get("__behavior_summary__")
    ]
    if not behavior_summaries:
        return eval_metrics

    behavior_metrics = aggregate_behavior_summaries(behavior_summaries)
    eval_metrics.update(behavior_metrics)

    runner_cfg = _cfg_get(cfg, "runner", {})
    logger_cfg = _cfg_get(runner_cfg, "logger", {})
    log_path = _cfg_get(logger_cfg, "log_path", "logs")
    behavior_cfg = _cfg_get(cfg, "behavior_diagnostics", {})
    base_output_dir = _cfg_get(
        behavior_cfg,
        "output_dir",
        os.path.join(str(log_path), "behavior_diagnostics"),
    )
    summary_output_dirs = {
        str(summary.get("output_dir"))
        for summary in behavior_summaries
        if summary.get("output_dir")
    }
    if len(summary_output_dirs) == 1:
        output_dir = next(iter(summary_output_dirs))
    else:
        output_dir = behavior_diagnostics_output_dir(str(base_output_dir), eval_step)
    write_behavior_summary(output_dir, behavior_metrics, behavior_summaries)
    return eval_metrics


def write_behavior_summary(output_dir: str, metrics: dict[str, float], summaries: list[dict[str, Any]]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    episode_count = sum(int(summary.get("episode_count", 0)) for summary in summaries)
    runtime_query_count = sum(len(summary.get("latencies_s") or []) for summary in summaries)
    object_trace_episode_counts = {key: 0 for key in _OBJECT_TRACE_KEYS}
    outcome_episode_counts = {bucket: 0 for bucket in _OUTCOME_BUCKETS}
    outcome_runtime_query_counts = {bucket: 0 for bucket in _OUTCOME_BUCKETS}
    outcome_object_trace_episode_counts = {
        bucket: {key: 0 for key in _OBJECT_TRACE_KEYS}
        for bucket in _OUTCOME_BUCKETS
    }
    for summary in summaries:
        counts = summary.get("object_trace_episode_counts") or {}
        for key in object_trace_episode_counts:
            object_trace_episode_counts[key] += int(counts.get(key, 0))
        summary_outcome_episode_counts = summary.get("outcome_episode_counts") or {}
        summary_outcome_latencies = summary.get("outcome_latencies_s") or {}
        summary_outcome_object_counts = (
            summary.get("outcome_object_trace_episode_counts") or {}
        )
        for bucket in _OUTCOME_BUCKETS:
            outcome_episode_counts[bucket] += int(
                summary_outcome_episode_counts.get(bucket, 0)
            )
            outcome_runtime_query_counts[bucket] += len(
                summary_outcome_latencies.get(bucket) or []
            )
            counts = summary_outcome_object_counts.get(bucket) or {}
            for key in outcome_object_trace_episode_counts[bucket]:
                outcome_object_trace_episode_counts[bucket][key] += int(
                    counts.get(key, 0)
                )
    payload = {
        "episode_count": episode_count,
        "runtime_query_count": runtime_query_count,
        "outcome_episode_counts": outcome_episode_counts,
        "outcome_runtime_query_counts": outcome_runtime_query_counts,
        "object_trace_episode_counts": object_trace_episode_counts,
        "outcome_object_trace_episode_counts": outcome_object_trace_episode_counts,
        "metrics": _jsonable_metrics(metrics),
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
