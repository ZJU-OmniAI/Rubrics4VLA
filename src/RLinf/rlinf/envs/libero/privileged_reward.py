# Copyright 2026 The Rubrics4VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in LIBERO terminal rewards from paper Appendix C.1."""

from __future__ import annotations

import copy
import math
import os

import numpy as np
import torch

from rlinf.envs.utils import list_of_dict_to_dict_of_list, to_tensor
from rlinf.utils.libero_collision import (
    classify_unique_collision_events,
    load_task_operable_spec,
)


class PrivilegedReward:
    """A fixed reward specification; exactly one extra signal is selected."""

    def __init__(self, cfg):
        self.cfg = copy.deepcopy(dict(cfg or {}))
        self.mode = self.cfg.get("mode", "none")
        if self.mode not in {"none", "distance", "collision", "step"}:
            raise ValueError(f"Unknown privileged_reward.mode: {self.mode}")
        if self.mode == "distance":
            self._number("alpha", minimum=0)
            self._number("distance_epsilon", minimum=0, strict=True)
            self._number("joint_distance_epsilon", minimum=0, strict=True)
        elif self.mode == "collision":
            self._number("beta", minimum=0)
        elif self.mode == "step":
            eta = self._number("eta", minimum=0, strict=True)
            if eta >= 1:
                raise ValueError("privileged_reward.eta must be less than 1")

    def _number(self, key, *, minimum, strict=False, value=None):
        if value is None:
            value = self.cfg.get(key)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"privileged_reward.{key} must be finite and configured")
        value = float(value)
        if value < minimum or (strict and value == minimum):
            raise ValueError(f"Invalid privileged_reward.{key}: {value}")
        return value

    def task_value(self, key, task_id):
        overrides = self.cfg.get(f"task_{key}", {}) or {}
        value = overrides.get(str(int(task_id)), overrides.get(int(task_id)))
        return self._number(key, minimum=0, strict=True, value=value)

    def terminal(
        self,
        success,
        *,
        steps,
        task_id,
        d0=None,
        dT=None,
        distance_kind="position",
        collisions=0,
    ):
        success = float(bool(success))
        if self.mode == "distance":
            if d0 is None or dT is None or not np.isfinite([d0, dT]).all():
                raise ValueError(
                    "Distance reward requires finite initial/final goal distances"
                )
            key = (
                "joint_distance_epsilon"
                if distance_kind == "joint"
                else "distance_epsilon"
            )
            progress = np.clip((d0 - dT) / max(d0, float(self.cfg[key])), -1, 1)
            return success + float(self.cfg["alpha"]) * float(progress)
        if self.mode == "collision":
            return success - float(self.cfg["beta"]) * collisions / (collisions + 1)
        if self.mode == "step":
            reference = self.task_value("reference_steps", task_id)
            temperature = self.task_value("step_temperature", task_id)
            return success * (
                1
                + float(self.cfg["eta"]) * math.tanh((reference - steps) / temperature)
            )
        return success


def validate_privileged_training_config(cfg):
    """Reject combinations that would overwrite or alter Appendix C.1 rewards."""
    for phase in ("train", "eval"):
        env_cfg = cfg.env.get(phase, {})
        reward = PrivilegedReward(env_cfg.get("privileged_reward", {}))
        if reward.mode == "none":
            continue
        if (
            env_cfg.get("env_type") != "libero"
            or env_cfg.get("task_suite_name") != "libero_goal"
            or os.environ.get("LIBERO_TYPE", "standard").lower() != "standard"
        ):
            raise ValueError(
                "Appendix C.1 privileged rewards support standard LIBERO-Goal only"
            )
        if env_cfg.get("ignore_terminations", False) or env_cfg.get(
            "use_step_penalty", False
        ):
            raise ValueError(
                "Privileged rewards require ignore_terminations=false and use_step_penalty=false"
            )
        if phase == "train" and (
            cfg.algorithm.get("use_rubrics_reward", False)
            or cfg.reward.get("use_reward_model", False)
        ):
            raise ValueError(
                "Disable rubrics/reward-model overwrite for privileged rewards"
            )


def extract_goal_distance(env, object_info):
    """Read position distance or the distance to the actual joint success set."""
    goals = (getattr(env, "parsed_problem", {}) or {}).get("goal_state", [])
    # A placement goal takes priority for compound drawer-and-place tasks.
    for goal in goals:
        if len(goal) >= 3 and str(goal[0]).lower() in {"on", "in"}:
            target = np.asarray(object_info.get("target_position"), dtype=float)
            destination = np.asarray(object_info.get("goal_position"), dtype=float)
            if target.shape != (3,) or destination.shape != (3,):
                raise ValueError(f"Cannot extract LIBERO placement distance for {goal}")
            return {
                "privileged_goal_distance": float(np.linalg.norm(target - destination)),
                "privileged_distance_kind": "position",
            }
    for predicate, name, *rest in goals:
        predicate = str(predicate).lower()
        if predicate not in {"open", "turnon"}:
            continue
        state = env.object_states_dict[name]
        parent = env.get_object(getattr(state, "parent_name", name))
        obj = env.get_object(name)
        key = "default_open_ranges" if predicate == "open" else "default_turnon_ranges"
        ranges = parent.object_properties["articulation"][key]
        boundary = max(ranges) if predicate == "open" else min(ranges)
        distances = []
        # These predicates accept ANY associated joint. Do not use the sampling
        # interval as an upper/lower bound: is_open is q < -0.14, turn_on q >= .5.
        for joint in obj.joints:
            address = env.sim.model.get_joint_qpos_addr(joint)
            qpos = float(env.sim.data.qpos[address])
            if not math.isfinite(qpos):
                raise ValueError(f"Non-finite privileged joint state for {joint}")
            distances.append(
                max(0.0, qpos - boundary)
                if predicate == "open"
                else max(0.0, boundary - qpos)
            )
        if distances:
            return {
                "privileged_goal_distance": min(distances),
                "privileged_distance_kind": "joint",
            }
    raise ValueError(f"Unsupported LIBERO-Goal distance predicate: {goals}")


class LiberoPrivilegedRewardMixin:
    """Keep the existing environment path unchanged unless explicitly selected."""

    def _init_privileged_reward(self, cfg):
        self._privileged_reward = PrivilegedReward(cfg.get("privileged_reward", {}))
        self._privileged_reward_enabled = self._privileged_reward.mode != "none"
        if not self._privileged_reward_enabled:
            return
        if (
            cfg.task_suite_name != "libero_goal"
            or os.environ.get("LIBERO_TYPE", "standard").lower() != "standard"
        ):
            raise ValueError("Privileged rewards currently support LIBERO-Goal only")
        if cfg.ignore_terminations or cfg.get("use_step_penalty", False):
            raise ValueError(
                "Privileged rewards require termination on success and no step penalty"
            )
        self._privileged_closed = np.zeros(self.num_envs, dtype=bool)
        self._privileged_success = np.zeros(self.num_envs, dtype=bool)
        self._privileged_initial_distance = np.full(self.num_envs, np.nan)
        self._privileged_collision_count = np.zeros(self.num_envs, dtype=int)
        self._privileged_return = np.zeros(self.num_envs)
        self._privileged_last_infos = [{} for _ in range(self.num_envs)]

    def _reset_privileged_reward(self, env_idx, info_lists):
        if not getattr(self, "_privileged_reward_enabled", False):
            return
        reward = self._privileged_reward
        for index, env_id in enumerate(env_idx):
            info = info_lists[index]
            if reward.mode == "distance":
                distance = float(info["privileged_goal_distance"])
                if not math.isfinite(distance) or distance < 0:
                    raise ValueError("Invalid initial privileged goal distance")
                self._privileged_initial_distance[env_id] = distance
            elif reward.mode == "step":
                reward.task_value("reference_steps", self.task_ids[env_id])
                reward.task_value("step_temperature", self.task_ids[env_id])
            elif reward.mode == "collision":
                spec = load_task_operable_spec(
                    self.cfg.task_suite_name,
                    int(self.task_ids[env_id]),
                    reward.cfg.get("task_objects_dir"),
                )
                if not any(spec.values()):
                    raise ValueError(
                        f"Missing collision task object spec for task {self.task_ids[env_id]}"
                    )
                if "collision_events" not in info:
                    raise ValueError(
                        "Collision reward requires LIBERO contact-enter events"
                    )
            self._privileged_last_infos[env_id] = copy.deepcopy(info)
        self._privileged_closed[env_idx] = False
        self._privileged_success[env_idx] = False
        self._privileged_collision_count[env_idx] = 0
        self._privileged_return[env_idx] = 0

    def _step_privileged(self, actions, auto_reset=True):
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        active = np.flatnonzero(~self._privileged_closed)
        info_lists = copy.deepcopy(self._privileged_last_infos)
        for info in info_lists:
            # Frozen terminal observations must not repeat collision events.
            for key in ("collision_events", "collision_episode_events"):
                info.pop(key, None)
            info["collision_events"] = []
            info["collision_count"] = 0
            info["collision"] = False
        step_reward = np.zeros(self.num_envs)
        newly_closed = np.zeros(self.num_envs, dtype=bool)
        if len(active):
            raw_obs, _, successes, active_infos = self.env.step(
                np.asarray(actions)[active], active
            )
            self._elapsed_steps[active] += 1
            for index, env_id in enumerate(active):
                self.current_raw_obs[env_id] = raw_obs[index]
                info = active_infos[index]
                info_lists[env_id] = info
                self._privileged_last_infos[env_id] = copy.deepcopy(info)
                reward = self._privileged_reward
                if reward.mode == "collision":
                    if "collision_events" not in info:
                        raise ValueError(
                            "Missing LIBERO collision_events during policy execution"
                        )
                    # Deduplicate within this control step, never across the
                    # episode: a separated pair entering again is a new event.
                    _, events = classify_unique_collision_events(
                        info["collision_events"],
                        task_suite_name=self.cfg.task_suite_name,
                        task_id=int(self.task_ids[env_id]),
                        task_objects_dir=reward.cfg.get("task_objects_dir"),
                    )
                    self._privileged_collision_count[env_id] += len(events)
                success = bool(successes[index])
                done = (
                    success or self._elapsed_steps[env_id] >= self.cfg.max_episode_steps
                )
                if done:
                    value = reward.terminal(
                        success,
                        steps=int(self._elapsed_steps[env_id]),
                        task_id=self.task_ids[env_id],
                        d0=self._privileged_initial_distance[env_id],
                        dT=info.get("privileged_goal_distance"),
                        distance_kind=info.get("privileged_distance_kind", "position"),
                        collisions=int(self._privileged_collision_count[env_id]),
                    )
                    step_reward[env_id] = float(self.cfg.reward_coef) * value
                    self._privileged_return[env_id] = value
                    self._privileged_closed[env_id] = True
                    self._privileged_success[env_id] = success
                    newly_closed[env_id] = True
        infos = list_of_dict_to_dict_of_list(info_lists, strict=False)
        terminations = self._privileged_closed & self._privileged_success
        truncations = self._privileged_closed & ~self._privileged_success
        infos = self._record_metrics(step_reward, terminations, infos)
        infos["episode"]["privileged_reward"] = to_tensor(
            self._privileged_return.copy()
        )
        infos["episode"]["privileged_collision_count"] = to_tensor(
            self._privileged_collision_count.copy()
        )
        infos["privileged_episode_end"] = to_tensor(newly_closed)
        if self.enable_behavior_object_info:
            initial = getattr(self, "_behavior_initial_positions", {})
            for key in ("target_position", "goal_position"):
                infos[f"initial_{key}"] = [
                    initial.get(i, {}).get(key) for i in range(self.num_envs)
                ]
        obs = self._wrap_obs(self.current_raw_obs)
        if self._get_rubrics_capture_value("capture_timing", "chunk_end") == "step":
            infos.update(self._build_rubrics_artifact_info(self.current_raw_obs))
        dones = terminations | truncations
        if dones.any() and auto_reset and self.auto_reset:
            obs, infos = self._handle_auto_reset(dones, obs, infos)
        return (
            obs,
            to_tensor(step_reward),
            to_tensor(terminations),
            to_tensor(truncations),
            infos,
        )

    def _chunk_step_privileged(self, chunk_actions):
        observations, rewards, terminations, truncations, ends, infos_list = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for i in range(chunk_actions.shape[1]):
            obs, reward, terminated, truncated, info = self._step_privileged(
                chunk_actions[:, i], auto_reset=False
            )
            observations.append(obs)
            rewards.append(reward)
            terminations.append(terminated)
            truncations.append(truncated)
            ends.append(info["privileged_episode_end"])
            infos_list.append(info)
        if self._get_rubrics_capture_value("capture_timing", "chunk_end") != "step":
            infos_list[-1].update(
                self._build_rubrics_artifact_info(self.current_raw_obs)
            )
        terms = torch.stack(terminations, dim=1)
        truncs = torch.stack(truncations, dim=1)
        dones = (terms | truncs).any(dim=1).cpu().numpy()
        self._episode_closed_mask |= dones
        if dones.any() and self.auto_reset:
            observations[-1], infos_list[-1] = self._handle_auto_reset(
                dones, observations[-1], infos_list[-1]
            )
            # Match the existing chunk-level auto-reset protocol for PPO.
            term_any, trunc_any = terms.any(dim=1), truncs.any(dim=1)
            terms[:] = False
            truncs[:] = False
            terms[:, -1], truncs[:, -1] = term_any, trunc_any
        return (
            observations,
            torch.stack(rewards, dim=1),
            terms,
            truncs,
            torch.stack(ends, dim=1),
            infos_list,
        )
