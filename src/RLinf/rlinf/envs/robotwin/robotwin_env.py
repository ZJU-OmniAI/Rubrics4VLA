# Modified for Rubrics4VLA; derived from RLinf. See UPSTREAM.md.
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

import json
import os
from collections.abc import Iterable
from typing import Optional, Union

import gymnasium as gym
import numpy as np
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from PIL import Image

from rlinf.envs.utils import center_crop_image, list_of_dict_to_dict_of_list

__all__ = ["RoboTwinEnv"]


class RoboTwinEnv(gym.Env):
    _ROBOTWIN_SCENE_BODY_NAMES = {"table", "wall", "ground"}
    _ROBOTWIN_ROBOT_PREFIXES = ("fl_", "fr_", "left_", "right_")
    _ROBOTWIN_NAME_DELIMITERS = ("_", "/", ":", ".")
    _ROBOTWIN_GENERIC_LINK_NAMES = {
        "base",
        "base0",
        "base_link",
        "root",
        "root_link",
        "link",
        "link0",
    }

    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        record_metrics=True,
    ):
        env_seed = cfg.seed
        self.seed = env_seed + seed_offset
        self.num_envs = num_envs
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.auto_reset = cfg.auto_reset
        self.use_rel_reward = cfg.use_rel_reward
        self.ignore_terminations = cfg.ignore_terminations

        self.group_size = cfg.group_size
        self.num_group = self.num_envs // self.group_size
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.use_custom_reward = cfg.use_custom_reward

        self.video_cfg = cfg.video_cfg

        self.cfg = cfg
        self.record_metrics = record_metrics
        self.enable_behavior_object_info = bool(
            cfg.get("enable_behavior_object_info", False)
        )
        self.enable_behavior_collision_info = bool(
            cfg.get("enable_behavior_collision_info", False)
        )
        self._is_start = True

        self.task_name = cfg.task_config.task_name
        self.task_key = f"robotwin_{self.task_name}"
        self.task_keys = [self.task_key for _ in range(self.num_envs)]

        self.center_crop = cfg.get("center_crop", False)
        self._init_reset_state_ids()

        self._init_env()

        self.prev_step_reward = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        if self.record_metrics:
            self._init_metrics()
            self._elapsed_steps = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name == "enable_behavior_collision_info":
            try:
                self._set_behavior_collision_info_enabled(bool(value))
            except Exception:
                pass

    def _set_behavior_collision_info_enabled(self, enabled):
        if not hasattr(self, "venv"):
            return
        if hasattr(self.venv, "args") and isinstance(self.venv.args, dict):
            self.venv.args["enable_behavior_collision_info"] = bool(enabled)
        for sub_env in getattr(self.venv, "envs", []) or []:
            task = getattr(sub_env, "task", None)
            if task is not None:
                try:
                    task.enable_behavior_collision_info = bool(enabled)
                except Exception:
                    pass

    def _init_env(self):
        mp.set_start_method("spawn", force=True)
        os.environ["ASSETS_PATH"] = self.cfg.assets_path

        from robotwin.envs.vector_env import VectorEnv

        env_seeds = self.reset_state_ids.tolist()

        task_config = OmegaConf.to_container(self.cfg.task_config, resolve=True)
        task_config["enable_behavior_collision_info"] = bool(
            self.enable_behavior_collision_info
        )
        rubrics_capture = self.video_cfg.get("rubrics_capture", {})
        task_config["rubrics_capture"] = OmegaConf.to_container(
            rubrics_capture, resolve=True
        ) if not isinstance(rubrics_capture, dict) else dict(rubrics_capture)

        self.venv = VectorEnv(
            task_config=task_config,
            n_envs=self.num_envs,
            env_seeds=env_seeds,
        )

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.fail_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.returns = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )

    def _reset_metrics(self, env_idx=None):
        if not hasattr(self, "_episode_closed_mask"):
            self._episode_closed_mask = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        if env_idx is None:
            self._episode_closed_mask[:] = False
        else:
            self._episode_closed_mask[env_idx] = False
        if env_idx is not None:
            mask = torch.zeros(self.num_envs, dtype=bool, device=self.device)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            if self.record_metrics:
                self.success_once[mask] = False
                self.fail_once[mask] = False
                self.returns[mask] = 0
                self._elapsed_steps[env_idx] = 0
        else:
            self.prev_step_reward[:] = 0
            if self.record_metrics:
                self.success_once[:] = False
                self.fail_once[:] = False
                self.returns[:] = 0.0
                self._elapsed_steps[:] = 0

    def _record_metrics(self, step_reward, infos):
        episode_info = {}
        self.returns += step_reward
        if "success" in infos:
            if isinstance(infos["success"], list):
                infos["success"] = torch.as_tensor(
                    np.array(infos["success"]).reshape(-1), device=self.device
                )
            self.success_once = self.success_once | infos["success"]
            episode_info["success_once"] = self.success_once.clone()
        episode_info["return"] = self.returns.clone()
        episode_info["episode_len"] = self.elapsed_steps.clone()
        episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
        infos["episode"] = episode_info
        return infos

    def center_and_crop(self, image, center_crop=False):
        image = np.array(image)

        image = Image.fromarray(image).convert("RGB")
        if center_crop:
            image = center_crop_image(image)
        return np.array(image)

    def _extract_obs_image(self, raw_obs):
        batch_images = []
        batch_wrist_images = []
        batch_states = []
        batch_instructions = []
        for obs in raw_obs:
            batch_images.append(
                self.center_and_crop(obs["full_image"], center_crop=self.center_crop)
            )
            wrist_images = []
            if "left_wrist_image" in obs and obs["left_wrist_image"] is not None:
                wrist_images.append(
                    self.center_and_crop(
                        obs["left_wrist_image"], center_crop=self.center_crop
                    )
                )
            if "right_wrist_image" in obs and obs["right_wrist_image"] is not None:
                wrist_images.append(
                    self.center_and_crop(
                        obs["right_wrist_image"], center_crop=self.center_crop
                    )
                )
            if len(wrist_images) > 0:
                batch_wrist_images.append(
                    torch.stack([torch.from_numpy(img) for img in wrist_images])
                )
            batch_states.append(obs["state"])
            batch_instructions.append(obs["instruction"])

        batch_images = torch.stack([torch.from_numpy(img) for img in batch_images])
        if len(batch_wrist_images) > 0:
            batch_wrist_images = torch.stack(batch_wrist_images)
        else:
            batch_wrist_images = None
        batch_states = torch.stack([torch.from_numpy(state) for state in batch_states])

        extracted_obs = {
            "main_images": batch_images,
            "wrist_images": batch_wrist_images,
            "states": batch_states,
            "task_descriptions": batch_instructions,
            "task_keys": list(self.task_keys),
        }

        return extracted_obs

    def _calc_step_reward(self, terminations):
        reward = self.cfg.reward_coef * terminations

        reward_diff = reward - self.prev_step_reward
        self.prev_step_reward = reward

        if self.use_rel_reward:
            return reward_diff
        else:
            return reward

    def _append_behavior_object_info(self, infos):
        """Expose best-effort object traces for behavior diagnostics."""

        if not self.enable_behavior_object_info:
            return infos

        traces = [
            self._extract_robotwin_object_trace_for_env(env_id)
            for env_id in range(self.num_envs)
        ]
        if not any(traces):
            return infos

        initial = getattr(self, "_behavior_initial_positions", {})
        for key in ("target_position", "goal_position"):
            infos[f"initial_{key}"] = [
                initial.get(env_id, {}).get(key)
                for env_id in range(self.num_envs)
            ]

        for key in (
            "target_position",
            "goal_position",
            "gripper_position",
            "distractor_positions",
        ):
            values = [trace.get(key) for trace in traces]
            if any(value is not None for value in values):
                infos[key] = values
        sources = [trace.get("behavior_object_source") for trace in traces]
        if any(source is not None for source in sources):
            infos["behavior_object_source"] = sources
        return infos

    def _append_behavior_collision_info(self, infos):
        """Expose RoboTwin contact events as behavior collision diagnostics."""

        if not self.enable_behavior_collision_info:
            return infos

        raw_events_by_env = infos.get("raw_collision_events")
        raw_counts_by_env = infos.get("raw_collision_count")
        raw_control_steps_by_env = infos.get("raw_collision_control_steps")
        if raw_events_by_env is None and raw_counts_by_env is None:
            return infos

        collision_flags = []
        collision_counts = []
        collision_control_steps = []
        collision_events_by_env = []
        all_contact_events_by_env = []
        for env_id in range(self.num_envs):
            raw_events = self._robotwin_events_for_env(raw_events_by_env, env_id)
            task = self._robotwin_task_for_env(env_id)
            normalized_events = self._normalize_robotwin_collision_events(
                raw_events,
                task,
            )
            filtered_events = [
                event
                for event in normalized_events
                if self._is_effective_robotwin_collision(
                    event.get("body1_type"),
                    event.get("body2_type"),
                )
            ]
            collision_flags.append(bool(filtered_events))
            collision_counts.append(len(filtered_events))
            control_steps = self._robotwin_value_for_env(
                raw_control_steps_by_env,
                env_id,
            )
            try:
                control_steps = int(control_steps)
            except (TypeError, ValueError):
                control_steps = 0
            collision_control_steps.append(max(0, control_steps))
            collision_events_by_env.append(filtered_events)
            all_contact_events_by_env.append(normalized_events)

        infos["collision"] = collision_flags
        infos["collision_count"] = collision_counts
        infos["collision_control_steps"] = collision_control_steps
        infos["collision_events"] = collision_events_by_env
        infos["all_contact_events"] = all_contact_events_by_env
        return infos

    def _robotwin_events_for_env(self, value, env_id):
        if value is None:
            return []
        if isinstance(value, dict):
            return [value]
        if torch.is_tensor(value):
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
        if isinstance(value, (list, tuple)):
            if not value:
                return []
            if all(isinstance(item, dict) for item in value):
                return list(value)
            item = value[env_id] if len(value) > env_id else value[0]
            return self._robotwin_events_for_env(item, 0)
        return []

    def _normalize_robotwin_collision_events(self, raw_events, task):
        target_spec, goal_spec = self._robotwin_behavior_object_name_specs(task)
        events = []
        seen_pairs = set()
        for event in raw_events:
            if not isinstance(event, dict):
                continue
            endpoint1 = self._robotwin_collision_endpoint(event, "body1")
            endpoint2 = self._robotwin_collision_endpoint(event, "body2")
            if not endpoint1["name"] or not endpoint2["name"]:
                continue
            pair_key = tuple(
                sorted(
                    (
                        (endpoint1["name"], endpoint1["entity_id"]),
                        (endpoint2["name"], endpoint2["entity_id"]),
                    ),
                    key=lambda item: (item[0], -1 if item[1] is None else item[1]),
                )
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            endpoint1["type"] = self._robotwin_collision_body_type(
                endpoint1["name"],
                endpoint1["original_type"],
                endpoint1["entity_id"],
                target_spec,
                goal_spec,
            )
            endpoint2["type"] = self._robotwin_collision_body_type(
                endpoint2["name"],
                endpoint2["original_type"],
                endpoint2["entity_id"],
                target_spec,
                goal_spec,
            )
            body1_type = endpoint1["type"]
            body2_type = endpoint2["type"]
            ordered = sorted(
                (endpoint1, endpoint2),
                key=lambda item: (
                    item["name"],
                    -1 if item["entity_id"] is None else item["entity_id"],
                ),
            )
            events.append(
                {
                    "step": event.get("step"),
                    "policy_step": event.get("policy_step"),
                    "control_step": event.get("control_step"),
                    "body1": ordered[0]["name"],
                    "body2": ordered[1]["name"],
                    "body1_entity_id": ordered[0]["entity_id"],
                    "body2_entity_id": ordered[1]["entity_id"],
                    "body1_type": ordered[0]["type"],
                    "body2_type": ordered[1]["type"],
                }
            )
        return events

    def _robotwin_collision_endpoint(self, event, key):
        name = event.get(key)
        if name is None:
            return {
                "name": "",
                "entity_id": None,
                "original_type": event.get(f"{key}_type"),
            }
        entity_id = event.get(f"{key}_entity_id")
        try:
            entity_id = int(entity_id)
        except (TypeError, ValueError):
            entity_id = None
        return {
            "name": str(name),
            "entity_id": entity_id,
            "original_type": event.get(f"{key}_type"),
        }

    def _robotwin_behavior_object_name_specs(self, task):
        trace = self._extract_robotwin_reward_trace(task)
        fallback_trace = None
        if not trace:
            fallback_trace = self._extract_robotwin_task_fallback_trace(task)
            trace = fallback_trace
        target = trace.get("_target_entity") if trace else None
        goal = trace.get("_goal_entity") if trace else None
        if task is not None and (target is None or goal is None):
            if fallback_trace is None:
                fallback_trace = self._extract_robotwin_task_fallback_trace(task)
            if fallback_trace:
                target = target or fallback_trace.get("_target_entity")
                goal = goal or fallback_trace.get("_goal_entity")
        return (
            self._robotwin_entity_name_spec(target),
            self._robotwin_entity_name_spec(goal),
        )

    def _robotwin_entity_name_spec(self, entity):
        spec = {"roots": set(), "links": set(), "entity_ids": set()}
        if entity is None:
            return spec

        seen = set()

        def collect(item):
            if item is None or id(item) in seen:
                return
            seen.add(id(item))
            spec["entity_ids"].update(self._robotwin_entity_ids(item))
            name = self._robotwin_entity_name(item)
            if name:
                spec["roots"].update(self._robotwin_root_name_variants(name))
            for link_name in self._robotwin_link_names(item):
                spec["links"].update(self._robotwin_link_name_variants(link_name))
            for link in self._robotwin_links(item):
                spec["entity_ids"].update(self._robotwin_entity_ids(link))

        for item in self._iter_robotwin_actor_candidates(entity):
            collect(item)
        return spec

    def _robotwin_entity_name(self, entity):
        get_name = getattr(entity, "get_name", None)
        if callable(get_name):
            try:
                return get_name()
            except Exception:
                return None
        return getattr(entity, "name", None)

    def _robotwin_entity_ids(self, entity):
        ids = set()
        for attr_name in ("get_per_scene_id", "get_global_id"):
            method = getattr(entity, attr_name, None)
            if callable(method):
                try:
                    ids.add(int(method()))
                except Exception:
                    pass
        for attr_name in ("per_scene_id", "global_id"):
            value = getattr(entity, attr_name, None)
            if value is not None:
                try:
                    ids.add(int(value))
                except Exception:
                    pass
        ids.add(id(entity))
        return ids

    def _robotwin_link_names(self, entity):
        return {
            name
            for link in self._robotwin_links(entity)
            for name in [self._robotwin_entity_name(link)]
            if name
        }

    def _robotwin_links(self, entity):
        get_links = getattr(entity, "get_links", None)
        if not callable(get_links):
            return []
        try:
            return list(get_links() or [])
        except Exception:
            return []

    def _robotwin_root_name_variants(self, name):
        text = str(name).strip()
        if not text:
            return set()
        normalized = text.replace("\\", "/")
        return {variant for variant in (text, normalized) if variant}

    def _robotwin_link_name_variants(self, name):
        text = str(name).strip()
        if not text:
            return set()
        normalized = text.replace("\\", "/")
        if normalized.lower() in self._ROBOTWIN_GENERIC_LINK_NAMES:
            return set()
        return {text, normalized}

    def _robotwin_body_matches_object_spec(self, body_name, spec):
        if not body_name or not spec:
            return False
        body_name = str(body_name)
        for root_name in spec.get("roots", set()):
            if self._robotwin_body_matches_root_name(body_name, root_name):
                return True
        body_normalized = body_name.replace("\\", "/")
        return body_name in spec.get("links", set()) or body_normalized in spec.get(
            "links",
            set(),
        )

    def _robotwin_body_matches_root_name(self, body_name, root_name):
        body_name = str(body_name).replace("\\", "/")
        root_name = str(root_name).replace("\\", "/")
        if not body_name or not root_name:
            return False
        if body_name == root_name:
            return True
        if any(
            body_name.startswith(f"{root_name}{delimiter}")
            for delimiter in self._ROBOTWIN_NAME_DELIMITERS
        ):
            return True
        if "/" in body_name and body_name.split("/", 1)[0] == root_name:
            return True
        return False

    def _robotwin_collision_body_type(
        self,
        body_name,
        original_type,
        entity_id,
        target_spec,
        goal_spec,
    ):
        body_name = str(body_name)
        if original_type in {"target", "goal"}:
            return str(original_type)
        target_match = self._robotwin_body_matches_entity_id(
            entity_id,
            target_spec,
        ) or self._robotwin_body_matches_object_spec(body_name, target_spec)
        goal_match = self._robotwin_body_matches_entity_id(
            entity_id,
            goal_spec,
        ) or self._robotwin_body_matches_object_spec(body_name, goal_spec)
        if target_match and not goal_match:
            return "target"
        if goal_match and not target_match:
            return "goal"
        if target_match and goal_match:
            return "task_object_ambiguous"
        if original_type in {"robot", "gripper", "scene"}:
            return str(original_type)
        if body_name in self._ROBOTWIN_SCENE_BODY_NAMES:
            return "scene"
        if body_name.startswith(self._ROBOTWIN_ROBOT_PREFIXES):
            return "robot"
        return "distractor"

    def _robotwin_body_matches_entity_id(self, entity_id, spec):
        if entity_id is None or not spec:
            return False
        try:
            entity_id = int(entity_id)
        except (TypeError, ValueError):
            return False
        return entity_id in spec.get("entity_ids", set())

    def _is_effective_robotwin_collision(self, body1_type, body2_type):
        pair = {body1_type, body2_type}
        if "task_object_ambiguous" in pair:
            return False
        if pair <= {"robot", "gripper"}:
            return False
        if pair & {"robot", "gripper"}:
            return not bool(pair & {"target"})
        if "target" in pair:
            return not bool(pair & {"goal"})
        return False

    def _robotwin_value_for_env(self, value, env_id):
        if value is None:
            return None
        if torch.is_tensor(value):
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

    def _extract_robotwin_object_trace_for_env(self, env_id):
        task = self._robotwin_task_for_env(env_id)
        if task is None:
            return {}

        trace = self._extract_robotwin_reward_trace(task)
        if not trace:
            trace = self._extract_robotwin_task_fallback_trace(task)
        if not trace:
            return {}

        target_entity = trace.pop("_target_entity", None)
        goal_entity = trace.pop("_goal_entity", None)
        target_position = trace.get("target_position")
        goal_position = trace.get("goal_position")
        if target_position is None or goal_position is None:
            return {}

        gripper_position = self._robotwin_gripper_position(
            task,
            target_position=target_position,
        )
        if gripper_position is not None:
            trace["gripper_position"] = gripper_position

        distractors = self._robotwin_distractor_positions(
            task,
            exclude={target_entity, goal_entity},
        )
        if distractors is not None and len(distractors) > 0:
            trace["distractor_positions"] = distractors
        return trace

    def _robotwin_task_for_env(self, env_id):
        try:
            sub_env = self.venv.envs[int(env_id)]
            return getattr(sub_env, "task", None)
        except Exception:
            return None

    def _extract_robotwin_reward_trace(self, task):
        reward = getattr(task, "reward", None)
        reward_tree = self._unwrap_robotwin_reward_tree(reward)
        place_task = self._find_robotwin_place_task(reward_tree)
        if place_task is None:
            return {}

        entity = getattr(place_task, "entity", None)
        target = getattr(place_task, "target", None)
        target_position = self._robotwin_entity_position(
            entity,
            function_point=getattr(place_task, "is_function_point", None),
        )
        goal_position = self._robotwin_target_position(target)
        if target_position is None or goal_position is None:
            return {}
        return {
            "_target_entity": entity,
            "_goal_entity": self._robotwin_target_entity(target),
            "target_position": target_position,
            "goal_position": goal_position,
            "behavior_object_source": "reward_place",
        }

    def _unwrap_robotwin_reward_tree(self, reward):
        if reward is None:
            return None
        for attr in ("task", "_task", "wrapped_task"):
            candidate = getattr(reward, attr, None)
            if candidate is not None:
                return candidate

        for method_name in ("compute_reward", "update", "is_success", "is_fail"):
            method = getattr(reward, method_name, None)
            method_func = getattr(method, "__func__", method)
            closure = getattr(method_func, "__closure__", None)
            if not closure:
                continue
            for cell in closure:
                try:
                    candidate = cell.cell_contents
                except ValueError:
                    continue
                if candidate is reward:
                    continue
                if self._looks_like_robotwin_task_node(candidate):
                    return candidate
        return reward if self._looks_like_robotwin_task_node(reward) else None

    def _looks_like_robotwin_task_node(self, value):
        return hasattr(value, "subtasks") or (
            hasattr(value, "entity") and hasattr(value, "target")
        )

    def _find_robotwin_place_task(self, root):
        candidates = []

        def walk(node):
            if node is None:
                return
            subtasks = getattr(node, "subtasks", None)
            if subtasks is not None:
                for subtask in subtasks:
                    walk(subtask)
                return
            if hasattr(node, "entity") and hasattr(node, "target"):
                candidates.append(node)

        walk(root)
        return candidates[-1] if candidates else None

    def _extract_robotwin_task_fallback_trace(self, task):
        task_name = task.__class__.__name__
        if task_name == "place_empty_cup":
            return self._robotwin_trace_from_attrs(
                task,
                target_attr="cup",
                goal_attr="coaster",
                goal_function_point=0,
                source="fallback_place_empty_cup",
            )
        if task_name == "beat_block_hammer":
            return self._robotwin_trace_from_attrs(
                task,
                target_attr="hammer",
                target_function_point=0,
                goal_attr="block",
                goal_function_point=1,
                source="fallback_beat_block_hammer",
            )
        if task_name == "place_container_plate":
            return self._robotwin_trace_from_attrs(
                task,
                target_attr="container",
                goal_attr="plate",
                source="fallback_place_container_plate",
            )
        if task_name == "move_can_pot":
            return self._robotwin_trace_from_attrs(
                task,
                target_attr="can",
                goal_attr="target_pose",
                source="fallback_move_can_pot",
            )
        if task_name == "lift_pot":
            pot = getattr(task, "pot", None)
            target_position = self._robotwin_entity_position(pot)
            if target_position is None:
                return {}
            goal_position = np.asarray(target_position, dtype=np.float64).copy()
            goal_position[2] = 0.88
            return {
                "_target_entity": pot,
                "target_position": target_position,
                "goal_position": goal_position,
                "behavior_object_source": "fallback_lift_pot",
            }
        if task_name == "handover_block":
            return self._robotwin_trace_from_attrs(
                task,
                target_attr="box",
                target_function_point=0,
                goal_attr="target_box",
                goal_function_point=1,
                source="fallback_handover_block",
            )
        return {}

    def _robotwin_trace_from_attrs(
        self,
        task,
        *,
        target_attr,
        goal_attr,
        source,
        target_function_point=None,
        goal_function_point=None,
    ):
        target_entity = getattr(task, target_attr, None)
        goal_entity = getattr(task, goal_attr, None)
        target_position = self._robotwin_entity_position(
            target_entity,
            function_point=target_function_point,
        )
        goal_position = self._robotwin_entity_position(
            goal_entity,
            function_point=goal_function_point,
        )
        if target_position is None or goal_position is None:
            return {}
        return {
            "_target_entity": target_entity,
            "_goal_entity": goal_entity,
            "target_position": target_position,
            "goal_position": goal_position,
            "behavior_object_source": source,
        }

    def _robotwin_entity_position(self, value, function_point=None):
        if value is None:
            return None
        if function_point is not None and hasattr(value, "get_functional_point"):
            try:
                return self._robotwin_position(value.get_functional_point(function_point, "pose"))
            except Exception:
                try:
                    return self._robotwin_position(value.get_functional_point(function_point))
                except Exception:
                    pass
        return self._robotwin_position(value)

    def _robotwin_target_position(self, target):
        if isinstance(target, tuple) and len(target) >= 2:
            return self._robotwin_entity_position(target[0], function_point=target[1])
        if (
            isinstance(target, list)
            and len(target) >= 2
            and hasattr(target[0], "get_functional_point")
        ):
            return self._robotwin_entity_position(target[0], function_point=target[1])
        return self._robotwin_position(target)

    def _robotwin_target_entity(self, target):
        if isinstance(target, tuple) and len(target) >= 1 and hasattr(target[0], "get_pose"):
            return target[0]
        if (
            isinstance(target, list)
            and len(target) >= 1
            and hasattr(target[0], "get_pose")
        ):
            return target[0]
        return target if hasattr(target, "get_pose") else None

    def _robotwin_position(self, value):
        if value is None:
            return None
        if hasattr(value, "p"):
            return self._as_position_array(value.p)
        if hasattr(value, "get_pose"):
            try:
                return self._robotwin_position(value.get_pose())
            except Exception:
                return None
        return self._as_position_array(value)

    def _as_position_array(self, value):
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if arr.size < 3 or not np.isfinite(arr[:3]).all():
            return None
        return arr[:3].copy()

    def _robotwin_distractor_positions(self, task, exclude):
        positions = []
        seen = {id(item) for item in exclude if item is not None}
        for name, value in getattr(task, "__dict__", {}).items():
            if self._skip_robotwin_object_attr(name):
                continue
            for item in self._iter_robotwin_actor_candidates(value):
                if item is None or id(item) in seen:
                    continue
                pos = self._robotwin_entity_position(item)
                if pos is None:
                    continue
                seen.add(id(item))
                positions.append(pos)
                if len(positions) >= 32:
                    return np.stack(positions, axis=0)
        if not positions:
            return None
        return np.stack(positions, axis=0)

    def _robotwin_gripper_position(self, task, target_position=None):
        robot = getattr(task, "robot", None)
        if robot is None:
            return None

        left = self._robotwin_robot_pose(
            robot,
            ("get_left_tcp_pose", "get_left_ee_pose"),
        )
        right = self._robotwin_robot_pose(
            robot,
            ("get_right_tcp_pose", "get_right_ee_pose"),
        )
        single = self._robotwin_robot_pose(
            robot,
            ("get_tcp_pose", "get_ee_pose"),
        )

        candidates = []
        for side, position in (("left", left), ("right", right), ("single", single)):
            if position is not None:
                candidates.append((side, position))
        if not candidates:
            return None
        if target_position is not None:
            target = self._as_position_array(target_position)
            if target is not None:
                _, position = min(
                    candidates,
                    key=lambda item: float(np.linalg.norm(item[1] - target)),
                )
                return position
        if single is not None:
            return single
        if left is not None and right is not None:
            return (left + right) / 2.0
        return candidates[0][1]

    def _robotwin_robot_pose(self, robot, method_names):
        for method_name in method_names:
            method = getattr(robot, method_name, None)
            if not callable(method):
                continue
            try:
                position = self._robotwin_position(method())
            except Exception:
                position = None
            if position is not None:
                return position
        return None

    def _skip_robotwin_object_attr(self, name):
        lowered = str(name).lower()
        skip_tokens = (
            "robot",
            "scene",
            "camera",
            "viewer",
            "reward",
            "planner",
            "table",
            "wall",
            "ground",
            "episode",
            "info",
            "prohibit",
        )
        return any(token in lowered for token in skip_tokens)

    def _iter_robotwin_actor_candidates(self, value):
        def yield_actor(item):
            if not hasattr(item, "get_pose"):
                return
            yield item
            actor = getattr(item, "actor", None)
            if actor is not None and actor is not item:
                yield actor

        if hasattr(value, "get_pose"):
            yield from yield_actor(value)
            return
        if isinstance(value, dict):
            iterable = value.values()
        elif isinstance(value, (str, bytes, np.ndarray)):
            return
        elif isinstance(value, Iterable):
            iterable = value
        else:
            return
        for item in iterable:
            yield from yield_actor(item)

    def _cal_chunk_rewards(self, step_reward, chunk_step, terminations, infos):
        n_steps_to_run = np.array(
            [[0] for i in range(self.num_envs)]
        )  # infos.get("n_steps_to_run", np.array([[0] for i in range(self.num_envs)]))

        n_steps_to_run = torch.as_tensor(
            np.array(n_steps_to_run).reshape(-1), device=self.device
        )
        chunk_rewards = torch.zeros(self.num_envs, chunk_step, device=self.device)
        for env_id in range(self.num_envs):
            steps_left = n_steps_to_run[env_id]
            reward = step_reward[env_id]
            start_idx = chunk_step - steps_left - 1

            if terminations[env_id] and start_idx > 0:
                if self.use_rel_reward:
                    chunk_rewards[env_id, start_idx] = reward
                else:
                    chunk_rewards[env_id, start_idx:] = reward

        return chunk_rewards

    def reset(
        self,
        env_idx: Optional[Union[int, list[int]]] = None,
        env_seeds=None,
    ):
        if self._is_start:
            self._is_start = False

        env_seeds = self.reset_state_ids.tolist() if env_seeds is None else env_seeds

        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
        raw_obs = self.venv.get_obs()
        infos = {}

        self._reset_metrics(env_idx)
        if self.enable_behavior_object_info:
            if not hasattr(self, "_behavior_initial_positions"):
                self._behavior_initial_positions = {}
            reset_ids = range(self.num_envs) if env_idx is None else env_idx
            for env_id in reset_ids:
                trace = self._extract_robotwin_object_trace_for_env(int(env_id))
                self._behavior_initial_positions[int(env_id)] = {
                    key: np.asarray(trace[key], dtype=np.float64).copy()
                    for key in ("target_position", "goal_position")
                    if trace.get(key) is not None
                }

        extracted_obs = self._extract_obs_image(raw_obs)

        return extracted_obs, infos

    def step(
        self, actions: Union[torch.Tensor, np.ndarray, dict] = None, auto_reset=True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if actions is None:
            assert self._is_start, "Actions must be provided after the first reset."

        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        elif isinstance(actions, dict):
            actions = actions.get("actions", actions)

        # [n_envs, horizon, action_dim]
        if len(actions.shape) == 2:
            # [n_envs, action_dim] -> [n_envs, 1, action_dim]
            actions = actions[:, None, :]

        raw_obs, step_reward, terminations, truncations, info_list = self.venv.step(
            actions
        )
        extracted_obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)
        infos = self._append_behavior_object_info(infos)
        infos = self._append_behavior_collision_info(infos)

        if isinstance(terminations, list):
            terminations = torch.as_tensor(
                np.array(terminations).reshape(-1), device=self.device
            )
        if isinstance(truncations, list):
            truncations = torch.as_tensor(
                np.array(truncations).reshape(-1), device=self.device
            )

        if self.use_custom_reward:
            step_reward = self._calc_step_reward(terminations)
        else:
            if isinstance(step_reward, list):
                step_reward = torch.as_tensor(
                    np.array(step_reward, dtype=np.float32).reshape(-1),
                    device=self.device,
                )

        self._elapsed_steps += actions.shape[1]
        truncated = self._elapsed_steps >= self.cfg.max_episode_steps
        if truncated.any():
            truncations = torch.logical_or(truncated, truncations)

        infos = self._record_metrics(step_reward, infos)

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    infos["episode"]["success_at_end"] = infos["success"].clone()

        dones = torch.logical_or(terminations, truncations)

        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            extracted_obs, infos = self._handle_auto_reset(dones, extracted_obs, infos)

        return extracted_obs, step_reward, terminations, truncations, infos

    def chunk_step(self, chunk_actions):
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.cpu().numpy()

        # chunk_actions: [num_envs, chunk_step, action_dim]
        num_envs = chunk_actions.shape[0]
        chunk_step = chunk_actions.shape[1]
        obs_list = []
        infos_list = []

        raw_obs, step_reward, terminations, truncations, info_list = self.venv.step(
            chunk_actions
        )
        extracted_obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)
        infos = self._append_behavior_object_info(infos)
        infos = self._append_behavior_collision_info(infos)
        obs_list.append(extracted_obs)
        infos_list.append(infos)
        if isinstance(terminations, list):
            terminations = torch.as_tensor(
                np.array(terminations).reshape(-1), device=self.device
            )
        if isinstance(truncations, list):
            truncations = torch.as_tensor(
                np.array(truncations).reshape(-1), device=self.device
            )

        if self.use_custom_reward:
            step_reward = self._calc_step_reward(terminations)
        else:
            if isinstance(step_reward, list):
                step_reward = torch.as_tensor(
                    np.array(step_reward, dtype=np.float32).reshape(-1),
                    device=self.device,
                )

        chunk_rewards = self._cal_chunk_rewards(
            step_reward, chunk_step, terminations, infos
        )

        self._elapsed_steps += chunk_actions.shape[1]
        truncated = self._elapsed_steps >= self.cfg.max_episode_steps
        if truncated.any():
            truncations = torch.logical_or(truncated, truncations)

        infos = self._record_metrics(step_reward, infos)

        # Preserve real episode completion before batching masks termination.
        # RoboTwin executes an interpolated chunk; its policy-step endpoint is
        # the chunk boundary, independent of the outer rollout's reset policy.
        real_dones = torch.logical_or(terminations.bool(), truncations.bool())
        if not hasattr(self, "_episode_closed_mask"):
            self._episode_closed_mask = torch.zeros_like(real_dones)
        new_ends = real_dones & ~self._episode_closed_mask
        chunk_episode_ends = torch.zeros(
            (num_envs, chunk_step), dtype=torch.bool, device=real_dones.device
        )
        chunk_episode_ends[:, -1] = new_ends
        self._episode_closed_mask |= real_dones

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    infos["episode"]["success_at_end"] = infos["success"].clone()

        past_dones = torch.logical_or(terminations, truncations)
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones, obs_list[-1], infos_list[-1]
            )

        chunk_terminations = torch.zeros((num_envs, chunk_step))
        chunk_terminations[:, -1] = terminations

        chunk_truncations = torch.zeros((num_envs, chunk_step))
        chunk_truncations[:, -1] = truncations

        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            chunk_episode_ends,
            infos_list,
        )

    def _handle_auto_reset(self, dones, extracted_obs, infos):
        final_obs = extracted_obs.copy()
        env_idx = torch.arange(0, self.num_envs, device=self.device)[dones]
        final_info = infos.copy()
        if self.cfg.is_eval:
            self.update_reset_state_ids(env_idx=env_idx)

        extracted_obs, infos = self.reset(env_idx=env_idx.tolist())
        for key in (
            "artifact_frames",
            "artifact_fps",
            "artifact_resolution",
            "artifact_native_resolution",
            "artifact_source_resolution",
            "artifact_frame_source",
        ):
            if key in final_info:
                infos[key] = final_info[key]
        # gymnasium calls it final observation but it really is just o_{t+1} or the true next observation
        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = dones
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return extracted_obs, infos

    def close(self, clear_cache=True):
        if hasattr(self, "venv"):
            self.venv.close(clear_cache)

    def sample_action_space(self):
        return np.random.randn(self.num_envs, self.horizon, 14)

    def _init_reset_state_ids(self):
        if self.cfg.get("seeds_path", None) is not None and os.path.exists(
            self.cfg.seeds_path
        ):
            with open(self.cfg.seeds_path, "r") as f:
                data = json.load(f)
            success_seeds = data[self.task_name].get("success_seeds", None)
            if success_seeds is not None:
                success_seeds = torch.as_tensor(success_seeds, dtype=torch.long)
                self._generator = torch.Generator()
                self._generator.manual_seed(self.seed)
                shuffled_indices = torch.randperm(
                    success_seeds.numel(), generator=self._generator
                )
                shuffled_seeds = success_seeds[shuffled_indices]
                # Drop last to make total divisible by num_group
                total_seeds = shuffled_seeds.numel()
                keep_count = (total_seeds // self.num_group) * self.num_group
                self.success_seeds = shuffled_seeds[:keep_count]
                self._current_seed_index = 0
            else:
                self.success_seeds = None
                self._current_seed_index = 0
        else:
            self.success_seeds = None
            self._current_seed_index = 0

        if not hasattr(self, "_generator"):
            self._generator = torch.Generator()
            self._generator.manual_seed(self.seed)
        self.update_reset_state_ids()

    def update_reset_state_ids(self, env_idx=None):
        if self.use_fixed_reset_state_ids and hasattr(self, "reset_state_ids"):
            return

        if env_idx is not None and hasattr(self, "reset_state_ids"):
            if self.success_seeds is not None:
                total_seeds = self.success_seeds.numel()
                indices = (
                    torch.arange(self.num_group, device=self.success_seeds.device)
                    + self._current_seed_index
                ) % total_seeds
                reset_state_ids = self.success_seeds[indices]
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
                self._current_seed_index = (
                    self._current_seed_index + self.num_group
                ) % total_seeds
            else:
                reset_state_ids = torch.randint(
                    low=10000,
                    high=200000,
                    size=(self.num_group,),
                    generator=self._generator,
                )
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
            for idx in env_idx:
                self.reset_state_ids[idx] = reset_state_ids[idx]
        else:
            if self.success_seeds is not None:
                total_seeds = self.success_seeds.numel()
                indices = (
                    torch.arange(self.num_group, device=self.success_seeds.device)
                    + self._current_seed_index
                ) % total_seeds
                reset_state_ids = self.success_seeds[indices]
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
                self._current_seed_index = (
                    self._current_seed_index + self.num_group
                ) % total_seeds
            else:
                reset_state_ids = torch.randint(
                    low=10000,
                    high=200000,
                    size=(self.num_group,),
                    generator=self._generator,
                )
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
            self.reset_state_ids = reset_state_ids

    def check_seeds(self, seeds):
        resutls = self.venv.check_seeds(seeds)

        return resutls
