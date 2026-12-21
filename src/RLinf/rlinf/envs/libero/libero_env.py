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

import copy
import glob
import importlib
import logging
import os
import sys
from typing import Optional, Union

import gym
import numpy as np
import torch
from omegaconf.omegaconf import OmegaConf
from PIL import Image

from rlinf.envs.libero.privileged_reward import LiberoPrivilegedRewardMixin
from rlinf.envs.libero.utils import (
    get_benchmark_overridden,
    get_libero_image,
    get_libero_type,
    get_libero_wrist_image,
    prefer_local_libero_source,
    quat2axisangle,
)
from rlinf.envs.libero.venv import ReconfigureSubprocEnv
from rlinf.envs.utils import list_of_dict_to_dict_of_list, to_tensor

logger = logging.getLogger(__name__)


prefer_local_libero_source()

libero_type = get_libero_type()

if libero_type in ["pro", "plus"]:
    sys.path[:] = [p for p in sys.path if "opt/libero" not in p]
    LIBERO_PKG_NAME = f"libero{libero_type}"
    LIBERO_MAIN_MODULE_PATH = f"{LIBERO_PKG_NAME}.{LIBERO_PKG_NAME}"
    try:
        real_libero_pkg = importlib.import_module(LIBERO_PKG_NAME)
        real_libero_core = importlib.import_module(LIBERO_MAIN_MODULE_PATH)

        try:
            real_libero_benchmark = importlib.import_module(
                f"{LIBERO_MAIN_MODULE_PATH}.benchmark"
            )
        except ImportError:
            real_libero_benchmark = importlib.import_module(
                f"{LIBERO_PKG_NAME}.benchmark"
            )

        try:
            real_libero_envs = importlib.import_module(
                f"{LIBERO_MAIN_MODULE_PATH}.envs"
            )
        except ImportError:
            real_libero_envs = importlib.import_module(f"{LIBERO_PKG_NAME}.envs")

        sys.modules["libero"] = real_libero_pkg
        sys.modules["libero.libero"] = real_libero_core
        sys.modules["libero.libero.benchmark"] = real_libero_benchmark
        sys.modules["libero.libero.envs"] = real_libero_envs
    except ImportError as e:
        print(
            f"[Main Process Routing Error] Failed to import '{LIBERO_MAIN_MODULE_PATH}'. Error: {e}"
        )

if libero_type == "pro":
    from liberopro.liberopro.benchmark import Benchmark
elif libero_type == "plus":
    from liberoplus.liberoplus.benchmark import Benchmark
else:
    from libero.libero.benchmark import Benchmark


class LiberoEnv(LiberoPrivilegedRewardMixin, gym.Env):
    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.seed_offset = seed_offset
        self.cfg = cfg
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.seed = self.cfg.seed + seed_offset
        self._is_start = True
        self.num_envs = num_envs
        self.group_size = self.cfg.group_size
        self.num_group = self.num_envs // self.group_size
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.specific_reset_id = cfg.get("specific_reset_id", None)

        self.ignore_terminations = cfg.ignore_terminations
        self.auto_reset = cfg.auto_reset
        self._enable_behavior_object_info = bool(
            cfg.get("enable_behavior_object_info", False)
        )
        self._init_privileged_reward(cfg)

        self._generator = np.random.default_rng(seed=self.seed)
        self._generator_ordered = np.random.default_rng(seed=0)
        self.start_idx = 0

        self.task_suite: Benchmark = get_benchmark_overridden(cfg.task_suite_name)()

        # task filtering: None = no filter, [6] = only task 6, etc.
        self.task_ids_filter = cfg.get("task_ids_filter", None)
        if self.task_ids_filter is not None:
            self.task_ids_filter = list(self.task_ids_filter)

        self._compute_total_num_group_envs()
        self.reset_state_ids_all = self.get_reset_state_ids_all()
        self.update_reset_state_ids()
        self._init_task_and_trial_ids()
        self._init_env()

        self.prev_step_reward = np.zeros(self.num_envs)
        self.use_rel_reward = cfg.use_rel_reward
        self.use_step_penalty = getattr(cfg, "use_step_penalty", False)

        self._init_metrics()
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._episode_closed_mask = np.zeros(self.num_envs, dtype=bool)

        self.video_cfg = cfg.video_cfg
        self.rubrics_capture = self.video_cfg.get("rubrics_capture", {}) or {}
        self.current_raw_obs = None

    def _init_env(self):
        env_fns = self.get_env_fns()
        self.env = ReconfigureSubprocEnv(env_fns)
        self._sync_behavior_object_info_flag()
        if self._privileged_reward_enabled:
            self.env.set_env_attr("privileged_reward_mode", self._privileged_reward.mode)

    @property
    def enable_behavior_object_info(self):
        return self._enable_behavior_object_info

    @enable_behavior_object_info.setter
    def enable_behavior_object_info(self, value):
        self._enable_behavior_object_info = bool(value)
        self._sync_behavior_object_info_flag()

    def _sync_behavior_object_info_flag(self):
        env = getattr(self, "env", None)
        if env is None:
            return
        try:
            env.set_env_attr(
                "enable_behavior_object_info",
                self._enable_behavior_object_info,
            )
        except Exception as exc:
            logger.debug(
                "[LiberoEnv] failed to sync behavior object info flag: %s", exc
            )

    def get_env_fns(self):
        env_fn_params = self.get_env_fn_params()
        env_fns = []

        current_type_val = get_libero_type()

        for env_fn_param in env_fn_params:

            def env_fn(param=env_fn_param, _type_val=current_type_val):
                os.environ["LIBERO_TYPE"] = _type_val
                seed = param.pop("seed")

                if _type_val in ["pro", "plus"]:
                    sys.path[:] = [p for p in sys.path if "opt/libero" not in p]

                    pkg_name = f"libero{_type_val}"
                    core_name = f"{pkg_name}.{pkg_name}"

                    try:
                        real_pkg = importlib.import_module(pkg_name)
                        real_core = importlib.import_module(core_name)
                        real_bench = importlib.import_module(f"{core_name}.benchmark")
                        real_envs = importlib.import_module(f"{core_name}.envs")

                        sys.modules["libero"] = real_pkg
                        sys.modules["libero.libero"] = real_core
                        sys.modules["libero.libero.benchmark"] = real_bench
                        sys.modules["libero.libero.envs"] = real_envs

                        loaded_path = os.path.dirname(real_core.__file__)
                        os.environ["LIBERO_ASSET_ROOT"] = os.path.join(
                            loaded_path, "assets"
                        )
                        os.environ["LIBERO_BDDL_PATH"] = os.path.join(
                            loaded_path, "bddl_files"
                        )
                        os.environ["LIBERO_INIT_STATES_PATH"] = os.path.join(
                            loaded_path, "init_files"
                        )

                        WorkerEnv = real_envs.OffScreenRenderEnv

                    except ImportError as e:
                        print(f"[Worker Env Error] {e}")
                        raise e
                else:
                    from libero.libero.envs import OffScreenRenderEnv as WorkerEnv

                env = WorkerEnv(**param)
                env.seed(seed)
                return env

            env_fns.append(env_fn)
        return env_fns

    def get_env_fn_params(self, env_idx=None):
        env_fn_params = []
        base_env_args = OmegaConf.to_container(self.cfg.init_params, resolve=True)

        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard")
            if hasattr(self.cfg, "get")
            else "standard",
        )
        raw_suffix = os.environ.get(
            "LIBERO_SUFFIX",
            os.environ.get(
                "LIBERO_PERTURBATION",
                self.cfg.get("perturbation_suffix", None)
                if hasattr(self.cfg, "get")
                else None,
            ),
        )
        if variant == "pro":
            import liberopro.liberopro as l_pro

            bddl_root = l_pro.get_libero_path("bddl_files")
        elif variant == "plus":
            import liberoplus.liberoplus as l_plus

            bddl_root = l_plus.get_libero_path("bddl_files")
        else:
            from libero.libero import get_libero_path

            bddl_root = get_libero_path("bddl_files")

        suite_name = self.cfg.task_suite_name.lower()
        suite_keyword = suite_name.replace("libero_", "").strip()

        task_descriptions = []
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        for env_id in range(self.num_envs):
            if env_id not in env_idx:
                task_descriptions.append(
                    self.task_descriptions[env_id]
                    if hasattr(self, "task_descriptions")
                    else ""
                )
                continue

            task = self.task_suite.get_task(self.task_ids[env_id])
            folder_name = task.problem_folder
            file_name = task.bddl_file
            original_path = os.path.join(bddl_root, folder_name, file_name)

            final_path = original_path

            if variant == "pro":
                pro_suffix = raw_suffix.replace(".bddl", "") if raw_suffix else None

                if pro_suffix == "all":
                    valid_perts = ["_lan", "_object", "_swap", "_task"]

                    all_sub_dirs = [
                        d
                        for d in os.listdir(bddl_root)
                        if os.path.isdir(os.path.join(bddl_root, d))
                        and suite_keyword in d
                        and any(d.endswith(pert) for pert in valid_perts)
                    ]

                    core_task_name = file_name.replace(".bddl", "")
                    all_candidates = []

                    for sub_dir in all_sub_dirs:
                        target_dir_path = os.path.join(bddl_root, sub_dir)
                        matches = [
                            os.path.join(target_dir_path, f)
                            for f in os.listdir(target_dir_path)
                            if core_task_name in f and f.endswith(".bddl")
                        ]
                        all_candidates.extend(matches)

                    if all_candidates:
                        all_candidates.sort()
                        if getattr(self.cfg, "is_eval", False):
                            idx_offset = (
                                list(env_idx).index(env_id) if env_id in env_idx else 0
                            )
                            final_path = all_candidates[
                                (self.seed + idx_offset) % len(all_candidates)
                            ]
                        else:
                            final_path = self._generator.choice(all_candidates)

            elif variant == "plus":
                plus_suffix = raw_suffix.replace(".bddl", "") if raw_suffix else None
                if plus_suffix == "all":
                    clean_name = file_name.replace(".bddl", "")
                    for marker in [
                        "_view",
                        "_initstate",
                        "_noise",
                        "_sample",
                        "_light",
                        "_table",
                        "_add_1",
                        "_lan",
                        "_language",
                        "_copy",
                        "_level",
                        "_tb",
                    ]:
                        if marker in clean_name:
                            clean_name = clean_name.split(marker)[0]
                            break

                    suite_pattern = folder_name.replace("_", "").lower()
                    all_dirs = [
                        d
                        for d in os.listdir(bddl_root)
                        if os.path.isdir(os.path.join(bddl_root, d))
                    ]
                    search_dirs = [
                        os.path.join(bddl_root, d)
                        for d in all_dirs
                        if suite_pattern in d.lower().replace("_", "")
                    ]

                    if not search_dirs:
                        search_dirs = [os.path.join(bddl_root, folder_name)]

                    all_candidates = []
                    for target_dir in search_dirs:
                        matches = [
                            f
                            for f in glob.glob(os.path.join(target_dir, "*.bddl"))
                            if clean_name in os.path.basename(f)
                        ]
                        all_candidates.extend(matches)

                    if all_candidates:
                        all_candidates.sort()
                        if getattr(self.cfg, "is_eval", False):
                            idx_offset = (
                                list(env_idx).index(env_id) if env_id in env_idx else 0
                            )
                            final_path = all_candidates[
                                (self.seed + idx_offset) % len(all_candidates)
                            ]
                        else:
                            final_path = self._generator.choice(all_candidates)

            env_fn_params.append(
                {
                    **base_env_args,
                    "bddl_file_name": final_path,
                    "seed": self.seed,
                }
            )
            task_descriptions.append(task.language)

        self.task_descriptions = task_descriptions
        return env_fn_params

    def _compute_total_num_group_envs(self):
        self.total_num_group_envs = 0
        self.trial_id_bins = []
        for task_id in range(self.task_suite.get_num_tasks()):
            if self.task_ids_filter is not None and task_id not in self.task_ids_filter:
                self.trial_id_bins.append(0)
                continue
            task_num_trials = len(self.task_suite.get_task_init_states(task_id))
            self.trial_id_bins.append(task_num_trials)
            self.total_num_group_envs += task_num_trials
        self.cumsum_trial_id_bins = np.cumsum(self.trial_id_bins)

    def update_reset_state_ids(self):
        if self.cfg.is_eval or self.cfg.use_ordered_reset_state_ids:
            reset_state_ids = self._get_ordered_reset_state_ids(self.num_group)
        else:
            reset_state_ids = self._get_random_reset_state_ids(self.num_group)
        self.reset_state_ids = reset_state_ids.repeat(self.group_size)

    def _init_task_and_trial_ids(self):
        self.task_ids, self.trial_ids = (
            self._get_task_and_trial_ids_from_reset_state_ids(self.reset_state_ids)
        )

    def _get_random_reset_state_ids(self, num_reset_states):
        if self.specific_reset_id is not None:
            reset_state_ids = self.specific_reset_id * np.ones(
                (num_reset_states,), dtype=int
            )
        else:
            reset_state_ids = self._generator.integers(
                low=0, high=self.total_num_group_envs, size=(num_reset_states,)
            )
        return reset_state_ids

    def get_reset_state_ids_all(self):
        reset_state_ids = np.arange(self.total_num_group_envs)
        valid_size = len(reset_state_ids) - (
            len(reset_state_ids) % self.total_num_processes
        )
        self._generator_ordered.shuffle(reset_state_ids)
        reset_state_ids = reset_state_ids[:valid_size]
        reset_state_ids = reset_state_ids.reshape(self.total_num_processes, -1)
        return reset_state_ids

    def _get_ordered_reset_state_ids(self, num_reset_states):
        if self.specific_reset_id is not None:
            reset_state_ids = self.specific_reset_id * np.ones(
                (self.num_group,), dtype=int
            )
        else:
            if self.start_idx + num_reset_states > len(self.reset_state_ids_all[0]):
                self.reset_state_ids_all = self.get_reset_state_ids_all()
                self.start_idx = 0
            reset_state_ids = self.reset_state_ids_all[self.seed_offset][
                self.start_idx : self.start_idx + num_reset_states
            ]
            self.start_idx = self.start_idx + num_reset_states
        return reset_state_ids

    def _get_task_and_trial_ids_from_reset_state_ids(self, reset_state_ids):
        task_ids = []
        trial_ids = []
        # get task id and trial id from reset state ids
        for reset_state_id in reset_state_ids:
            start_pivot = 0
            for task_id, end_pivot in enumerate(self.cumsum_trial_id_bins):
                if reset_state_id < end_pivot and reset_state_id >= start_pivot:
                    task_ids.append(task_id)
                    trial_ids.append(reset_state_id - start_pivot)
                    break
                start_pivot = end_pivot

        return np.array(task_ids), np.array(trial_ids)

    def _get_reset_states(self, env_idx):
        if env_idx is None:
            env_idx = np.arange(self.num_envs)
        init_state = [
            self.task_suite.get_task_init_states(self.task_ids[env_id])[
                self.trial_ids[env_id]
            ]
            for env_id in env_idx
        ]
        return init_state

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def info_logging_keys(self):
        return []

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = np.zeros(self.num_envs, dtype=bool)
        self.fail_once = np.zeros(self.num_envs, dtype=bool)
        self.returns = np.zeros(self.num_envs)

    def _reset_metrics(self, env_idx=None):
        if env_idx is not None:
            mask = np.zeros(self.num_envs, dtype=bool)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            self.success_once[mask] = False
            self.fail_once[mask] = False
            self.returns[mask] = 0
            self._elapsed_steps[env_idx] = 0
        else:
            self.prev_step_reward[:] = 0
            self.success_once[:] = False
            self.fail_once[:] = False
            self.returns[:] = 0.0
            self._elapsed_steps[:] = 0

    def _record_metrics(self, step_reward, terminations, infos):
        episode_info = {}
        self.returns += step_reward
        self.success_once = self.success_once | terminations
        episode_info["success_once"] = self.success_once.copy()
        episode_info["return"] = self.returns.copy()
        episode_info["episode_len"] = self.elapsed_steps.copy()
        episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
        infos["episode"] = to_tensor(episode_info)
        return infos

    def _extract_image_and_state(self, obs):
        return {
            "full_image": get_libero_image(obs),
            "wrist_image": get_libero_wrist_image(obs),
            "state": np.concatenate(
                [
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]
            ),
        }

    def _wrap_obs(self, obs_list):
        images_and_states_list = []
        for obs in obs_list:
            images_and_states = self._extract_image_and_state(obs)
            images_and_states_list.append(images_and_states)

        images_and_states = to_tensor(
            list_of_dict_to_dict_of_list(images_and_states_list)
        )

        full_image_tensor = torch.stack(
            [value.clone() for value in images_and_states["full_image"]]
        )
        wrist_image_tensor = torch.stack(
            [value.clone() for value in images_and_states["wrist_image"]]
        )

        states = images_and_states["state"]

        obs = {
            "main_images": full_image_tensor,
            "wrist_images": wrist_image_tensor,
            "states": states,
            "task_descriptions": self.task_descriptions,
        }
        return obs

    def _get_rubrics_capture_value(self, key, default=None):
        cfg = self.rubrics_capture
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        if hasattr(cfg, "get"):
            try:
                return cfg.get(key, default)
            except Exception:
                pass
        return getattr(cfg, key, default)

    def _normalize_rendered_artifact_images(self, rendered):
        if rendered is None:
            return None
        if isinstance(rendered, np.ndarray):
            if rendered.ndim == 3:
                frames = [rendered]
            elif rendered.ndim == 4:
                frames = [rendered[i] for i in range(rendered.shape[0])]
            else:
                return None
        elif isinstance(rendered, (list, tuple)):
            frames = []
            for item in rendered:
                if item is None:
                    return None
                if isinstance(item, dict):
                    if item.get("agentview_image") is not None:
                        item = item["agentview_image"]
                    elif item.get("rgb") is not None:
                        item = item["rgb"]
                    else:
                        item = item.get("image")
                arr = np.asarray(item)
                if arr.ndim != 3:
                    return None
                frames.append(arr)
        else:
            return None
        if len(frames) != self.num_envs:
            return None
        return [self._format_libero_artifact_image(frame) for frame in frames]

    def _format_libero_artifact_image(self, frame):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8:
            if frame.max() <= 1:
                frame = (frame * 255).clip(0, 255).astype(np.uint8)
            else:
                frame = frame.clip(0, 255).astype(np.uint8)
        if frame.shape[-1] == 4:
            frame = frame[:, :, :3]
        return frame[::-1, ::-1]

    def _render_artifact_images(self):
        target_h = self._get_rubrics_capture_value("camera_height")
        target_w = self._get_rubrics_capture_value("camera_width")
        camera_name = self._get_rubrics_capture_value("camera_name", "agentview")
        render_kwargs = {"camera_name": camera_name}
        if target_h is not None:
            render_kwargs["height"] = int(target_h)
        if target_w is not None:
            render_kwargs["width"] = int(target_w)
        try:
            rendered = self.env.render(**render_kwargs)
        except Exception:
            return None
        return self._normalize_rendered_artifact_images(rendered)

    def _resize_artifact_image(self, frame):
        target_h = self._get_rubrics_capture_value("camera_height")
        target_w = self._get_rubrics_capture_value("camera_width")
        resized = False
        source_resolution = [int(frame.shape[0]), int(frame.shape[1])]
        if target_h is not None and target_w is not None:
            target_h = int(target_h)
            target_w = int(target_w)
            if frame.shape[0] != target_h or frame.shape[1] != target_w:
                frame = np.array(Image.fromarray(frame).resize((target_w, target_h)))
                resized = True
        return frame, source_resolution, resized

    def _build_rubrics_artifact_info(self, raw_obs_list):
        if not bool(self._get_rubrics_capture_value("enabled", False)):
            return {}
        rendered_frames = self._render_artifact_images()
        used_render = rendered_frames is not None
        raw_frames = rendered_frames
        raw_source = "render"
        if raw_frames is None:
            raw_frames = [get_libero_image(obs) for obs in raw_obs_list]
            raw_source = "agentview_image"

        frames = []
        source_resolutions = []
        resized_flags = []
        frame_sources = []
        for frame in raw_frames:
            frame, source_resolution, resized = self._resize_artifact_image(frame)
            frames.append(frame)
            source_resolutions.append(source_resolution)
            resized_flags.append(resized)
            if raw_source == "render":
                frame_sources.append("render_resize" if resized else "render")
            else:
                frame_sources.append(
                    "agentview_image_resize" if resized else "agentview_image"
                )

        native_flags = [used_render and not resized for resized in resized_flags]
        if (
            bool(self._get_rubrics_capture_value("native_resolution_required", False))
            and not all(native_flags)
        ):
            raise RuntimeError(
                "rubrics_capture.native_resolution_required=true but LIBERO "
                "artifact frame was not produced at native target resolution "
                f"source={frame_sources} source_resolutions={source_resolutions}"
            )

        return {
            "artifact_frames": [[frame] for frame in frames],
            "artifact_fps": [
                int(self._get_rubrics_capture_value("fps", self.video_cfg.get("fps", 1)))
            ]
            * self.num_envs,
            "artifact_resolution": [
                [int(frame.shape[0]), int(frame.shape[1])] for frame in frames
            ],
            "artifact_native_resolution": native_flags,
            "artifact_source_resolution": source_resolutions,
            "artifact_frame_source": frame_sources,
        }

    def _reconfigure(self, reset_state_ids, env_idx):
        reconfig_env_idx = []
        task_ids, trial_ids = self._get_task_and_trial_ids_from_reset_state_ids(
            reset_state_ids
        )
        for j, env_id in enumerate(env_idx):
            task_changed = self.task_ids[env_id] != task_ids[j]
            self.task_ids[env_id] = task_ids[j]
            self.trial_ids[env_id] = trial_ids[j]
            if task_changed or not getattr(self.cfg, "is_eval", False):
                reconfig_env_idx.append(env_id)
        if reconfig_env_idx:
            env_fn_params = self.get_env_fn_params(reconfig_env_idx)
            self.env.reconfigure_env_fns(env_fn_params, reconfig_env_idx)
        self.env.seed(self.seed * len(env_idx))
        self.env.reset(id=env_idx)
        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard")
            if hasattr(self.cfg, "get")
            else "standard",
        )
        if variant != "plus":
            init_state = self._get_reset_states(env_idx=env_idx)
            self.env.set_init_state(init_state=init_state, id=env_idx)

    def reset(
        self,
        env_idx: Optional[Union[int, list[int], np.ndarray]] = None,
        reset_state_ids=None,
    ):
        if env_idx is None:
            env_idx = np.arange(self.num_envs)
        env_idx = np.atleast_1d(env_idx).astype(int)

        if self.is_start:
            reset_state_ids = (
                self.reset_state_ids if self.use_fixed_reset_state_ids else None
            )
            self._is_start = False

        if reset_state_ids is None:
            num_reset_states = len(env_idx)
            reset_state_ids = self._get_random_reset_state_ids(num_reset_states)

        self._reconfigure(reset_state_ids, env_idx)
        for _ in range(15):
            zero_actions = np.zeros((len(env_idx), 7))
            if self.cfg.reset_gripper_open:
                zero_actions[:, -1] = -1
            raw_obs, _reward, terminations, info_lists = self.env.step(
                zero_actions, env_idx
            )
        if self.current_raw_obs is None:
            self.current_raw_obs = [None] * self.num_envs
        for i, idx in enumerate(env_idx):
            self.current_raw_obs[idx] = raw_obs[i]

        # The final settling step is the initial state for policy execution.
        # Keep per-env copies so partial resets cannot overwrite other episodes.
        if self.enable_behavior_object_info:
            if not hasattr(self, "_behavior_initial_positions"):
                self._behavior_initial_positions = {}
            for index, env_id in enumerate(env_idx):
                info = info_lists[index]
                self._behavior_initial_positions[int(env_id)] = {
                    key: np.asarray(info[key], dtype=np.float64).copy()
                    for key in ("target_position", "goal_position")
                    if info.get(key) is not None
                }

        obs = self._wrap_obs(self.current_raw_obs)
        self._reset_metrics(env_idx)
        self._episode_closed_mask[env_idx] = False
        self._reset_privileged_reward(env_idx, info_lists)
        infos = {}
        return obs, infos

    def step(self, actions=None, auto_reset=True):
        """Step the environment with the given actions."""
        if getattr(self, "_privileged_reward_enabled", False):
            return self._step_privileged(actions, auto_reset=auto_reset)
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()

        self._elapsed_steps += 1
        raw_obs, _reward, terminations, info_lists = self.env.step(actions)
        self.current_raw_obs = raw_obs
        infos = list_of_dict_to_dict_of_list(info_lists, strict=False)
        truncations = self.elapsed_steps >= self.cfg.max_episode_steps
        obs = self._wrap_obs(raw_obs)

        step_reward = self._calc_step_reward(terminations)

        infos = self._record_metrics(step_reward, terminations, infos)
        if self.enable_behavior_object_info:
            initial = getattr(self, "_behavior_initial_positions", {})
            for key in ("target_position", "goal_position"):
                infos[f"initial_{key}"] = [
                    initial.get(env_id, {}).get(key)
                    for env_id in range(self.num_envs)
                ]
        if self._get_rubrics_capture_value("capture_timing", "chunk_end") == "step":
            infos.update(self._build_rubrics_artifact_info(raw_obs))
        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = to_tensor(terminations)
            terminations[:] = False

        dones = terminations | truncations
        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            obs, infos = self._handle_auto_reset(dones, obs, infos)
        return (
            obs,
            to_tensor(step_reward),
            to_tensor(terminations),
            to_tensor(truncations),
            infos,
        )

    def chunk_step(self, chunk_actions):
        if getattr(self, "_privileged_reward_enabled", False):
            return self._chunk_step_privileged(chunk_actions)
        # chunk_actions: [num_envs, chunk_step, action_dim]
        chunk_size = chunk_actions.shape[1]
        obs_list = []
        infos_list = []

        chunk_rewards = []

        raw_chunk_terminations = []
        raw_chunk_truncations = []
        for i in range(chunk_size):
            actions = chunk_actions[:, i]
            extracted_obs, step_reward, terminations, truncations, infos = self.step(
                actions, auto_reset=False
            )
            obs_list.append(extracted_obs)
            infos_list.append(infos)

            chunk_rewards.append(step_reward)
            raw_chunk_terminations.append(terminations)
            raw_chunk_truncations.append(truncations)

        behavior_success_ends = []
        for infos in infos_list:
            success_at_end = None
            episode_info = infos.get("episode") if isinstance(infos, dict) else None
            if isinstance(episode_info, dict):
                success_at_end = episode_info.get("success_at_end")
            if success_at_end is None:
                behavior_success_ends.append(
                    torch.zeros_like(raw_chunk_terminations[0], dtype=torch.bool)
                )
            else:
                behavior_success_ends.append(to_tensor(success_at_end).bool())

        chunk_rewards = torch.stack(chunk_rewards, dim=1)  # [num_envs, chunk_steps]
        raw_chunk_terminations = torch.stack(
            raw_chunk_terminations, dim=1
        )  # [num_envs, chunk_steps]
        raw_chunk_truncations = torch.stack(
            raw_chunk_truncations, dim=1
        )  # [num_envs, chunk_steps]
        behavior_chunk_success_ends = torch.stack(
            behavior_success_ends, dim=1
        )  # [num_envs, chunk_steps]
        raw_chunk_dones = torch.logical_or(
            raw_chunk_terminations, raw_chunk_truncations
        )
        behavior_chunk_dones = torch.logical_or(
            raw_chunk_dones, behavior_chunk_success_ends
        )
        if (
            infos_list
            and self._get_rubrics_capture_value("capture_timing", "chunk_end")
            != "step"
        ):
            infos_list[-1].update(
                self._build_rubrics_artifact_info(self.current_raw_obs)
            )

        past_terminations = raw_chunk_terminations.any(dim=1)
        past_truncations = raw_chunk_truncations.any(dim=1)
        past_dones = torch.logical_or(past_terminations, past_truncations)
        behavior_past_dones = behavior_chunk_dones.any(dim=1)
        chunk_episode_ends = torch.zeros_like(raw_chunk_terminations)
        for env_id in range(self.num_envs):
            if self._episode_closed_mask[env_id]:
                continue
            if behavior_past_dones[env_id]:
                first_done_idx = int(behavior_chunk_dones[env_id].int().argmax())
                # Mark the primitive action that first closes the real episode.
                # Downstream reward overwrite can still use chunk-end summaries.
                chunk_episode_ends[env_id, first_done_idx] = True
                self._episode_closed_mask[env_id] = True

        # [DEBUG] Log which primitive action index triggered termination,
        # to distinguish "reset state already done" (action 0) vs "model completed" (action 4).
        if past_terminations.any():
            for _env_id in range(self.num_envs):
                if past_terminations[_env_id]:
                    _first_done = int(raw_chunk_terminations[_env_id].int().argmax())
                    logger.debug(
                        f"[chunk_step DEBUG] env_id={_env_id} "
                        f"termination first at primitive_action={_first_done}/5 "
                        f"raw={raw_chunk_terminations[_env_id].int().tolist()} "
                        f"elapsed_steps={self._elapsed_steps[_env_id]}"
                    )

        if past_truncations.any():
            for _env_id in range(self.num_envs):
                if past_truncations[_env_id]:
                    _first_trunc = int(raw_chunk_truncations[_env_id].int().argmax())
                    logger.debug(
                        f"[chunk_step DEBUG] env_id={_env_id} "
                        f"truncation first at primitive_action={_first_trunc}/5 "
                        f"raw={raw_chunk_truncations[_env_id].int().tolist()} "
                        f"elapsed_steps={self._elapsed_steps[_env_id]}"
                    )

        if past_dones.any():
            logger.debug(
                "[chunk_step DEBUG] chunk summary "
                f"past_terminations={past_terminations.int().tolist()} "
                f"past_truncations={past_truncations.int().tolist()} "
                f"episode_ends={chunk_episode_ends[:, -1].int().tolist()} "
                f"elapsed_steps={self._elapsed_steps.tolist()}"
            )

        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones.cpu().numpy(), obs_list[-1], infos_list[-1]
            )

        if self.auto_reset or self.ignore_terminations:
            chunk_terminations = torch.zeros_like(raw_chunk_terminations)
            chunk_terminations[:, -1] = past_terminations

            chunk_truncations = torch.zeros_like(raw_chunk_truncations)
            chunk_truncations[:, -1] = past_truncations
        else:
            chunk_terminations = raw_chunk_terminations.clone()
            chunk_truncations = raw_chunk_truncations.clone()
        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            chunk_episode_ends,
            infos_list,
        )

    def _handle_auto_reset(self, dones, _final_obs, infos):
        final_obs = copy.deepcopy(_final_obs)
        env_idx = np.arange(0, self.num_envs)[dones]
        final_info = copy.deepcopy(infos)
        if self.cfg.is_eval:
            self.update_reset_state_ids()
        obs, infos = self.reset(
            env_idx=env_idx,
            reset_state_ids=self.reset_state_ids[env_idx]
            if self.use_fixed_reset_state_ids
            else None,
        )
        for key in (
            "artifact_frames",
            "artifact_fps",
            "artifact_resolution",
            "artifact_native_resolution",
            "artifact_source_resolution",
            "artifact_frame_source",
        ):
            if key in final_info:
                infos[key] = copy.deepcopy(final_info[key])
        # gymnasium calls it final observation but it really is just o_{t+1} or the true next observation
        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = dones
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return obs, infos

    def _calc_step_reward(self, terminations):
        step_penalty = -1 if self.use_step_penalty else 0
        termination_bonus = self.cfg.reward_coef * terminations
        reward = step_penalty + termination_bonus

        if self.use_rel_reward:
            reward_diff = reward - self.prev_step_reward
            self.prev_step_reward = reward
            return reward_diff
        else:
            return reward
