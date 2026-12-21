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

import numbers
import os
import warnings
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Optional

import gymnasium as gym
import imageio
import numpy as np

try:
    import torch
except ImportError:
    torch = None

from rlinf.envs.utils import put_info_on_image, tile_images


logger = logging.getLogger(__name__)


class RecordVideo(gym.Wrapper):
    """
    A general video recording wrapper that owns the recording logic.

    ``RecordVideo`` centralizes frame collection and MP4 writing for both regular
    stepping and chunked stepping APIs. Frames are buffered in memory and flushed
    asynchronously to avoid blocking environment interaction.

    The wrapper supports multiple observation image layouts (single frame, batched
    frames, and temporal batches). For ``chunk_step()``, it correctly handles the
    terminal-to-reset transition by recording terminal observations (for the last
    step in the chunk) and then appending the corresponding reset observations.

    When ``video_cfg.info_on_video`` is enabled, per-frame text metadata is drawn
    through ``put_info_on_image()``. The overlay always includes reward and
    termination when available, and can include extra fields from environment
    ``info`` via ``video_cfg.extra_info_on_video``. Nested keys are supported with
    dot notation, for example
    ``["env_id", "episode.success_once", "episode.episode_len"]``.

    Args:
        env: Wrapped environment. It must expose a ``seed`` attribute and may
            optionally provide ``num_envs`` and metadata for FPS inference.
        video_cfg: Video configuration object/dict. Common fields:
            ``video_base_dir`` (output directory root),
            ``fps`` (optional FPS override),
            ``info_on_video`` (whether to render overlay text),
            ``extra_info_on_video`` (list of ``info`` keys to render).
        fps: Explicit FPS override. If ``None``, FPS is resolved from
            ``video_cfg.fps``, environment config/metadata, then fallback ``30``.
    """

    def __init__(self, env: gym.Env, video_cfg, fps: Optional[int] = None):
        """Initialize the wrapper and set FPS/config."""
        if isinstance(env, gym.Env):
            super().__init__(env)
        else:
            self.env = env

        if not hasattr(env, "seed"):
            raise AttributeError("Environment must have 'seed' attribute")

        self.video_cfg = video_cfg
        self._regular_video_enabled = bool(
            self._cfg_get(self.video_cfg, "save_video", default=True)
        )
        self.render_images: list[np.ndarray] = []
        self._num_envs = getattr(env, "num_envs", 1)
        self._per_env_episode_frames: list[list[np.ndarray]] = [
            [] for _ in range(self._num_envs)
        ]
        self._per_env_episode_meta: list[Optional[dict[str, Any]]] = [
            None for _ in range(self._num_envs)
        ]
        self._per_env_episode_closed: list[bool] = [False for _ in range(self._num_envs)]
        self._completed_episode_clips: list[dict[str, Any]] = []
        self.video_cnt = 0
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._save_futures: list[Future] = []

        if fps is not None:
            self._fps = fps
        else:
            self._fps = self._get_fps_from_env(env)
        self._rubrics_capture_cfg = self._cfg_get(
            self.video_cfg, "rubrics_capture", default={}
        ) or {}
        self._rubrics_capture_enabled = bool(
            self._cfg_get(self._rubrics_capture_cfg, "enabled", default=False)
        )
        # High-frequency clips are also part of the regular video contract;
        # Rubrics capture adds artifact-frame selection and metadata but must
        # not disable existing chunk-step clip behavior.
        self._episode_clip_capture_enabled = (
            self._regular_video_enabled or self._rubrics_capture_enabled
        )
        self._artifact_source_key = self._cfg_get(
            self._rubrics_capture_cfg, "source", default="artifact_images"
        )
        self._artifact_fps = int(
            self._cfg_get(self._rubrics_capture_cfg, "fps", default=self._fps)
            or self._fps
        )
        self._artifact_frame_stride = max(
            1,
            int(self._cfg_get(self._rubrics_capture_cfg, "frame_stride", default=1) or 1),
        )
        self._artifact_max_episode_frames = self._cfg_get(
            self._rubrics_capture_cfg, "max_episode_frames", default=None
        )
        if self._artifact_max_episode_frames is not None:
            self._artifact_max_episode_frames = max(
                1, int(self._artifact_max_episode_frames)
            )
        self._strip_artifact_from_obs = bool(
            self._cfg_get(self._rubrics_capture_cfg, "strip_from_obs", default=True)
        )

    def _cfg_get(self, cfg: Any, key: str, default=None):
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

    @property
    def is_start(self):
        return getattr(self.env, "is_start")

    @is_start.setter
    def is_start(self, value):
        setattr(self.env, "is_start", value)

    def _get_fps_from_env(self, env: gym.Env) -> int:
        """Resolve FPS from config/env metadata with fallback."""
        if hasattr(self.video_cfg, "fps") and self.video_cfg.fps is not None:
            return int(self.video_cfg.fps)
        if hasattr(env, "cfg") and hasattr(env.cfg, "init_params"):
            if hasattr(env.cfg.init_params, "sim_config"):
                if hasattr(env.cfg.init_params.sim_config, "control_freq"):
                    return int(env.cfg.init_params.sim_config.control_freq)
        metadata = getattr(env, "metadata", None)
        if isinstance(metadata, dict) and "render_fps" in metadata:
            return int(metadata["render_fps"])
        return 30

    def _to_numpy(self, value: Any) -> np.ndarray:
        """Convert tensors/arrays to numpy."""
        if torch is not None and isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return value
        return np.array(value)

    def _first_meta_scalar(self, value: Any) -> Any:
        """Return a scalar metadata value from scalar or batched metadata."""
        if value is None:
            return None
        if torch is not None and isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            if value.shape == ():
                return value.item()
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return None
            return self._first_meta_scalar(value[0])
        return value

    def _first_meta_resolution(self, value: Any) -> Optional[list[int]]:
        """Return [H, W] from scalar, per-env, or numpy/tensor metadata."""
        if value is None:
            return None
        if torch is not None and isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) >= 2 and all(np.isscalar(v) for v in value[:2]):
                return [int(value[0]), int(value[1])]
            if len(value) > 0:
                return self._first_meta_resolution(value[0])
        return None

    def _meta_scalar_for_env(self, value: Any, env_id: int) -> Any:
        """Return a scalar metadata value for one env from scalar or batched data."""
        if value is None:
            return None
        if torch is not None and isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            if value.shape == ():
                return value.item()
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return None
            if len(value) > env_id:
                return self._meta_scalar_for_env(value[env_id], 0)
            return self._meta_scalar_for_env(value[0], 0)
        return value

    def _meta_resolution_for_env(
        self, value: Any, env_id: int
    ) -> Optional[list[int]]:
        """Return [H, W] metadata for one env from scalar or batched data."""
        if value is None:
            return None
        if torch is not None and isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) >= 2 and all(np.isscalar(v) for v in value[:2]):
                return [int(value[0]), int(value[1])]
            if len(value) == 0:
                return None
            if len(value) > env_id:
                return self._meta_resolution_for_env(value[env_id], 0)
            return self._meta_resolution_for_env(value[0], 0)
        return None

    def _frame_meta_for_env(
        self, frame_meta: Optional[dict[str, Any]], env_id: int
    ) -> dict[str, Any]:
        """Select per-env artifact metadata without collapsing all envs to env0."""
        if not frame_meta:
            return {}
        meta: dict[str, Any] = {}

        frame_source = self._meta_scalar_for_env(frame_meta.get("frame_source"), env_id)
        if frame_source is not None:
            meta["frame_source"] = frame_source

        fps = self._meta_scalar_for_env(frame_meta.get("fps"), env_id)
        if fps is not None:
            meta["fps"] = int(fps)

        resolution = self._meta_resolution_for_env(frame_meta.get("resolution"), env_id)
        if resolution is not None:
            meta["resolution"] = resolution

        native_resolution = self._meta_scalar_for_env(
            frame_meta.get("artifact_native_resolution"), env_id
        )
        if native_resolution is not None:
            meta["artifact_native_resolution"] = bool(native_resolution)

        artifact_frame_source = self._meta_scalar_for_env(
            frame_meta.get("artifact_frame_source"), env_id
        )
        if artifact_frame_source is not None:
            meta["artifact_frame_source"] = artifact_frame_source

        source_resolution = self._meta_resolution_for_env(
            frame_meta.get("artifact_source_resolution"), env_id
        )
        if source_resolution is not None:
            meta["artifact_source_resolution"] = source_resolution

        return meta

    def _get_policy_image_from_dict(self, obs: dict) -> Optional[Any]:
        """Pick the policy-observation image field from an observation dict."""
        for key in ("main_images", "images", "rgb", "full_image", "main_image"):
            if key in obs and obs[key] is not None:
                return obs[key]
        return None

    def _get_artifact_image_from_dict(self, obs: dict) -> tuple[Optional[Any], dict[str, Any]]:
        """Pick the rubrics artifact image field from an observation dict."""
        preferred_keys = []
        if self._artifact_source_key:
            preferred_keys.append(str(self._artifact_source_key))
        preferred_keys.extend(["artifact_images", "rubrics_images"])
        seen = set()
        for key in preferred_keys:
            if key in seen:
                continue
            seen.add(key)
            if key in obs and obs[key] is not None:
                return obs[key], {"frame_source": key}
        return None, {}

    def _get_artifact_image_from_info(
        self,
        infos: Optional[Any],
        time_idx: Optional[int] = None,
    ) -> tuple[Optional[Any], dict[str, Any]]:
        if not self._rubrics_capture_enabled or infos is None:
            return None, {}
        info = infos
        if isinstance(infos, (list, tuple)):
            if time_idx is None or time_idx >= len(infos):
                return None, {}
            info = infos[time_idx]
        if not isinstance(info, dict):
            return None, {}

        frames = info.get("artifact_frames")
        if frames is None:
            frames = info.get("rubrics_frames")
        if frames is None:
            return None, {}
        return frames, self._artifact_meta_from_info(info)

    def _artifact_meta_from_info(self, info: dict) -> dict[str, Any]:
        meta: dict[str, Any] = {"frame_source": "info.artifact_frames"}
        if info.get("artifact_fps") is not None:
            meta["fps"] = info.get("artifact_fps")
        if info.get("artifact_resolution") is not None:
            meta["resolution"] = info.get("artifact_resolution")
        if info.get("artifact_native_resolution") is not None:
            meta["artifact_native_resolution"] = info.get(
                "artifact_native_resolution"
            )
        if info.get("artifact_frame_source") is not None:
            meta["artifact_frame_source"] = info.get("artifact_frame_source")
        if info.get("artifact_source_resolution") is not None:
            meta["artifact_source_resolution"] = info.get(
                "artifact_source_resolution"
            )
        return meta

    def _get_image_from_dict(self, obs: dict) -> Optional[Any]:
        """Backward-compatible image picker for existing callers."""
        return self._get_policy_image_from_dict(obs)

    def _extract_frame_batches(self, obs: Any) -> list[list[np.ndarray]]:
        """Extract a list of per-step image batches from obs."""
        if obs is None:
            return []

        if isinstance(obs, dict):
            image_src = self._get_policy_image_from_dict(obs)
            if image_src is None:
                return []
            return self._split_image_source(image_src)

        if isinstance(obs, (list, tuple)):
            if len(obs) == 0:
                return []
            if isinstance(obs[0], dict):
                frames = []
                for item in obs:
                    image_src = self._get_policy_image_from_dict(item)
                    if image_src is None:
                        continue
                    batches = self._split_image_source(image_src)
                    if batches:
                        frames.append(batches[0])
                return frames
            images = []
            for item in obs:
                img = self._to_numpy(item)
                if img.dtype != np.uint8:
                    img = img.astype(np.uint8)
                images.append(img)
            return [images] if images else []

        if torch is not None and isinstance(obs, torch.Tensor):
            return self._split_image_source(obs)
        if isinstance(obs, np.ndarray):
            return self._split_image_source(obs)
        return []

    def _split_image_source(self, image_src: Any) -> list[list[np.ndarray]]:
        """Normalize common image tensor layouts into frame batches."""
        img = self._to_numpy(image_src)

        if img.ndim == 3:
            if img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
                img = np.transpose(img, (1, 2, 0))
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)
            return [[img]]

        if img.ndim == 4:
            if img.shape[1] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
                img = np.transpose(img, (0, 2, 3, 1))
            images = []
            for i in range(img.shape[0]):
                single = img[i]
                if single.dtype != np.uint8:
                    single = single.astype(np.uint8)
                images.append(single)
            return [images]

        if img.ndim == 5:
            if img.shape[2] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
                img = np.transpose(img, (0, 1, 3, 4, 2))
            frames = []
            for t in range(img.shape[1]):
                images = []
                for i in range(img.shape[0]):
                    single = img[i, t]
                    if single.dtype != np.uint8:
                        single = single.astype(np.uint8)
                    images.append(single)
                frames.append(images)
            return frames

        return []

    def _split_artifact_image_source(
        self,
        image_src: Any,
        *,
        allow_time_major: bool = False,
    ) -> list[list[Optional[np.ndarray]]]:
        """Normalize artifact image layouts into per-time, per-env batches."""
        if (
            isinstance(image_src, (list, tuple))
            and self._num_envs > 1
            and len(image_src) == self._num_envs
            and any(isinstance(item, (list, tuple)) for item in image_src)
        ):
            return self._split_ragged_artifact_image_source(image_src)

        img = self._to_numpy(image_src)
        if img.ndim == 4 and self._num_envs == 1 and img.shape[0] != self._num_envs:
            if img.shape[1] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
                img = np.transpose(img, (0, 2, 3, 1))
            frames = []
            for t in range(img.shape[0]):
                single = img[t]
                if single.dtype != np.uint8:
                    single = single.astype(np.uint8)
                frames.append([single])
            return frames
        if img.ndim == 5 and allow_time_major and img.shape[0] != self._num_envs:
            if img.shape[1] == self._num_envs:
                img = np.transpose(img, (1, 0, 2, 3, 4))
        return self._split_image_source(img)

    def _split_ragged_artifact_image_source(
        self,
        image_src: list[Any] | tuple[Any, ...],
    ) -> list[list[Optional[np.ndarray]]]:
        per_env_frames: list[list[np.ndarray]] = []
        max_len = 0
        for env_frames in image_src:
            if env_frames is None:
                normalized = []
            else:
                arr = self._to_numpy(env_frames)
                if arr.ndim == 3:
                    batches = self._split_image_source(arr)
                elif arr.ndim == 4:
                    if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                        arr = np.transpose(arr, (0, 2, 3, 1))
                    batches = []
                    for time_idx in range(arr.shape[0]):
                        frame = arr[time_idx]
                        if frame.dtype != np.uint8:
                            frame = frame.astype(np.uint8)
                        batches.append([frame])
                elif arr.ndim == 5:
                    batches = self._split_artifact_image_source(
                        arr, allow_time_major=True
                    )
                else:
                    batches = []
                normalized = [
                    step_images[0] for step_images in batches if len(step_images) > 0
                ]
            per_env_frames.append(normalized)
            max_len = max(max_len, len(normalized))

        frames: list[list[Optional[np.ndarray]]] = []
        for time_idx in range(max_len):
            images: list[Optional[np.ndarray]] = []
            for env_frames in per_env_frames:
                image = env_frames[time_idx] if time_idx < len(env_frames) else None
                images.append(image)
            frames.append(images)
        return frames

    def _extract_artifact_frame_batches(
        self,
        obs: Any,
        infos: Optional[Any] = None,
        *,
        allow_policy_fallback: bool = True,
    ) -> tuple[list[list[np.ndarray]], dict[str, Any], bool]:
        """Extract rubrics artifact frames, falling back to policy frames."""
        if self._rubrics_capture_enabled:
            info_src, info_meta = self._get_artifact_image_from_info(infos)
            if info_src is not None:
                frames = self._split_artifact_image_source(
                    info_src, allow_time_major=True
                )
                if frames:
                    return frames, info_meta, True

        if isinstance(obs, dict):
            if self._rubrics_capture_enabled:
                artifact_src, meta = self._get_artifact_image_from_dict(obs)
                if artifact_src is not None:
                    frames = self._split_artifact_image_source(
                        artifact_src, allow_time_major=True
                    )
                    if frames:
                        return frames, meta, True
            if allow_policy_fallback:
                frames = self._extract_frame_batches(obs)
                return frames, {"frame_source": "policy_obs"}, False
            return [], {}, False

        if isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], dict):
            artifact_frames: list[list[np.ndarray]] = []
            policy_frames: list[list[np.ndarray]] = []
            used_artifact = False
            aggregate_meta: dict[str, Any] = {}
            for time_idx, item in enumerate(obs):
                item_frames: list[list[np.ndarray]] = []
                item_meta: dict[str, Any] = {}
                item_used_artifact = False
                if self._rubrics_capture_enabled:
                    info_src, info_meta = self._get_artifact_image_from_info(
                        infos, time_idx
                    )
                    if info_src is not None:
                        item_frames = self._split_artifact_image_source(
                            info_src, allow_time_major=True
                        )
                        item_meta = info_meta
                        item_used_artifact = bool(item_frames)
                    if not item_frames:
                        artifact_src, item_meta = self._get_artifact_image_from_dict(
                            item
                        )
                        if artifact_src is not None:
                            item_frames = self._split_artifact_image_source(
                                artifact_src, allow_time_major=True
                            )
                            item_used_artifact = bool(item_frames)
                if not item_frames and allow_policy_fallback:
                    policy_src = self._get_policy_image_from_dict(item)
                    if policy_src is not None:
                        item_frames = self._split_image_source(policy_src)
                        item_meta = {"frame_source": "policy_obs"}

                if not item_frames:
                    continue
                if item_used_artifact:
                    used_artifact = True
                if item_meta:
                    for key, value in item_meta.items():
                        if item_used_artifact and key == "frame_source":
                            aggregate_meta[key] = value
                        elif value is not None and key not in aggregate_meta:
                            aggregate_meta[key] = value
                if item_used_artifact:
                    artifact_frames.extend(item_frames)
                else:
                    policy_frames.extend(item_frames)
            frames = artifact_frames if used_artifact else policy_frames
            if not aggregate_meta and frames:
                aggregate_meta["frame_source"] = "policy_obs"
            return frames, aggregate_meta, used_artifact

        if allow_policy_fallback:
            frames = self._extract_frame_batches(obs)
            return frames, {"frame_source": "policy_obs"}, False
        return [], {}, False

    def _value_for_env(self, value: Any, env_id: int):
        """Select a scalar/value for a specific env from batched inputs."""
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.shape == ():
                return value.item()
            if value.size == 1:
                return value.reshape(-1)[0].item()
            if value.shape[0] > env_id:
                return value[env_id]
            return value.reshape(-1)[0]
        if isinstance(value, (list, tuple)):
            if len(value) > env_id:
                return value[env_id]
            if len(value) > 0:
                return value[0]
        return value

    def _get_task_description(self, obs: Any, env_id: int):
        """Get task description from obs or env attribute."""
        if isinstance(obs, dict) and "task_descriptions" in obs:
            task_desc = obs["task_descriptions"]
            if isinstance(task_desc, (list, tuple)) and len(task_desc) > env_id:
                return task_desc[env_id]
            return task_desc[0] if isinstance(task_desc, (list, tuple)) else task_desc
        if hasattr(self.env, "task_descriptions"):
            task_desc = self.env.task_descriptions
            if isinstance(task_desc, (list, tuple)) and len(task_desc) > env_id:
                return task_desc[env_id]
            return task_desc[0] if isinstance(task_desc, (list, tuple)) else task_desc
        return None

    def _get_task_key(self, obs: Any, env_id: int):
        """Get stable task key from obs or env attributes when available."""
        if isinstance(obs, dict) and "task_keys" in obs:
            task_keys = obs["task_keys"]
            if isinstance(task_keys, (list, tuple)) and len(task_keys) > env_id:
                return task_keys[env_id]
            return task_keys[0] if isinstance(task_keys, (list, tuple)) else task_keys
        if hasattr(self.env, "task_keys"):
            task_keys = self.env.task_keys
            if isinstance(task_keys, (list, tuple)) and len(task_keys) > env_id:
                return task_keys[env_id]
            return task_keys[0] if isinstance(task_keys, (list, tuple)) else task_keys
        if hasattr(self.env, "task_key"):
            return self.env.task_key
        return None

    def _get_task_id(self, env_id: int) -> Optional[int]:
        """Get task id from the wrapped env when available."""
        task_ids = getattr(self.env, "task_ids", None)
        if task_ids is None:
            return None
        try:
            return int(task_ids[env_id])
        except Exception:
            return None

    def _get_trial_id(self, env_id: int) -> Optional[int]:
        """Get the reset/trial index from the wrapped env when available."""
        trial_ids = getattr(self.env, "trial_ids", None)
        if trial_ids is None:
            return None
        try:
            return int(trial_ids[env_id])
        except Exception:
            return None

    def _clone_frame(self, frame: np.ndarray) -> np.ndarray:
        return np.array(frame, copy=True)

    def _set_episode_start(
        self,
        env_id: int,
        frame: np.ndarray,
        obs: Any,
        frame_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        frame_meta = self._frame_meta_for_env(frame_meta, env_id)
        self._per_env_episode_frames[env_id] = [self._clone_frame(frame)]
        self._per_env_episode_meta[env_id] = {
            "task_key": self._get_task_key(obs, env_id),
            "task_description": self._get_task_description(obs, env_id),
            "task_id": self._get_task_id(env_id),
            "trial_id": self._get_trial_id(env_id),
            "success_once": False,
            "success_at_end": False,
            "collision": False,
            "collision_count": 0,
            "collision_events": [],
            "frame_source": frame_meta.get("frame_source", "policy_obs"),
            "fps": int(frame_meta.get("fps", self._artifact_fps if self._rubrics_capture_enabled else self._fps)),
            "frame_stride": self._artifact_frame_stride,
            "artifact_native_resolution": bool(
                frame_meta.get("artifact_native_resolution", False)
            ),
            "artifact_frame_source": frame_meta.get(
                "artifact_frame_source", frame_meta.get("frame_source", "policy_obs")
            ),
        }
        if frame_meta.get("artifact_source_resolution") is not None:
            self._per_env_episode_meta[env_id]["artifact_source_resolution"] = list(
                frame_meta["artifact_source_resolution"]
            )
        resolution = frame_meta.get("resolution")
        if resolution is None:
            resolution = [int(frame.shape[0]), int(frame.shape[1])]
        self._per_env_episode_meta[env_id]["resolution"] = list(resolution)
        self._per_env_episode_closed[env_id] = False

    def _append_episode_frame(
        self,
        env_id: int,
        frame: np.ndarray,
        obs: Any,
        frame_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        frame_meta = self._frame_meta_for_env(frame_meta, env_id)
        if not self._per_env_episode_frames[env_id]:
            self._set_episode_start(env_id, frame, obs, frame_meta)
            return
        current_meta = self._per_env_episode_meta[env_id] or {}
        new_frame_source = frame_meta.get("frame_source")
        if (
            current_meta.get("frame_source") == "policy_obs"
            and new_frame_source not in (None, "", "policy_obs")
        ):
            self._set_episode_start(env_id, frame, obs, frame_meta)
            return
        first_frame = self._per_env_episode_frames[env_id][0]
        if first_frame.shape != frame.shape:
            logger.warning(
                "[RecordVideo] skip episode frame with mismatched shape "
                f"env_id={env_id} expected={first_frame.shape} got={frame.shape}"
            )
            return
        self._per_env_episode_frames[env_id].append(self._clone_frame(frame))

    def _downsample_episode_frames(
        self, frames: list[np.ndarray]
    ) -> tuple[list[np.ndarray], int]:
        source_len = len(frames)
        if (
            self._artifact_max_episode_frames is None
            or source_len <= self._artifact_max_episode_frames
        ):
            return frames, source_len
        indices = np.linspace(
            0,
            source_len - 1,
            self._artifact_max_episode_frames,
        ).astype(int)
        indices = np.unique(indices)
        return [frames[int(idx)] for idx in indices], source_len

    def _finalize_episode_clip(
        self,
        env_id: int,
        *,
        success: bool,
        success_once: Optional[bool] = None,
        success_at_end: Optional[bool] = None,
        truncated: bool,
    ) -> None:
        frames = self._per_env_episode_frames[env_id]
        if not frames:
            return
        meta = self._per_env_episode_meta[env_id] or {}
        if success_once is None:
            success_once = bool(meta.get("success_once", False))
        if success_at_end is None:
            success_at_end = bool(meta.get("success_at_end", success))
        frames, source_num_frames = self._downsample_episode_frames(frames)
        frames_np = np.stack(frames, axis=0)
        clip = {
            "env_id": env_id,
            "frames": torch.from_numpy(frames_np.copy()).to(torch.uint8)
            if torch is not None
            else frames_np.copy(),
            "fps": int(meta.get("fps", self._fps)),
            "success": float(success),
            "success_once": bool(success_once),
            "success_at_end": bool(success_at_end),
            "truncated": bool(truncated),
            "task_key": meta.get("task_key"),
            "task_description": meta.get("task_description"),
            "task_id": meta.get("task_id"),
            "trial_id": meta.get("trial_id"),
            "collision": bool(meta.get("collision", False)),
            "collision_count": int(meta.get("collision_count", 0)),
            "collision_events": list(meta.get("collision_events", [])),
            "frame_source": meta.get("frame_source", "policy_obs"),
            "resolution": list(
                meta.get("resolution", [int(frames_np.shape[1]), int(frames_np.shape[2])])
            ),
            "frame_stride": int(meta.get("frame_stride", 1)),
            "num_artifact_frames": int(frames_np.shape[0]),
            "num_source_artifact_frames": int(source_num_frames),
            "artifact_native_resolution": bool(
                meta.get("artifact_native_resolution", False)
            ),
            "artifact_frame_source": meta.get(
                "artifact_frame_source", meta.get("frame_source", "policy_obs")
            ),
            "artifact_source_resolution": meta.get("artifact_source_resolution"),
        }
        self._completed_episode_clips.append(clip)
        logger.debug(
            "[RecordVideo] finalized rubrics clip "
            f"env_id={env_id} "
            f"num_frames={frames_np.shape[0]} "
            f"success={float(success):.1f} "
            f"success_once={bool(success_once)} "
            f"success_at_end={bool(success_at_end)} "
            f"truncated={bool(truncated)} "
            f"task_key={meta.get('task_key')} "
            f"task_id={meta.get('task_id')} "
            f"trial_id={meta.get('trial_id')}"
        )
        self._per_env_episode_frames[env_id] = []
        self._per_env_episode_meta[env_id] = None
        self._per_env_episode_closed[env_id] = True

    def _coerce_optional_bool(self, value: Any) -> Optional[bool]:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            if value.shape == ():
                return bool(value.item())
            if value.size == 1:
                return bool(value.reshape(-1)[0].item())
            return bool(value.reshape(-1)[0])
        if torch is not None and isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            return bool(value.reshape(-1)[0].item())
        return bool(value)

    def _extract_step_success_status(
        self,
        infos: Optional[Any],
        env_id: int,
        time_idx: Optional[int] = None,
    ) -> dict[str, Optional[bool]]:
        status = {
            "success_once": None,
            "success_at_end": None,
            "success_boundary_hit": None,
        }
        if infos is None:
            return status

        step_info = infos
        if isinstance(infos, (list, tuple)):
            if time_idx is None or time_idx >= len(infos):
                return status
            step_info = infos[time_idx]
        if not isinstance(step_info, dict):
            return status

        final_info_mask = step_info.get("_final_info")
        final_info_valid = True
        if final_info_mask is not None:
            final_info_valid = bool(self._coerce_optional_bool(self._value_for_env(final_info_mask, env_id)))

        candidate_sources = []
        if final_info_valid and isinstance(step_info.get("final_info"), dict):
            candidate_sources.append(step_info["final_info"])
        candidate_sources.append(step_info)

        for source in candidate_sources:
            episode_info = source.get("episode") if isinstance(source, dict) else None
            if isinstance(episode_info, dict):
                if status["success_once"] is None:
                    status["success_once"] = self._coerce_optional_bool(
                        self._value_for_env(episode_info.get("success_once"), env_id)
                    )
                if status["success_at_end"] is None:
                    success_at_end = self._coerce_optional_bool(
                        self._value_for_env(episode_info.get("success_at_end"), env_id)
                    )
                    if success_at_end is None:
                        success_at_end = self._coerce_optional_bool(
                            self._value_for_env(episode_info.get("success"), env_id)
                        )
                    status["success_at_end"] = success_at_end
                if status["success_boundary_hit"] is None:
                    boundary = self._coerce_optional_bool(
                        self._value_for_env(episode_info.get("success_at_end"), env_id)
                    )
                    if boundary is None:
                        boundary = self._coerce_optional_bool(
                            self._value_for_env(episode_info.get("success"), env_id)
                        )
                    if boundary is not None:
                        status["success_boundary_hit"] = boundary

            if status["success_boundary_hit"] is None:
                boundary = self._coerce_optional_bool(
                    self._value_for_env(source.get("success"), env_id)
                )
                if boundary is not None:
                    status["success_boundary_hit"] = boundary

        return status

    def _update_episode_success_meta(
        self,
        env_id: int,
        status: dict[str, Optional[bool]],
    ) -> None:
        meta = self._per_env_episode_meta[env_id]
        if meta is None:
            return
        if status.get("success_once"):
            meta["success_once"] = True
        if status.get("success_at_end") is not None:
            meta["success_at_end"] = bool(status["success_at_end"])

    def _env_time_bool(
        self,
        arr: Optional[np.ndarray],
        env_id: int,
        time_idx: Optional[int],
    ) -> bool:
        if arr is None or time_idx is None:
            return False
        if arr.ndim == 0:
            return bool(arr.item())
        if arr.ndim == 1:
            return bool(arr[env_id])
        return bool(arr[env_id, time_idx])

    def _env_any_bool(self, arr: Optional[np.ndarray], env_id: int) -> bool:
        if arr is None:
            return False
        if arr.ndim == 0:
            return bool(arr.item())
        if arr.ndim == 1:
            return bool(arr[env_id])
        return bool(np.any(arr[env_id]))

    def _resolve_source_time_idx(
        self,
        source: Any,
        obs_time_idx: int,
        num_obs_steps: int,
    ) -> Optional[int]:
        """Map an observed frame index onto a source sequence time index."""
        if source is None:
            return None
        if isinstance(source, dict):
            return obs_time_idx
        if isinstance(source, (list, tuple)):
            source_len = len(source)
        else:
            arr = self._to_numpy(source)
            if arr.size == 0:
                return None
            if arr.ndim <= 1:
                source_len = 1
            else:
                source_len = int(arr.shape[1])

        if source_len <= 0:
            return None
        if source_len == num_obs_steps:
            return obs_time_idx
        if num_obs_steps == 1:
            return source_len - 1
        return min(obs_time_idx, source_len - 1)

    def _last_source_time_idx(self, source: Any) -> Optional[int]:
        """Return the last time index for array/list style per-chunk sources."""
        if source is None:
            return None
        if isinstance(source, dict):
            return None
        if isinstance(source, (list, tuple)):
            source_len = len(source)
        else:
            arr = self._to_numpy(source)
            if arr.size == 0:
                return None
            if arr.ndim <= 1:
                source_len = 1
            else:
                source_len = int(arr.shape[1])
        if source_len <= 0:
            return None
        return source_len - 1

    def _capture_high_freq_chunk_frames(
        self,
        obs_seq: Any,
        terminations: Optional[Any],
        truncations: Optional[Any],
        infos: Optional[Any] = None,
        episode_ends: Optional[Any] = None,
    ) -> list[bool]:
        """Capture per-env raw frames for the current chunk until first done."""
        frames_by_step, artifact_meta, used_artifact = self._extract_artifact_frame_batches(
            obs_seq, infos
        )
        if self._artifact_frame_stride > 1 and frames_by_step:
            frames_by_step = frames_by_step[:: self._artifact_frame_stride]
        num_steps = len(frames_by_step)
        done_mask = [False] * self._num_envs
        if num_steps == 0:
            return done_mask

        term_np = self._to_numpy(terminations) if terminations is not None else None
        trunc_np = self._to_numpy(truncations) if truncations is not None else None
        episode_end_np = self._to_numpy(episode_ends) if episode_ends is not None else None
        obs_list = list(obs_seq) if isinstance(obs_seq, (list, tuple)) else [obs_seq]
        coarse_finalize = used_artifact and num_steps > 1

        for time_idx, images in enumerate(frames_by_step):
            obs_item = obs_list[time_idx] if time_idx < len(obs_list) else None
            info_time_idx = self._resolve_source_time_idx(infos, time_idx, num_steps)
            term_time_idx = self._resolve_source_time_idx(term_np, time_idx, num_steps)
            trunc_time_idx = self._resolve_source_time_idx(trunc_np, time_idx, num_steps)
            episode_end_time_idx = self._resolve_source_time_idx(
                episode_end_np, time_idx, num_steps
            )
            if coarse_finalize and time_idx == num_steps - 1:
                term_time_idx = self._last_source_time_idx(term_np)
                trunc_time_idx = self._last_source_time_idx(trunc_np)
                episode_end_time_idx = self._last_source_time_idx(episode_end_np)
            for env_id in range(self._num_envs):
                image = images[env_id] if env_id < len(images) else None
                if self._per_env_episode_closed[env_id]:
                    continue
                if done_mask[env_id]:
                    continue
                if image is None:
                    if (
                        not coarse_finalize
                        or time_idx < num_steps - 1
                        or not self._per_env_episode_frames[env_id]
                    ):
                        continue
                else:
                    self._append_episode_frame(env_id, image, obs_item, artifact_meta)
                status = self._extract_step_success_status(
                    infos, env_id, info_time_idx
                )
                self._update_episode_success_meta(env_id, status)

                if coarse_finalize and time_idx < num_steps - 1:
                    continue

                term_hit = False
                trunc_hit = False
                coarse_episode_end_hit = False
                term_hit = self._env_time_bool(term_np, env_id, term_time_idx)
                term_any_hit = self._env_any_bool(term_np, env_id)
                trunc_hit = self._env_time_bool(trunc_np, env_id, trunc_time_idx)
                coarse_episode_end_hit = self._env_time_bool(
                    episode_end_np,
                    env_id,
                    episode_end_time_idx,
                )

                success_boundary_hit = bool(status.get("success_boundary_hit"))
                if success_boundary_hit or term_hit or trunc_hit or coarse_episode_end_hit:
                    endpoint_success = success_boundary_hit or term_hit
                    status_success_once = status.get("success_once")
                    if status_success_once is None:
                        success_once = endpoint_success or term_any_hit
                    else:
                        success_once = (
                            bool(status_success_once) or endpoint_success or term_any_hit
                        )
                    success_flag = bool(success_once)
                    success_at_end = status.get("success_at_end")
                    if success_at_end is None:
                        success_at_end = endpoint_success
                    self._finalize_episode_clip(
                        env_id,
                        success=success_flag,
                        success_once=success_once,
                        success_at_end=success_at_end,
                        truncated=trunc_hit and not term_hit,
                    )
                    done_mask[env_id] = True

        return done_mask

    def _update_episode_collision_meta(
        self,
        infos: Optional[Any],
        env_id: int,
        time_idx: Optional[int] = None,
    ) -> None:
        if infos is None:
            return
        meta = self._per_env_episode_meta[env_id]
        if meta is None:
            return

        collision_events = None
        if isinstance(infos, dict):
            collision_events = infos.get("collision_events")
        elif isinstance(infos, (list, tuple)) and time_idx is not None and len(infos) > time_idx:
            step_info = infos[time_idx]
            if isinstance(step_info, dict):
                collision_events = step_info.get("collision_events")

        if collision_events is None:
            return

        collision_events = self._value_for_env(collision_events, env_id)
        if not collision_events:
            return

        if isinstance(collision_events, tuple):
            collision_events = list(collision_events)
        if not isinstance(collision_events, list):
            return

        meta["collision"] = True
        meta["collision_count"] += len(collision_events)
        meta["collision_events"].extend(collision_events)

    def _seed_reset_observations(self, obs: Any, done_mask: list[bool]) -> None:
        """Start a new episode buffer from reset observations for done envs."""
        frame_batches, frame_meta, _ = self._extract_artifact_frame_batches(
            obs,
            allow_policy_fallback=True,
        )
        if not frame_batches:
            return
        images = frame_batches[0]
        for env_id, image in enumerate(images):
            if env_id >= len(done_mask) or not done_mask[env_id]:
                continue
            self._set_episode_start(env_id, image, obs, frame_meta)

    def _get_actual_done_mask(
        self,
        terminations: Optional[Any] = None,
        truncations: Optional[Any] = None,
        episode_ends: Optional[Any] = None,
    ) -> list[bool]:
        """Detect real env reset boundaries from done/truncation markers."""
        done_mask = [False] * self._num_envs
        for value in (terminations, truncations, episode_ends):
            if value is None:
                continue
            arr = self._to_numpy(value)
            if arr.size == 0:
                continue
            if arr.ndim == 1:
                arr = arr[:, None]
            env_done = np.any(arr.astype(bool), axis=1)
            for env_id in range(min(self._num_envs, env_done.shape[0])):
                done_mask[env_id] = done_mask[env_id] or bool(env_done[env_id])
        return done_mask

    def _strip_artifact_fields(self, obs: Any) -> Any:
        """Remove wrapper-only artifact fields before observations leave the wrapper."""
        if not self._strip_artifact_from_obs:
            return obs
        if isinstance(obs, dict):
            for key in (
                "artifact_images",
                "rubrics_images",
                "task_keys",
                "task_ids",
                "trial_ids",
            ):
                obs.pop(key, None)
            return obs
        if isinstance(obs, list):
            for item in obs:
                self._strip_artifact_fields(item)
            return obs
        if isinstance(obs, tuple):
            for item in obs:
                self._strip_artifact_fields(item)
            return obs
        return obs

    def _strip_artifact_fields_from_info(self, info: Any) -> Any:
        if not self._strip_artifact_from_obs:
            return info
        if isinstance(info, dict):
            for key in (
                "artifact_frames",
                "rubrics_frames",
                "artifact_fps",
                "artifact_resolution",
                "artifact_native_resolution",
                "artifact_frame_source",
                "artifact_source_resolution",
            ):
                info.pop(key, None)
            for key in ("final_observation", "final_obs"):
                if key in info:
                    self._strip_artifact_fields(info[key])
            if isinstance(info.get("final_info"), dict):
                self._strip_artifact_fields_from_info(info["final_info"])
        elif isinstance(info, list):
            for item in info:
                self._strip_artifact_fields_from_info(item)
        elif isinstance(info, tuple):
            for item in info:
                self._strip_artifact_fields_from_info(item)
        return info

    def pop_completed_episode_clips(self) -> list[dict[str, Any]]:
        clips = self._completed_episode_clips
        self._completed_episode_clips = []
        if clips:
            logger.debug(
                "[RecordVideo] pop_completed_episode_clips "
                f"count={len(clips)} "
                f"env_ids={[int(clip.get('env_id', -1)) for clip in clips]}"
            )
        return clips

    def _get_video_info_keys(self) -> list[str]:
        """Get configured info keys to overlay on video frames."""
        if hasattr(self.video_cfg, "extra_info_on_video"):
            keys = getattr(self.video_cfg, "extra_info_on_video")
        else:
            keys = None

        if keys:
            if isinstance(keys, str):
                return [keys]
            return list(keys)
        return []

    def _lookup_info_value(self, info: Any, key: str) -> Any:
        """Read a key from info, supporting dotted access for nested dicts."""
        if not isinstance(info, dict):
            return None
        if key in info:
            return info[key]

        value = info
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return None
            value = value[part]
        return value

    def _build_info_item(
        self,
        infos: Optional[Any],
        rewards: Optional[Any],
        terminations: Optional[Any],
        env_id: int,
        time_idx: Optional[int] = None,
    ) -> dict:
        """Build a per-env info dict for overlay."""
        info_item: dict[str, Any] = {}

        if rewards is not None:
            value = self._value_for_env(rewards, env_id)
            if time_idx is not None and isinstance(value, (np.ndarray, list, tuple)):
                if len(value) > time_idx:
                    value = value[time_idx]
            info_item["reward"] = float(value) if value is not None else value

        if terminations is not None:
            value = self._value_for_env(terminations, env_id)
            if time_idx is not None and isinstance(value, (np.ndarray, list, tuple)):
                if len(value) > time_idx:
                    value = value[time_idx]
            info_item["termination"] = bool(value) if value is not None else value

        if infos is not None:
            for key in self._get_video_info_keys():
                value = self._lookup_info_value(infos, key)
                if value is None:
                    continue
                value = self._value_for_env(value, env_id)
                if isinstance(value, np.ndarray):
                    if value.shape == ():
                        value = value.item()
                    elif value.size == 1:
                        value = value.reshape(-1)[0].item()
                elif isinstance(value, numbers.Number):
                    pass
                else:
                    warnings.warn(f"Unsupported value type {type(value)} for key {key}")
                    continue
                info_item[key] = value

        return info_item

    def _append_frame(
        self,
        images: list[np.ndarray],
        infos: Optional[Any],
        rewards: Optional[Any],
        terminations: Optional[Any],
        time_idx: Optional[int] = None,
    ) -> None:
        """Overlay info (optional) and append a tiled frame."""
        if not images:
            return
        if self.video_cfg.get("info_on_video", True):
            images = [
                put_info_on_image(
                    img,
                    self._build_info_item(
                        infos, rewards, terminations, env_id, time_idx
                    ),
                )
                for env_id, img in enumerate(images)
            ]
        if len(images) > 1:
            nrows = int(np.sqrt(len(images)))
            full_image = tile_images(images, nrows=nrows)
            self.render_images.append(full_image)
        else:
            self.render_images.append(images[0])

    def add_new_frames(
        self,
        obs: Any,
        infos: Optional[Any] = None,
        rewards: Optional[Any] = None,
        terminations: Optional[Any] = None,
    ):
        """Extract frames from obs and append to the buffer."""
        if not self._regular_video_enabled:
            return
        frames = self._extract_frame_batches(obs)
        if not frames:
            warnings.warn(
                f"Failed to extract images from obs, obs type: {type(obs)}, obs keys: "
                f"{list(obs.keys()) if isinstance(obs, dict) else 'N/A'}"
            )
            return

        if isinstance(infos, (list, tuple)):
            for time_idx, images in enumerate(frames):
                step_info = infos[time_idx] if len(infos) > time_idx else None
                self._append_frame(images, step_info, rewards, terminations, time_idx)
            return

        for time_idx, images in enumerate(frames):
            self._append_frame(images, infos, rewards, terminations, time_idx)

    def reset(self, *args, **kwargs):
        """Reset env and record the initial frame."""
        obs, info = self.env.reset(*args, **kwargs)
        self.add_new_frames(obs, info)
        if self._episode_clip_capture_enabled:
            frames, frame_meta, _ = self._extract_artifact_frame_batches(
                obs,
                info,
                allow_policy_fallback=True,
            )
            if frames:
                for env_id, image in enumerate(frames[0]):
                    self._set_episode_start(env_id, image, obs, frame_meta)
        self._strip_artifact_fields(obs)
        self._strip_artifact_fields_from_info(info)
        return obs, info

    def step(self, action):
        """Step env and record the resulting frame."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        terminations = (
            info.get("terminations", terminated)
            if isinstance(info, dict)
            else terminated
        )
        clip_obs = obs
        if isinstance(info, dict):
            final_obs = info.get("final_observation") or info.get("final_obs")
            if final_obs is not None:
                clip_obs = final_obs
        self.add_new_frames(obs, info, reward, terminations)
        if self._episode_clip_capture_enabled:
            for env_id in range(self._num_envs):
                self._update_episode_collision_meta(info, env_id)
            self._capture_high_freq_chunk_frames(
                clip_obs,
                terminations[:, None] if torch is not None and isinstance(terminations, torch.Tensor) and terminations.dim() == 1 else terminations,
                truncated[:, None] if torch is not None and isinstance(truncated, torch.Tensor) and truncated.dim() == 1 else truncated,
                infos=info,
            )
            reset_mask = self._get_actual_done_mask(terminations, truncated)
            if (
                any(reset_mask)
                and getattr(self.env, "auto_reset", False)
                and isinstance(info, dict)
            ):
                final_obs = info.get("final_observation") or info.get("final_obs")
                if final_obs is not None:
                    self._seed_reset_observations(obs, reset_mask)
        self._strip_artifact_fields(obs)
        self._strip_artifact_fields_from_info(info)
        return obs, reward, terminated, truncated, info

    def chunk_step(self, *args, **kwargs):
        """Step a chunk and record all frames from the chunk."""
        result = self.env.chunk_step(*args, **kwargs)
        if isinstance(result, tuple) and len(result) >= 5:
            obs_list, rewards, terminations, truncations = result[:4]
            if len(result) >= 6:
                episode_ends, infos_list = result[4:6]
            else:
                episode_ends = None
                infos_list = result[4]
            final_obs = None
            reset_obs = None
            last_info = None
            if isinstance(infos_list, (list, tuple)) and len(infos_list) > 0:
                last_info = infos_list[-1]
                if isinstance(last_info, dict):
                    if last_info.get("final_obs") is not None:
                        final_obs = last_info["final_obs"]
                    elif last_info.get("final_observation") is not None:
                        final_obs = last_info["final_observation"]

            if (
                final_obs is not None
                and isinstance(obs_list, (list, tuple))
                and len(obs_list) > 0
            ):
                reset_obs = obs_list[-1]
                obs_main = list(obs_list)
                obs_main[-1] = final_obs
                infos_main = (
                    list(infos_list)
                    if isinstance(infos_list, (list, tuple))
                    else infos_list
                )
                self.add_new_frames(obs_main, infos_main, rewards, terminations)
                self.add_new_frames(reset_obs, None)
                if self._episode_clip_capture_enabled:
                    for time_idx, step_info in enumerate(infos_main):
                        for env_id in range(self._num_envs):
                            self._update_episode_collision_meta(
                                [step_info], env_id, time_idx=0
                            )
                    self._capture_high_freq_chunk_frames(
                        obs_main,
                        terminations,
                        truncations,
                        infos=infos_main,
                        episode_ends=episode_ends,
                    )
                    reset_mask = self._get_actual_done_mask(
                        terminations, truncations, episode_ends
                    )
                    if getattr(self.env, "auto_reset", False):
                        self._seed_reset_observations(reset_obs, reset_mask)
            else:
                self.add_new_frames(obs_list, infos_list, rewards, terminations)
                if self._episode_clip_capture_enabled and isinstance(
                    infos_list, (list, tuple)
                ):
                    for step_info in infos_list:
                        for env_id in range(self._num_envs):
                            self._update_episode_collision_meta(
                                [step_info], env_id, time_idx=0
                            )
                    self._capture_high_freq_chunk_frames(
                        obs_list,
                        terminations,
                        truncations,
                        infos=infos_list,
                        episode_ends=episode_ends,
                    )
            self._strip_artifact_fields(obs_list)
            self._strip_artifact_fields_from_info(infos_list)
        return result

    def flush_video(self, video_sub_dir: Optional[str] = None):
        """Write buffered frames to an MP4 file (async)."""
        if not self.render_images:
            return

        output_dir = os.path.join(
            self.video_cfg.video_base_dir, f"seed_{self.env.seed}"
        )
        if video_sub_dir is not None:
            output_dir = os.path.join(output_dir, f"{video_sub_dir}")

        os.makedirs(output_dir, exist_ok=True)
        mp4_path = os.path.join(output_dir, f"{self.video_cnt}.mp4")
        frames = list(self.render_images)
        self.render_images = []
        self.video_cnt += 1
        self._submit_save(frames, mp4_path)

    def _submit_save(self, frames: list[np.ndarray], mp4_path: str) -> None:
        """Submit a background job to save the video."""
        self._prune_futures()
        future = self._executor.submit(self._save_video, frames, mp4_path)
        self._save_futures.append(future)

    def _save_video(self, frames: list[np.ndarray], mp4_path: str) -> None:
        """Save frames to disk (runs in background)."""
        video_writer = None
        try:
            video_writer = imageio.get_writer(mp4_path, fps=self._fps)
            for img in frames:
                video_writer.append_data(img)
        except Exception as exc:
            warnings.warn(f"Failed to save video {mp4_path}: {exc}")
        finally:
            if video_writer is not None:
                video_writer.close()

    def _prune_futures(self) -> None:
        """Remove finished futures to avoid unbounded growth."""
        self._save_futures = [f for f in self._save_futures if not f.done()]

    def close(self):
        """Wait for pending video writes before closing."""
        self._executor.shutdown(wait=True)
        self._save_futures = []
        return super().close()

    def update_reset_state_ids(self):
        if hasattr(self.env, "update_reset_state_ids"):
            self.env.update_reset_state_ids()
