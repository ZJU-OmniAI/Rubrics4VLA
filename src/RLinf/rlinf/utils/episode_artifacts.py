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
import logging
import os
from typing import Callable, Optional

import imageio
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class EpisodeArtifactBuilder:
    """Convert env-side completed clips into standardized episode artifacts."""

    def __init__(
        self,
        *,
        frame_interval: int = 10,
        max_frames: int = 16,
        task_description_resolver: Optional[Callable[[Optional[int]], Optional[str]]] = None,
        retain_all_frames: bool = True,
    ):
        self.frame_interval = frame_interval
        self.max_frames = max_frames
        self._task_description_resolver = task_description_resolver
        self.retain_all_frames = retain_all_frames

    def _tensor_to_pil_list(self, tensor: torch.Tensor) -> list[Image.Image]:
        arr = tensor.cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    def _extract_all_frames_from_clip(self, frames) -> list[Image.Image]:
        if frames is None:
            return []
        if torch.is_tensor(frames):
            return self._tensor_to_pil_list(frames)
        arr = np.asarray(frames)
        if arr.size == 0:
            return []
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    def _num_frames_in_clip(self, frames) -> int:
        if frames is None:
            return 0
        if torch.is_tensor(frames):
            return int(frames.shape[0]) if frames.dim() > 0 else 0
        arr = np.asarray(frames)
        return int(arr.shape[0]) if arr.ndim > 0 else 0

    def _key_frame_indices(self, n: int) -> list[int]:
        if n <= 0:
            return []
        if n <= 2:
            return list(range(n))

        indices = list(range(0, n - 1, self.frame_interval))
        if (n - 1) not in indices:
            indices.append(n - 1)

        if len(indices) > self.max_frames:
            step = (len(indices) - 1) / (self.max_frames - 1)
            indices = [indices[round(i * step)] for i in range(self.max_frames)]

        return indices

    def _pil_from_clip_frame(self, frames, index: int) -> Image.Image:
        if torch.is_tensor(frames):
            frame = frames[index].cpu().numpy()
        else:
            frame = np.asarray(frames)[index]
        if frame.dtype != np.uint8:
            frame = (frame * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(frame)

    def _extract_key_frames_from_clip(
        self,
        frames,
        *,
        all_frames: Optional[list[Image.Image]] = None,
    ) -> list[Image.Image]:
        if all_frames is not None:
            return self._extract_key_frames(all_frames)
        n = self._num_frames_in_clip(frames)
        return [self._pil_from_clip_frame(frames, idx) for idx in self._key_frame_indices(n)]

    def _extract_key_frames(self, all_frames: list[Image.Image]) -> list[Image.Image]:
        if not all_frames:
            return []
        indices = self._key_frame_indices(len(all_frames))
        return [all_frames[i] for i in indices]

    def _resolve_task_description(
        self, task_description: Optional[str], task_id: Optional[int]
    ) -> Optional[str]:
        if task_description:
            return task_description
        if self._task_description_resolver is None:
            return None
        return self._task_description_resolver(task_id)

    def build_from_clips(
        self,
        high_freq_episode_clips: list[dict],
        task_ids=None,
    ) -> list[dict]:
        episodes = []
        for clip in high_freq_episode_clips:
            env_id = int(clip["env_id"])
            task_id = clip.get("task_id")
            if task_id is None and task_ids is not None and env_id < len(task_ids):
                task_id = int(task_ids[env_id])

            frames = clip.get("frames")
            episode_length = self._num_frames_in_clip(frames)
            if self.retain_all_frames:
                all_frames = self._extract_all_frames_from_clip(frames)
                key_frames = self._extract_key_frames_from_clip(
                    frames,
                    all_frames=all_frames,
                )
            else:
                all_frames = []
                key_frames = self._extract_key_frames_from_clip(frames)
            end_t = clip.get("end_t")
            if end_t is not None:
                end_t = int(end_t)
            else:
                end_t = None
            start_t = clip.get("start_t")
            if start_t is not None:
                start_t = int(start_t)

            success = float(clip.get("success", 0.0))
            success_once = clip.get("success_once")
            success_at_end = clip.get("success_at_end")
            if success_once is None:
                success_once = bool(success)
            else:
                success_once = bool(success_once)
            if success_at_end is None:
                success_at_end = bool(success)
            else:
                success_at_end = bool(success_at_end)

            episodes.append(
                {
                    "env_id": env_id,
                    "start_t": start_t,
                    "end_t": end_t,
                    "fps": int(clip.get("fps", 1)),
                    "success": success,
                    "success_once": success_once,
                    "success_at_end": success_at_end,
                    "truncated": bool(clip.get("truncated", False)),
                    "task_key": clip.get("task_key"),
                    "task_id": task_id,
                    "task_description": self._resolve_task_description(
                        clip.get("task_description"), task_id
                    ),
                    "all_frames": all_frames,
                    "key_frames": key_frames,
                    "episode_length": episode_length,
                    "frame_source": clip.get("frame_source"),
                    "resolution": clip.get("resolution"),
                    "frame_stride": clip.get("frame_stride"),
                    "num_artifact_frames": int(
                        clip.get("num_artifact_frames", episode_length)
                    ),
                    "artifact_native_resolution": bool(
                        clip.get("artifact_native_resolution", False)
                    ),
                    "artifact_frame_source": clip.get("artifact_frame_source"),
                    "artifact_source_resolution": clip.get(
                        "artifact_source_resolution"
                    ),
                    "behavior_metrics": clip.get("behavior_metrics"),
                    "behavior_trace_path": clip.get("behavior_trace_path"),
                    "object_metrics_available": clip.get(
                        "object_metrics_available"
                    ),
                }
            )
        return episodes


class EpisodeArtifactWriter:
    """Write standardized episode artifacts to mp4/json/jsonl outputs."""

    def __init__(
        self,
        *,
        log_root: str,
        video_fps: int = 4,
        send_as_video: bool = True,
        save_full_trajectory: bool = True,
        save_key_frames: bool = True,
    ):
        self.log_root = log_root
        self.video_fps = video_fps
        self.send_as_video = send_as_video
        self.save_full_trajectory = save_full_trajectory
        self.save_key_frames = save_key_frames

    def _write_episode_files(
        self,
        ep: dict,
        ep_dir: str,
    ) -> None:
        all_frames = ep.get("all_frames", [])
        key_frames = ep.get("key_frames", [])
        full_video_fps = max(1, int(ep.get("fps", self.video_fps)))

        if self.save_full_trajectory and all_frames:
            full_video_path = os.path.join(ep_dir, "full_trajectory.mp4")
            try:
                with imageio.get_writer(full_video_path, fps=full_video_fps) as writer:
                    for img in all_frames:
                        writer.append_data(np.array(img))
            except Exception as e:
                logger.warning(f"Failed to save full_trajectory.mp4: {e}")

        if self.save_key_frames and key_frames:
            if self.send_as_video:
                kf_video_path = os.path.join(ep_dir, "key_frames.mp4")
                try:
                    with imageio.get_writer(kf_video_path, fps=self.video_fps) as writer:
                        for img in key_frames:
                            writer.append_data(np.array(img))
                except Exception as e:
                    logger.warning(f"Failed to save key_frames.mp4: {e}")
            else:
                kf_dir = os.path.join(ep_dir, "key_frames")
                try:
                    os.makedirs(kf_dir, exist_ok=True)
                    for i, img in enumerate(key_frames):
                        img.save(os.path.join(kf_dir, f"frame_{i:03d}.jpg"), quality=90)
                except Exception as e:
                    logger.warning(f"Failed to save key frame JPEGs: {e}")

    def _make_record(
        self,
        ep: dict,
        *,
        artifact_group: str,
        global_step: Optional[int],
        eval_seed: Optional[int],
        actor_rank: Optional[int],
        actor_world_size: Optional[int],
    ) -> dict:
        record = {
            "artifact_group": artifact_group,
            "global_step": global_step,
            "eval_seed": eval_seed,
            "env_id": ep["env_id"],
            "task_key": ep.get("task_key"),
            "task_id": ep.get("task_id"),
            "task_description": ep.get("task_description"),
            "success": ep["success"],
            "success_once": bool(ep.get("success_once", False)),
            "success_at_end": bool(ep.get("success_at_end", False)),
            "truncated": bool(ep.get("truncated", False)),
            "episode_length": int(ep.get("episode_length", len(ep.get("all_frames", [])))),
            "num_key_frames": len(ep.get("key_frames", [])),
            "frame_source": ep.get("frame_source"),
            "resolution": ep.get("resolution"),
            "frame_stride": ep.get("frame_stride"),
            "num_artifact_frames": int(
                ep.get("num_artifact_frames", len(ep.get("all_frames", [])))
            ),
            "artifact_native_resolution": bool(
                ep.get("artifact_native_resolution", False)
            ),
            "artifact_frame_source": ep.get("artifact_frame_source"),
            "artifact_source_resolution": ep.get("artifact_source_resolution"),
        }
        if actor_rank is not None:
            record["actor_rank"] = actor_rank
        if actor_world_size is not None:
            record["actor_world_size"] = actor_world_size
        if ep.get("end_t") is not None:
            record["end_t"] = int(ep["end_t"])
        if ep.get("behavior_metrics") is not None:
            record["behavior_metrics"] = ep.get("behavior_metrics")
        if ep.get("behavior_trace_path") is not None:
            record["behavior_trace_path"] = ep.get("behavior_trace_path")
        if ep.get("object_metrics_available") is not None:
            record["object_metrics_available"] = bool(
                ep.get("object_metrics_available")
            )
        return record

    def write(
        self,
        episodes: list[dict],
        *,
        artifact_group: str,
        episode_index_base: int = 0,
        global_step: Optional[int] = None,
        eval_seed: Optional[int] = None,
        actor_rank: Optional[int] = None,
        actor_world_size: Optional[int] = None,
    ) -> int:
        if not episodes:
            return 0

        os.makedirs(self.log_root, exist_ok=True)
        jsonl_path = os.path.join(self.log_root, "episodes.jsonl")

        for offset, ep in enumerate(episodes):
            ep_idx = episode_index_base + offset
            ep_dir = os.path.join(
                self.log_root,
                artifact_group,
                f"env{ep['env_id']}_ep{ep_idx}",
            )
            os.makedirs(ep_dir, exist_ok=True)
            self._write_episode_files(ep, ep_dir)

            record = self._make_record(
                ep,
                artifact_group=artifact_group,
                global_step=global_step,
                eval_seed=eval_seed,
                actor_rank=actor_rank,
                actor_world_size=actor_world_size,
            )
            episode_path = os.path.join(ep_dir, "episode.json")
            try:
                with open(episode_path, "w") as f:
                    json.dump(record, f, indent=2)
            except Exception as e:
                logger.warning(f"Failed to save episode.json: {e}")

            try:
                with open(jsonl_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
            except Exception as e:
                logger.warning(f"Failed to append to episodes.jsonl: {e}")

        return len(episodes)
