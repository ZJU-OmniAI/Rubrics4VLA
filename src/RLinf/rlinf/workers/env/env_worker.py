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

import asyncio
from collections import defaultdict
import gc
import json
import os
from typing import Any, Literal

import imageio
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.data.embodied_io_struct import (
    ChunkStepResult,
    EmbodiedRolloutResult,
    EnvOutput,
    RolloutResult,
    Trajectory,
)
from rlinf.envs import get_env_cls
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.wrappers import RecordVideo
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.episode_artifacts import (
    EpisodeArtifactBuilder,
    EpisodeArtifactWriter,
)
from rlinf.utils.behavior_diagnostics import (
    BehaviorDiagnosticsRecorder,
    unique_collision_events,
)
from rlinf.utils.libero_collision import classify_unique_collision_events
from rlinf.utils.comm_mapping import ActorShardRoute, CommMapper
from rlinf.utils.metric_utils import compute_split_num
from rlinf.utils.nested_dict_process import update_nested_cfg
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import log_cpu_memory, trim_cpu_memory


class EnvWorker(Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)

        self.cfg = cfg
        self.train_video_cnt = 0
        self.eval_video_cnt = 0
        self.should_stop = False

        self.env_list = []
        self.eval_env_list = []

        self.last_obs_list = []
        self.last_intervened_info_list = []
        self.rollout_epoch = self.cfg.algorithm.get("rollout_epoch", 1)
        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        self.collect_transitions = self.cfg.rollout.get("collect_transitions", False)
        self.collect_prev_infos = self.cfg.rollout.get("collect_prev_infos", True)
        self.stage_num = self.cfg.rollout.pipeline_stage_num
        self.eval_episode_video_counter = 0
        self._eval_episode_artifact_builder = None
        self._eval_episode_artifact_writer = None
        self.behavior_diagnostics_enabled = bool(
            self.cfg.get("behavior_diagnostics", {}).get("enabled", False)
        )
        self.behavior_recorder = None

        # Env configurations
        self.enable_offload = self.cfg.env.train.get("enable_offload", False)
        self.only_eval = getattr(self.cfg.runner, "only_eval", False)
        self.enable_eval = self.cfg.runner.val_check_interval > 0 or self.only_eval
        if not self.only_eval:
            self.train_num_envs_per_stage = (
                self.cfg.env.train.total_num_envs // self._world_size // self.stage_num
            )
        if self.enable_eval:
            self.eval_num_envs_per_stage = (
                self.cfg.env.eval.total_num_envs // self._world_size // self.stage_num
            )
        self.n_train_chunk_steps = (
            self.cfg.env.train.max_steps_per_rollout_epoch
            // self.cfg.actor.model.num_action_chunks
        )
        self.n_eval_chunk_steps = (
            self.cfg.env.eval.max_steps_per_rollout_epoch
            // self.cfg.actor.model.num_action_chunks
        )
        self.actor_split_num = self.get_actor_split_num()

    def init_worker(self):
        self.dst_ranks = {
            "train": self._setup_dst_ranks(
                self.cfg.env.train.total_num_envs // self.stage_num
            ),
        }
        self.src_ranks = {
            "train": self._setup_src_ranks(
                self.cfg.env.train.total_num_envs // self.stage_num
            ),
        }

        if self.enable_eval:
            self.dst_ranks["eval"] = self._setup_dst_ranks(
                self.cfg.env.eval.total_num_envs // self.stage_num
            )
            self.src_ranks["eval"] = self._setup_src_ranks(
                self.cfg.env.eval.total_num_envs // self.stage_num
            )
        self.log_info(f"Env worker initialized with dst_ranks: {self.dst_ranks}")
        self.log_info(f"Env worker initialized with src_ranks: {self.src_ranks}")
        train_env_cls = get_env_cls(self.cfg.env.train.env_type, self.cfg.env.train)
        eval_env_cls = get_env_cls(self.cfg.env.eval.env_type, self.cfg.env.eval)

        # This is a barrier to ensure all envs' initial setup upon import is done
        # Essential for RealWorld env to ensure initial ROS node setup is done
        self.broadcast(
            True,
            groups=[(self._group_name, list(range(self._world_size)))],
        )

        self.update_env_cfg()

        train_env_cls = get_env_cls(self.cfg.env.train.env_type, self.cfg.env.train)
        eval_env_cls = get_env_cls(self.cfg.env.eval.env_type, self.cfg.env.eval)

        if not self.only_eval:
            self.env_list = self._setup_env_and_wrappers(
                env_cls=train_env_cls,
                env_cfg=self.cfg.env.train,
                num_envs_per_stage=self.train_num_envs_per_stage,
            )
        if self.enable_eval:
            self.eval_env_list = self._setup_env_and_wrappers(
                env_cls=eval_env_cls,
                env_cfg=self.cfg.env.eval,
                num_envs_per_stage=self.eval_num_envs_per_stage,
            )
            if self.behavior_diagnostics_enabled:
                for env in self.eval_env_list:
                    updated = self._set_env_attr_if_present(
                        env,
                        "enable_behavior_object_info",
                        True,
                    )
                    self.logger.warning(
                        "[BehaviorDiagnostics] set enable_behavior_object_info=%s "
                        "on eval env updated=%s env_type=%s",
                        True,
                        updated,
                        type(env).__name__,
                    )
                    if self.cfg.behavior_diagnostics.get("collision_metrics", True):
                        collision_updated = self._set_env_attr_if_present(
                            env,
                            "enable_behavior_collision_info",
                            True,
                        )
                        self.logger.warning(
                            "[BehaviorDiagnostics] set enable_behavior_collision_info=%s "
                            "on eval env updated=%s env_type=%s",
                            True,
                            collision_updated,
                            type(env).__name__,
                        )
            if self.behavior_diagnostics_enabled:
                self.behavior_recorder = BehaviorDiagnosticsRecorder(
                    self.cfg.behavior_diagnostics,
                    worker_rank=self._rank,
                    num_stages=self.stage_num,
                    num_envs_per_stage=self.eval_num_envs_per_stage,
                    horizon=self.cfg.actor.model.num_action_chunks,
                    env_type=self.cfg.env.eval.env_type,
                    logger=self.logger,
                )

        if not self.only_eval:
            self._init_env()

    def update_env_cfg(self):
        # train env
        train_override_cfgs = self.cfg.env.train.get("override_cfgs", None)
        if train_override_cfgs is not None:
            assert len(train_override_cfgs) > self._rank, (
                f"{len(train_override_cfgs)=} > {self._rank=}"
            )

            general_train_override_cfg = OmegaConf.to_container(
                self.cfg.env.train.get("override_cfg", {}), resolve=True
            )
            override_cfg = OmegaConf.to_container(
                train_override_cfgs[self._rank], resolve=True
            ).copy()

            base_cfg = {}
            base_cfg = update_nested_cfg(base_cfg, general_train_override_cfg)
            base_cfg = update_nested_cfg(base_cfg, override_cfg)
            setattr(self.cfg.env.train, "override_cfg", OmegaConf.create(base_cfg))

        eval_override_cfgs = self.cfg.env.eval.get("override_cfgs", None)
        if eval_override_cfgs is not None:
            assert len(eval_override_cfgs) > self._rank, (
                f"{len(eval_override_cfgs)=} > {self._rank=}"
            )

            general_eval_override_cfg = OmegaConf.to_container(
                self.cfg.env.eval.get("override_cfg", {}), resolve=True
            )
            eval_override_cfg = OmegaConf.to_container(
                eval_override_cfgs[self._rank], resolve=True
            ).copy()
            base_eval_cfg = {}
            base_eval_cfg = update_nested_cfg(base_eval_cfg, general_eval_override_cfg)
            base_eval_cfg = update_nested_cfg(base_eval_cfg, eval_override_cfg)
            setattr(self.cfg.env.eval, "override_cfg", OmegaConf.create(base_eval_cfg))

    def _setup_env_and_wrappers(self, env_cls, env_cfg, num_envs_per_stage: int):
        env_list = []

        for stage_id in range(self.stage_num):
            env = env_cls(
                cfg=env_cfg,
                num_envs=num_envs_per_stage,
                seed_offset=self._rank * self.stage_num + stage_id,
                total_num_processes=self._world_size * self.stage_num,
                worker_info=self.worker_info,
            )
            rubrics_capture_cfg = env_cfg.video_cfg.get("rubrics_capture", {})
            rubrics_capture_enabled = bool(
                rubrics_capture_cfg.get("enabled", False)
            )
            if env_cfg.video_cfg.save_video or rubrics_capture_enabled:
                env = RecordVideo(env, env_cfg.video_cfg)
            if env_cfg.get("data_collection", None) and getattr(
                env_cfg.data_collection, "enabled", False
            ):
                from rlinf.envs.wrappers import CollectEpisode

                env = CollectEpisode(
                    env,
                    save_dir=env_cfg.data_collection.save_dir,
                    rank=self._rank,
                    num_envs=num_envs_per_stage,
                    export_format=getattr(
                        env_cfg.data_collection, "export_format", "pickle"
                    ),
                    robot_type=getattr(env_cfg.data_collection, "robot_type", "panda"),
                    fps=getattr(env_cfg.data_collection, "fps", 10),
                    only_success=getattr(
                        env_cfg.data_collection, "only_success", False
                    ),
                    stats_sample_ratio=getattr(
                        env_cfg.data_collection, "stats_sample_ratio", 0.1
                    ),
                    finalize_interval=getattr(
                        env_cfg.data_collection, "finalize_interval", 100
                    ),
                )
            env_list.append(env)
        return env_list

    @staticmethod
    def _set_env_attr_if_present(env, name: str, value: Any) -> bool:
        current = env
        seen = set()
        updated = False
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if (
                name in getattr(current, "__dict__", {})
                or hasattr(type(current), name)
            ):
                setattr(current, name, value)
                updated = True
            current = getattr(current, "env", None)
        return updated

    def _setup_dst_ranks(self, batch_size: int) -> list[tuple[int, int]]:
        """Compute rollout peer ranks for this env worker.

        This mapping supports both one-to-many and many-to-one env/rollout layouts.
        The returned ranks are used as communication counterparts for both sending
        env outputs and receiving action chunks.

        Args:
            batch_size: Total env batch size per pipeline stage across all workers.

        Returns:
            Ordered ``(rollout_rank, batch_size)`` tuples this env worker should send
            env outputs to.
        """
        env_world_size = self._component_placement.get_world_size("env")
        rollout_world_size = self._component_placement.get_world_size("rollout")
        return CommMapper.get_dst_ranks(
            batch_size=batch_size,
            src_world_size=env_world_size,
            dst_world_size=rollout_world_size,
            src_rank=self._rank,
        )

    def _setup_src_ranks(self, batch_size: int) -> list[tuple[int, int]]:
        """Compute rollout source ranks and sizes for receiving action chunks."""
        env_world_size = self._component_placement.get_world_size("env")
        rollout_world_size = self._component_placement.get_world_size("rollout")
        return CommMapper.get_src_ranks(
            batch_size=batch_size,
            src_world_size=rollout_world_size,
            dst_world_size=env_world_size,
            dst_rank=self._rank,
        )

    def _init_env(self):
        for i in range(self.stage_num):
            if self.cfg.env.train.auto_reset:
                extracted_obs, _ = self.env_list[i].reset()
                self.last_obs_list.append(extracted_obs)
                self.last_intervened_info_list.append((None, None))
            if self.enable_offload and hasattr(self.env_list[i], "offload"):
                self.env_list[i].offload()

    def _pop_high_freq_episode_clips(self, env) -> list[dict[str, Any]]:
        curr = env
        while curr is not None:
            if hasattr(curr, "pop_completed_episode_clips"):
                clips = curr.pop_completed_episode_clips()
                if clips:
                    self.logger.debug(
                        "[EnvWorker] popped rubrics clips "
                        f"count={len(clips)} "
                        f"env_ids={[int(clip.get('env_id', -1)) for clip in clips]}"
                    )
                return clips
            curr = getattr(curr, "env", None)
        return []

    def _episode_video_log_dir(self) -> str:
        runner_log_path = self.cfg.runner.logger.get("log_path", "logs")
        default_log_dir = os.path.join(runner_log_path, "episode_videos")
        episode_cfg = self.cfg.get("episode_video_log", {})
        log_dir = episode_cfg.get("log_dir", default_log_dir)
        if not os.path.isabs(log_dir):
            log_dir = os.path.join(runner_log_path, log_dir)
        return log_dir

    def _episode_video_log_enabled(self) -> bool:
        episode_cfg = self.cfg.get("episode_video_log", {})
        return bool(episode_cfg.get("enabled", False))

    def _get_eval_episode_artifact_builder(self) -> EpisodeArtifactBuilder:
        if self._eval_episode_artifact_builder is None:
            episode_cfg = self.cfg.get("episode_video_log", {})
            retain_all_frames = bool(
                episode_cfg.get(
                    "save_eval_full_trajectory",
                    episode_cfg.get("save_full_trajectory", True),
                )
            )
            self._eval_episode_artifact_builder = EpisodeArtifactBuilder(
                frame_interval=episode_cfg.get("frame_interval", 10),
                max_frames=episode_cfg.get("max_frames", 16),
                retain_all_frames=retain_all_frames,
            )
        return self._eval_episode_artifact_builder

    def _get_eval_episode_artifact_writer(self) -> EpisodeArtifactWriter:
        if self._eval_episode_artifact_writer is None:
            episode_cfg = self.cfg.get("episode_video_log", {})
            log_root = os.path.join(
                self._episode_video_log_dir(),
                "episode_video_log",
                "eval",
            )
            self._eval_episode_artifact_writer = EpisodeArtifactWriter(
                log_root=log_root,
                video_fps=episode_cfg.get("video_fps", 4),
                send_as_video=episode_cfg.get("send_as_video", True),
                save_full_trajectory=episode_cfg.get(
                    "save_eval_full_trajectory",
                    episode_cfg.get("save_full_trajectory", True),
                ),
                save_key_frames=episode_cfg.get("save_key_frames", True),
            )
        return self._eval_episode_artifact_writer

    def _get_eval_episode_full_video_path(
        self,
        *,
        seed: int,
        env_id: int,
        episode_index: int,
    ) -> str:
        artifact_group = f"eval_seed{seed}"
        return os.path.abspath(
            os.path.join(
                self._get_eval_episode_artifact_writer().log_root,
                artifact_group,
                f"env{env_id}_ep{episode_index}",
                "full_trajectory.mp4",
            )
        )

    def _save_eval_episode_artifacts(
        self,
        high_freq_episode_clips: list[dict[str, Any]],
        env=None,
    ) -> None:
        if not high_freq_episode_clips or not self._episode_video_log_enabled():
            return

        # Env ids are local to each worker.  Use the worker rank for artifact
        # partitioning so multi-GPU eval workers cannot overwrite env0 files.
        seed = self._rank if env is not None else 0
        episode_index_base = self.eval_episode_video_counter
        episodes = self._get_eval_episode_artifact_builder().build_from_clips(
            high_freq_episode_clips
        )
        self._get_eval_episode_artifact_writer().write(
            episodes,
            artifact_group=f"eval_seed{seed}",
            episode_index_base=episode_index_base,
            global_step=None,
            eval_seed=seed,
        )
        self._save_eval_collision_artifacts(
            high_freq_episode_clips,
            env=env,
            episode_index_base=episode_index_base,
        )
        self.eval_episode_video_counter += len(episodes)

    def _attach_behavior_records_to_clips(
        self,
        high_freq_episode_clips: list[dict[str, Any]] | None,
        behavior_records: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        if not high_freq_episode_clips or not behavior_records:
            return high_freq_episode_clips
        if (
            self.behavior_recorder is not None
            and not self.behavior_recorder.save_episode_records
        ):
            return high_freq_episode_clips

        records_by_env: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for record in behavior_records:
            env_id = record.get("env_id")
            if env_id is None:
                continue
            records_by_env[int(env_id)].append(record)

        for clip in high_freq_episode_clips:
            env_id = clip.get("env_id")
            if env_id is None:
                continue
            queue = records_by_env.get(int(env_id))
            if not queue:
                continue
            record = queue.pop(0)
            clip["behavior_metrics"] = record.get("behavior_metrics")
            clip["behavior_trace_path"] = record.get("behavior_trace_path")
            clip["object_metrics_available"] = record.get(
                "object_metrics_available", False
            )
        return high_freq_episode_clips

    def _save_eval_collision_artifacts(
        self,
        high_freq_episode_clips: list[dict[str, Any]],
        env=None,
        episode_index_base: int = 0,
    ) -> None:
        if not high_freq_episode_clips:
            return

        video_cfg = self.cfg.env.eval.video_cfg
        episode_cfg = self.cfg.get("episode_video_log", {})
        log_root = self.cfg.runner.logger.get("log_path", "logs")
        save_episode_clips = bool(video_cfg.get("save_episode_clips", False))
        reuse_episode_videos = bool(
            episode_cfg.get(
                "save_eval_full_trajectory",
                episode_cfg.get("save_full_trajectory", True),
            )
        )
        # Env ids are local to each worker; rank keeps episode artifacts unique.
        seed = self._rank if env is not None else 0
        eval_episode_dir = os.path.join(
            video_cfg.video_base_dir,
            f"seed_{seed}",
            "episodes",
        )

        base_dir = os.path.join(log_root, "collision_eval")
        jsonl_path = os.path.join(base_dir, "collisions.jsonl")

        if save_episode_clips:
            os.makedirs(eval_episode_dir, exist_ok=True)
        os.makedirs(base_dir, exist_ok=True)
        if not reuse_episode_videos:
            video_dir = os.path.join(base_dir, "videos")
            os.makedirs(video_dir, exist_ok=True)

        for offset, clip in enumerate(high_freq_episode_clips):
            episode_index = episode_index_base + offset
            env_id = int(clip.get("env_id", -1))
            task_id = clip.get("task_id")
            success = bool(clip.get("success", False))
            clip_stem = (
                f"episode_{episode_index:06d}"
                f"_env{env_id}_task{task_id if task_id is not None else 'na'}.mp4"
            )
            if reuse_episode_videos:
                video_path = self._get_eval_episode_full_video_path(
                    seed=seed,
                    env_id=env_id,
                    episode_index=episode_index,
                )
            else:
                video_path = os.path.abspath(os.path.join(video_dir, clip_stem))
            frames = clip.get("frames")
            if torch.is_tensor(frames):
                frame_array = frames.cpu().numpy()
            else:
                frame_array = np.asarray(frames)

            if frame_array.size > 0:
                fps = max(1, int(clip.get("fps", 10)))
                if save_episode_clips:
                    eval_episode_path = os.path.join(eval_episode_dir, clip_stem)
                    with imageio.get_writer(eval_episode_path, fps=fps) as writer:
                        for frame in frame_array:
                            writer.append_data(np.asarray(frame, dtype=np.uint8))
                if not reuse_episode_videos:
                    with imageio.get_writer(video_path, fps=fps) as writer:
                        for frame in frame_array:
                            writer.append_data(np.asarray(frame, dtype=np.uint8))

            raw_collision_events = list(clip.get("collision_events", []))
            if "libero" in str(self.cfg.env.eval.env_type).lower():
                all_contact_events, collision_events = classify_unique_collision_events(
                    raw_collision_events,
                    task_suite_name=self._collision_task_suite_name(),
                    task_id=task_id,
                )
            else:
                collision_events = unique_collision_events(raw_collision_events)
                all_contact_events = list(collision_events)
            collided_bodies = {
                body
                for event in collision_events
                for body in (event.get("body1"), event.get("body2"))
                if body
            }
            collided_objects = {
                body
                for event in collision_events
                for body, body_type in (
                    (event.get("body1"), event.get("body1_type")),
                    (event.get("body2"), event.get("body2_type")),
                )
                if body and body_type in {"operable", "fixture", "inoperable"}
            }

            record = {
                "video_path": video_path,
                "artifact_group": f"eval_seed{seed}",
                "env_id": env_id,
                "episode_index": episode_index,
                "task_key": clip.get("task_key"),
                "task_id": task_id,
                "trial_id": clip.get("trial_id"),
                "task_description": clip.get("task_description"),
                "success": success,
                "raw_collision_count": len(raw_collision_events),
                "unique_contact_count": len(all_contact_events),
                "collision": bool(collision_events),
                "collision_count": len(collision_events),
                "collided_bodies": sorted(collided_bodies),
                "collided_objects": sorted(collided_objects),
                "collision_events": collision_events,
                "all_contact_events": all_contact_events,
            }
            with open(jsonl_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _collision_task_suite_name(self) -> str | None:
        task_suite_name = None
        if getattr(self.cfg, "env", None) is not None:
            if getattr(self.cfg.env, "eval", None) is not None:
                task_suite_name = self.cfg.env.eval.get("task_suite_name", None)
            if task_suite_name is None and getattr(self.cfg.env, "train", None) is not None:
                task_suite_name = self.cfg.env.train.get("task_suite_name", None)
        return task_suite_name

    @Worker.timer("env_interact_step")
    def env_interact_step(
        self, chunk_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to interact with the environment.
        """
        chunk_actions = prepare_actions(
            raw_chunk_actions=chunk_actions,
            env_type=self.cfg.env.train.env_type,
            model_type=self.cfg.actor.model.model_type,
            num_action_chunks=self.cfg.actor.model.num_action_chunks,
            action_dim=self.cfg.actor.model.action_dim,
            policy=self.cfg.actor.model.get("policy_setup", None),
            wm_env_type=self.cfg.env.train.get("wm_env_type", None),
        )
        env_info = {}

        chunk_step_result = self.env_list[stage_id].chunk_step(chunk_actions)
        if isinstance(chunk_step_result, tuple) and len(chunk_step_result) >= 6:
            (
                obs_list,
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                chunk_episode_ends,
                infos_list,
            ) = chunk_step_result[:6]
        else:
            obs_list, chunk_rewards, chunk_terminations, chunk_truncations, infos_list = (
                chunk_step_result
            )
            chunk_episode_ends = None
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        if not self.cfg.env.train.auto_reset:
            if self.cfg.env.train.ignore_terminations:
                if chunk_truncations[:, -1].any():
                    assert chunk_truncations[:, -1].all()
                    if "episode" in infos:
                        for key in infos["episode"]:
                            env_info[key] = infos["episode"][key].cpu()
            else:
                if "episode" in infos:
                    for key in infos["episode"]:
                        env_info[key] = infos["episode"][key].cpu()
        elif chunk_dones.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][chunk_dones[:, -1]].cpu()

        intervene_actions = (
            infos["intervene_action"] if "intervene_action" in infos else None
        )
        intervene_flags = infos["intervene_flag"] if "intervene_flag" in infos else None
        if self.cfg.env.train.auto_reset and chunk_dones.any():
            if "intervene_action" in infos["final_info"]:
                intervene_actions = infos["final_info"]["intervene_action"]
                intervene_flags = infos["final_info"]["intervene_flag"]

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=infos["final_observation"]
            if "final_observation" in infos
            else None,
            rewards=chunk_rewards,
            dones=chunk_dones,
            terminations=chunk_terminations,
            truncations=chunk_truncations,
            episode_ends=chunk_episode_ends,
            high_freq_episode_clips=self._pop_high_freq_episode_clips(
                self.env_list[stage_id]
            ),
            intervene_actions=intervene_actions,
            intervene_flags=intervene_flags,
        )
        return env_output, env_info

    def env_evaluate_step(
        self,
        raw_actions: torch.Tensor,
        stage_id: int,
        action_meta: dict[str, Any] | None = None,
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to evaluate the environment.
        """
        chunk_actions = prepare_actions(
            raw_chunk_actions=raw_actions,
            env_type=self.cfg.env.eval.env_type,
            model_type=self.cfg.actor.model.model_type,
            num_action_chunks=self.cfg.actor.model.num_action_chunks,
            action_dim=self.cfg.actor.model.action_dim,
            policy=self.cfg.actor.model.get("policy_setup", None),
            wm_env_type=self.cfg.env.eval.get("wm_env_type", None),
        )
        env_info = {}

        chunk_step_result = self.eval_env_list[stage_id].chunk_step(chunk_actions)
        if isinstance(chunk_step_result, tuple) and len(chunk_step_result) >= 6:
            (
                obs_list,
                _,
                chunk_terminations,
                chunk_truncations,
                chunk_episode_ends,
                infos_list,
            ) = chunk_step_result[:6]
        else:
            obs_list, _, chunk_terminations, chunk_truncations, infos_list = (
                chunk_step_result
            )
            chunk_episode_ends = None
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)

        behavior_records = []
        if self.behavior_recorder is not None:
            behavior_records = self.behavior_recorder.record_chunk(
                stage_id=stage_id,
                chunk_actions=chunk_actions,
                terminations=chunk_terminations,
                truncations=chunk_truncations,
                episode_ends=chunk_episode_ends,
                infos_list=infos_list,
                env=self.eval_env_list[stage_id],
                latencies_s=(action_meta or {}).get("latencies_s"),
                auto_reset=self.cfg.env.eval.auto_reset,
                close_after_done=self.cfg.env.eval.get("ignore_terminations", False),
            )

        if chunk_dones.any():
            if "episode" in infos:
                for key in infos["episode"]:
                    env_info[key] = infos["episode"][key].cpu()
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][chunk_dones[:, -1]].cpu()

        high_freq_episode_clips = self._pop_high_freq_episode_clips(
            self.eval_env_list[stage_id]
        )
        high_freq_episode_clips = self._attach_behavior_records_to_clips(
            high_freq_episode_clips, behavior_records
        )

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=infos["final_observation"]
            if "final_observation" in infos
            else None,
            high_freq_episode_clips=high_freq_episode_clips,
        )
        return env_output, env_info

    def recv_chunk_actions(
        self, input_channel: Channel, mode="train"
    ) -> np.ndarray | dict[str, Any]:
        """Receive and merge chunked actions for the current env worker.

        The method fetches one action shard from each mapped rollout source rank
        under a deterministic channel key pattern and concatenates them on the
        batch dimension.

        Args:
            input_channel: Channel carrying rollout->env action chunks.
            mode: Rollout mode, either ``"train"`` or ``"eval"``.

        Returns:
            Concatenated action chunk array with shape ``[num_envs_per_stage, ...]``.
        """
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        src_ranks_and_sizes = self.src_ranks[mode]
        chunk_action = []
        metadata_chunks: dict[str, list[Any]] = defaultdict(list)
        saw_payload = False
        for src_rank, expected_size in src_ranks_and_sizes:
            action_i = input_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra=f"{mode}_actions"
                ),
            )
            action_meta = {}
            if isinstance(action_i, dict):
                saw_payload = True
                action_meta = {k: v for k, v in action_i.items() if k != "actions"}
                action_i = action_i["actions"]
            if isinstance(action_i, torch.Tensor):
                action_i = action_i.detach().cpu().numpy()
            else:
                action_i = np.asarray(action_i)
            assert action_i.shape[0] == expected_size, (
                f"Expected action shard size {expected_size} from rollout rank {src_rank}, "
                f"got shape {action_i.shape}."
            )
            chunk_action.append(action_i)
            for key, value in action_meta.items():
                metadata_chunks[key].append(value)
        chunk_action = np.concatenate(chunk_action, axis=0)
        expected_total_size = sum(size for _, size in src_ranks_and_sizes)
        assert chunk_action.shape[0] == expected_total_size, (
            f"Expected concatenated action size {expected_total_size}, got {chunk_action.shape[0]}."
        )
        if not saw_payload:
            return chunk_action

        payload = {"actions": chunk_action}
        for key, values in metadata_chunks.items():
            payload[key] = self._merge_action_metadata(values)
        return payload

    @staticmethod
    def _merge_action_metadata(values: list[Any]) -> Any:
        if not values:
            return None
        first = values[0]
        if isinstance(first, torch.Tensor):
            return torch.cat([v.detach().cpu() for v in values], dim=0)
        if isinstance(first, np.ndarray):
            return np.concatenate(values, axis=0)
        if isinstance(first, list):
            return [item for sublist in values for item in sublist]
        return first

    def recv_rollout_results(
        self, input_channel: Channel, mode="train"
    ) -> RolloutResult:
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        src_ranks_and_sizes = self.src_ranks[mode]
        rollout_results: list[RolloutResult] = []

        def _infer_rollout_batch_size(rollout_result: RolloutResult) -> int:
            for field_name in (
                "actions",
                "prev_logprobs",
                "prev_values",
                "bootstrap_values",
                "versions",
            ):
                value = getattr(rollout_result, field_name, None)
                if isinstance(value, torch.Tensor):
                    return value.shape[0]
            if rollout_result.forward_inputs:
                first_tensor = next(iter(rollout_result.forward_inputs.values()))
                if isinstance(first_tensor, torch.Tensor):
                    return first_tensor.shape[0]
            raise ValueError("Cannot infer batch size from rollout result.")

        for src_rank, expected_size in src_ranks_and_sizes:
            rollout_result = input_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra=f"{mode}_rollout_results"
                ),
            )

            actual_size = _infer_rollout_batch_size(rollout_result)
            assert actual_size == expected_size, (
                f"Expected rollout result size {expected_size} from rollout rank {src_rank}, "
                f"got batch size {actual_size}."
            )

            rollout_results.append(rollout_result)

        return RolloutResult.merge_rollout_results(rollout_results)

    def compute_bootstrap_rewards(
        self,
        env_output: EnvOutput,
        bootstrap_values: torch.Tensor | None,
    ) -> torch.Tensor | None:
        rewards = env_output.rewards
        if rewards is None:
            return None

        adjusted_rewards = rewards.clone()
        if (
            bootstrap_values is None
            or not self.cfg.env.train.auto_reset
            or env_output.dones is None
        ):
            return adjusted_rewards

        bootstrap_type = self.cfg.algorithm.get("bootstrap_type", "standard")
        if bootstrap_type == "standard":
            last_step_truncations = env_output.truncations[:, -1]
        else:
            last_step_truncations = env_output.dones[:, -1]

        if not last_step_truncations.any():
            return adjusted_rewards

        final_values = torch.zeros_like(adjusted_rewards[:, -1], dtype=torch.float32)
        final_values[last_step_truncations] = (
            bootstrap_values[last_step_truncations].reshape(-1).to(torch.float32)
        )
        adjusted_rewards[:, -1] += self.cfg.algorithm.gamma * final_values
        return adjusted_rewards

    def finish_rollout(self, mode="train"):
        # reset
        if mode == "train":
            for i in range(self.stage_num):
                if self.cfg.env.train.video_cfg.save_video and isinstance(
                    self.env_list[i], RecordVideo
                ):
                    self.env_list[i].flush_video()
                self.env_list[i].update_reset_state_ids()
        elif mode == "eval":
            for i in range(self.stage_num):
                if self.cfg.env.eval.video_cfg.save_video and isinstance(
                    self.eval_env_list[i], RecordVideo
                ):
                    self.eval_env_list[i].flush_video()
                if not self.cfg.env.eval.auto_reset:
                    self.eval_env_list[i].update_reset_state_ids()

    def split_env_batch(
        self,
        env_batch: dict[str, Any],
        sizes: list[int],
        mode: Literal["train", "eval"],
    ) -> list[dict[str, Any]]:
        """Split one env batch dict into size-specified sub-batches along dim-0.

        Tensor values are chunked on dim-0; list values are sliced proportionally;
        nested dict values are split recursively.

        Args:
            env_batch: Env output dictionary produced by ``EnvOutput.to_dict``.
            sizes: Batch sizes for each destination rank.
            mode: Rollout mode used for list-length validation.

        Returns:
            A list of split env batches, one item per destination rank.
        """
        count = len(sizes)
        total_size = sum(sizes)
        splitted_env_batches = [{} for _ in range(count)]
        for key, value in env_batch.items():
            if isinstance(value, torch.Tensor):
                assert value.shape[0] == total_size, (
                    f"Tensor field '{key}' expected batch size {total_size}, got {value.shape[0]}."
                )
                splitted_values = torch.split(value, sizes, dim=0)
                for i in range(count):
                    splitted_env_batches[i][key] = splitted_values[i].contiguous()
            elif isinstance(value, list):
                length = len(value)
                if mode == "train":
                    assert length == self.train_num_envs_per_stage, (
                        f"Mode {mode}: key '{key}' expected length {self.train_num_envs_per_stage} "
                        f"(train_num_envs_per_stage), got {length}"
                    )
                elif mode == "eval":
                    assert length == self.eval_num_envs_per_stage, (
                        f"Mode {mode}: key '{key}' expected length {self.eval_num_envs_per_stage} "
                        f"(eval_num_envs_per_stage), got {length}"
                    )
                assert length == total_size, (
                    f"List field '{key}' expected length {total_size}, got {length}."
                )
                begin = 0
                for i, size in enumerate(sizes):
                    splitted_env_batches[i][key] = value[begin : begin + size]
                    begin += size
            elif isinstance(value, dict):
                splitted_sub_batches = self.split_env_batch(value, sizes, mode)
                for i in range(count):
                    splitted_env_batches[i][key] = splitted_sub_batches[i]
            else:
                for i in range(count):
                    splitted_env_batches[i][key] = value

        return splitted_env_batches

    def send_env_batch(
        self,
        output_channel: Channel,
        env_batch: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
    ) -> None:
        """Send split env batches to mapped rollout ranks.

        Each destination rank receives one split batch via a stable key built from
        ``src_rank``, ``dst_rank`` and ``mode``.

        Args:
            output_channel: Channel carrying env->rollout outputs.
            env_batch: Env output dictionary for one pipeline stage.
            mode: Rollout mode, either ``"train"`` or ``"eval"``.
        """
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        dst_ranks_and_sizes = self.dst_ranks[mode]
        split_sizes = [size for _, size in dst_ranks_and_sizes]
        env_batches = self.split_env_batch(env_batch, split_sizes, mode)
        for (rank, _), env_batch_i in zip(dst_ranks_and_sizes, env_batches):
            output_channel.put(
                item=env_batch_i,
                key=CommMapper.build_channel_key(self._rank, rank, extra=f"{mode}_obs"),
            )

    def bootstrap_step(self) -> list[EnvOutput]:
        def get_zero_dones() -> torch.Tensor:
            return (
                torch.zeros((self.train_num_envs_per_stage,), dtype=bool)
                .unsqueeze(1)
                .repeat(1, self.cfg.actor.model.num_action_chunks)
            )

        env_outputs: list[EnvOutput] = []
        if not self.cfg.env.train.auto_reset:
            for stage_id in range(self.stage_num):
                self.env_list[stage_id].is_start = True
                extracted_obs, infos = self.env_list[stage_id].reset()
                dones = get_zero_dones()
                terminations = dones.clone()
                truncations = dones.clone()

                env_output = EnvOutput(
                    obs=extracted_obs,
                    dones=dones,
                    terminations=terminations,
                    truncations=truncations,
                    episode_ends=terminations.clone(),
                    final_obs=infos["final_observation"]
                    if "final_observation" in infos
                    else None,
                    intervene_actions=None,
                    intervene_flags=None,
                )
                env_outputs.append(env_output)
        else:
            dones = get_zero_dones()
            terminations = dones.clone()
            truncations = dones.clone()

            for stage_id in range(self.stage_num):
                env_output = EnvOutput(
                    obs=self.last_obs_list[stage_id],
                    rewards=None,
                    dones=dones,
                    terminations=terminations,
                    truncations=truncations,
                    intervene_actions=self.last_intervened_info_list[stage_id][0],
                    intervene_flags=self.last_intervened_info_list[stage_id][1],
                )
                env_outputs.append(env_output)

        return env_outputs

    def record_env_metrics(
        self, env_metrics: dict[str, list], env_info: dict[str, Any], epoch: int
    ):
        for key, value in env_info.items():
            if (
                not self.cfg.env.train.auto_reset
                and not self.cfg.env.train.ignore_terminations
            ):
                if key in env_metrics and len(env_metrics[key]) > epoch:
                    env_metrics[key][epoch] = value
                else:
                    env_metrics[key].append(value)
            else:
                env_metrics[key].append(value)

    def store_last_obs_and_intervened_info(self, env_output_list: list[EnvOutput]):
        self.last_obs_list = [env_output.obs for env_output in env_output_list]
        self.last_intervened_info_list = [
            (env_output.intervene_actions, env_output.intervene_flags)
            for env_output in env_output_list
        ]

    async def send_rollout_trajectories(
        self,
        rollout_result: EmbodiedRolloutResult,
        channel: Channel,
        *,
        stage_id: int | None = None,
        routes: list[ActorShardRoute] | None = None,
    ):
        if routes is None:
            trajectories: list[Trajectory] = rollout_result.to_splited_trajectories(
                self.actor_split_num
            )
            log_cpu_memory(
                self.logger,
                "env.send_trajectories.built",
                env_rank=self._rank,
                stage_id=stage_id,
                trajectories=len(trajectories),
                keyed=False,
            )
            for idx, trajectory in enumerate(trajectories):
                work = channel.put(trajectory, async_op=True)
                if work is not None:
                    await work.async_wait()
                trajectories[idx] = None
            trajectories.clear()
            log_cpu_memory(
                self.logger,
                "env.send_trajectories.after_put",
                env_rank=self._rank,
                stage_id=stage_id,
                keyed=False,
            )
            return

        if stage_id is None:
            raise ValueError("stage_id is required when sending keyed trajectories.")
        split_sizes = [route.split_size for route in routes]
        trajectories = rollout_result.to_sized_trajectories(split_sizes)
        log_cpu_memory(
            self.logger,
            "env.send_trajectories.built",
            env_rank=self._rank,
            stage_id=stage_id,
            trajectories=len(trajectories),
            keyed=True,
        )
        for idx, (route, trajectory) in enumerate(zip(routes, trajectories)):
            work = channel.put(
                trajectory,
                key=CommMapper.build_channel_key(
                    self._rank,
                    route.actor_rank,
                    extra=f"train_trajectory_{route.shard_id}",
                ),
                async_op=True,
            )
            if work is not None:
                await work.async_wait()
            trajectories[idx] = None
        trajectories.clear()
        log_cpu_memory(
            self.logger,
            "env.send_trajectories.after_put",
            env_rank=self._rank,
            stage_id=stage_id,
            keyed=True,
        )

    def _actor_routes_for_stage(self, stage_id: int) -> list[ActorShardRoute]:
        total_batch_size = self.cfg.env.train.total_num_envs
        actor_world_size = self._component_placement.get_world_size("actor")
        return CommMapper.get_actor_shard_routes(
            total_batch_size=total_batch_size,
            env_world_size=self._world_size,
            actor_world_size=actor_world_size,
            stage_num=self.stage_num,
            env_rank=self._rank,
            stage_id=stage_id,
        )

    def _slice_task_ids_for_route(
        self, task_ids: torch.Tensor | None, route: ActorShardRoute
    ) -> torch.Tensor | None:
        if task_ids is None:
            return None
        return task_ids[route.local_begin : route.local_end].cpu().contiguous()

    def _num_frames_in_clip(self, frames: Any) -> int:
        if frames is None:
            return 0
        if torch.is_tensor(frames):
            return int(frames.shape[0]) if frames.dim() > 0 else 0
        if isinstance(frames, np.ndarray):
            return int(frames.shape[0]) if frames.ndim > 0 else 0
        if isinstance(frames, (list, tuple)):
            return len(frames)
        arr = np.asarray(frames)
        return int(arr.shape[0]) if arr.ndim > 0 else 0

    def _nbytes_in_clip_frames(self, frames: Any) -> int:
        if frames is None:
            return 0
        if torch.is_tensor(frames):
            return int(frames.numel() * frames.element_size())
        if isinstance(frames, np.ndarray):
            return int(frames.nbytes)
        if isinstance(frames, (list, tuple)):
            return sum(self._nbytes_in_clip_frames(item) for item in frames)
        arr = np.asarray(frames)
        return int(arr.nbytes)

    def _summarize_high_freq_episode_clips(
        self,
        clips: list[dict[str, Any]] | None,
    ) -> tuple[int, int, float]:
        if not clips:
            return 0, 0, 0.0
        frame_count = 0
        byte_count = 0
        for clip in clips:
            if not isinstance(clip, dict):
                continue
            frames = clip.get("frames")
            frame_count += self._num_frames_in_clip(frames)
            byte_count += self._nbytes_in_clip_frames(frames)
        return len(clips), frame_count, byte_count / (1024**3)

    def _rubrics_key_frame_indices(self, n: int) -> list[int]:
        if n <= 0:
            return []
        if n <= 2:
            return list(range(n))

        rubrics_cfg = self.cfg.get("rubrics", {})
        fraction = rubrics_cfg.get("frame_fraction")
        if fraction is not None:
            from utils.video_utils import retained_frame_indices

            return retained_frame_indices(n, fraction)
        frame_interval = max(1, int(rubrics_cfg.get("frame_interval", 10)))
        max_frames = max(1, int(rubrics_cfg.get("max_frames", 16)))

        indices = list(range(0, n - 1, frame_interval))
        if (n - 1) not in indices:
            indices.append(n - 1)

        if len(indices) > max_frames:
            if max_frames == 1:
                indices = [indices[-1]]
            else:
                step = (len(indices) - 1) / (max_frames - 1)
                indices = [indices[round(i * step)] for i in range(max_frames)]
        return indices

    def _take_clip_frames(self, frames: Any, indices: list[int]):
        if frames is None or not indices:
            return frames
        if torch.is_tensor(frames):
            index_tensor = torch.as_tensor(
                indices,
                dtype=torch.long,
                device=frames.device,
            )
            return frames.index_select(0, index_tensor).cpu().contiguous()
        if isinstance(frames, np.ndarray):
            if frames.ndim == 0:
                return frames
            return frames[indices].copy()
        if isinstance(frames, (list, tuple)):
            return [
                np.array(frames[int(idx)], copy=True)
                if isinstance(frames[int(idx)], np.ndarray)
                else frames[int(idx)]
                for idx in indices
            ]
        arr = np.asarray(frames)
        if arr.ndim == 0:
            return frames
        return arr[indices].copy()

    def _compact_clip_to_rubrics_key_frames(
        self,
        clip: dict[str, Any],
    ) -> dict[str, Any]:
        clip_copy = {key: value for key, value in clip.items() if key != "frames"}
        frames = clip.get("frames")
        num_frames = self._num_frames_in_clip(frames)
        clip_copy["num_artifact_frames"] = int(
            clip.get("num_artifact_frames", num_frames)
        )
        if bool(clip.get("frames_are_key_frames", False)):
            clip_copy["frames"] = frames
            clip_copy["frames_are_key_frames"] = True
            if "key_frame_indices" in clip:
                clip_copy["key_frame_indices"] = [
                    int(idx) for idx in clip["key_frame_indices"]
                ]
            return clip_copy

        indices = self._rubrics_key_frame_indices(num_frames)
        clip_copy["frames"] = self._take_clip_frames(frames, indices)
        clip_copy["frames_are_key_frames"] = True
        clip_copy["key_frame_indices"] = [int(idx) for idx in indices]
        return clip_copy

    def _copy_train_clip_for_rollout(
        self,
        clip: dict[str, Any],
        *,
        end_t: int,
        compact_for_rubrics: bool,
    ) -> dict[str, Any]:
        if compact_for_rubrics:
            clip_copy = self._compact_clip_to_rubrics_key_frames(clip)
        else:
            clip_copy = dict(clip)
        clip_copy["end_t"] = int(end_t)
        return clip_copy

    def _prepare_rubrics_clip_for_route(
        self,
        clip: dict[str, Any],
        route: ActorShardRoute,
    ) -> dict[str, Any]:
        clip_copy = {key: value for key, value in clip.items() if key != "frames"}
        env_id = int(clip["env_id"])
        clip_copy["env_id"] = int(env_id - route.local_begin)

        frames = clip.get("frames")
        num_frames = self._num_frames_in_clip(frames)
        clip_copy["num_artifact_frames"] = int(
            clip.get("num_artifact_frames", num_frames)
        )
        if bool(clip.get("frames_are_key_frames", False)):
            clip_copy["frames"] = frames
            clip_copy["frames_are_key_frames"] = True
            if "key_frame_indices" in clip:
                clip_copy["key_frame_indices"] = [
                    int(idx) for idx in clip["key_frame_indices"]
                ]
            return clip_copy
        if bool(self.cfg.get("rubrics", {}).get("save_full_trajectory", True)):
            clip_copy["frames"] = frames
            return clip_copy

        indices = self._rubrics_key_frame_indices(num_frames)
        clip_copy["frames"] = self._take_clip_frames(frames, indices)
        clip_copy["frames_are_key_frames"] = True
        clip_copy["key_frame_indices"] = [int(idx) for idx in indices]
        return clip_copy

    def _slice_clips_for_route(
        self, clips: list[dict[str, Any]], route: ActorShardRoute
    ) -> list[dict[str, Any]]:
        routed_clips = []
        for clip in clips:
            env_id = clip.get("env_id")
            if env_id is None:
                continue
            env_id = int(env_id)
            if not (route.local_begin <= env_id < route.local_end):
                continue
            clip_copy = self._prepare_rubrics_clip_for_route(clip, route)
            routed_clips.append(clip_copy)
        return routed_clips

    def _drop_train_clips_from_trajectory(self) -> bool:
        episode_cfg = self.cfg.get("episode_video_log", {})
        if not bool(episode_cfg.get("enabled", False)):
            return True
        return not (
            bool(episode_cfg.get("save_full_trajectory", True))
            or bool(episode_cfg.get("save_key_frames", True))
        )

    def _release_high_freq_episode_clips(
        self,
        clips: list[dict[str, Any]] | None,
    ) -> int:
        if not clips:
            return 0
        released = len(clips)
        for clip in clips:
            if isinstance(clip, dict):
                clip["frames"] = None
        clips.clear()
        return released

    async def send_rubrics_payloads(
        self,
        rubrics_channel: Channel,
        *,
        stage_id: int,
        epoch_idx: int,
        n_chunk_steps: int,
        high_freq_episode_clips: list[dict[str, Any]],
        task_ids: torch.Tensor | None,
        routes: list[ActorShardRoute],
    ) -> None:
        total_clips = len(high_freq_episode_clips)
        _, clip_frame_count, clip_gib = self._summarize_high_freq_episode_clips(
            high_freq_episode_clips
        )
        log_cpu_memory(
            self.logger,
            "env.send_rubrics.start",
            env_rank=self._rank,
            stage_id=stage_id,
            epoch_idx=epoch_idx,
            clips=total_clips,
            clip_frames=clip_frame_count,
            clip_gib=round(clip_gib, 3),
            routes=len(routes),
        )
        for route in routes:
            clips = self._slice_clips_for_route(high_freq_episode_clips, route)
            payload = {
                "env_rank": self._rank,
                "actor_rank": route.actor_rank,
                "stage_id": stage_id,
                "split_idx": route.split_idx,
                "shard_id": route.shard_id,
                "epoch_idx": epoch_idx,
                "global_step": None,
                "raw_batch_size": route.split_size,
                "n_chunk_steps": n_chunk_steps,
                "task_ids": self._slice_task_ids_for_route(task_ids, route),
                "high_freq_episode_clips": clips,
                "is_completion": True,
            }
            work = rubrics_channel.put(
                payload,
                key=CommMapper.build_channel_key(
                    self._rank,
                    route.actor_rank,
                    extra=f"rubrics_payload_{route.shard_id}",
                ),
                async_op=True,
            )
            if work is not None:
                await work.async_wait()
            payload["task_ids"] = None
            payload["high_freq_episode_clips"] = []
        log_cpu_memory(
            self.logger,
            "env.send_rubrics.after_put",
            env_rank=self._rank,
            stage_id=stage_id,
            epoch_idx=epoch_idx,
            clips=total_clips,
            clip_frames=clip_frame_count,
            clip_gib=round(clip_gib, 3),
        )

    async def _run_interact_once(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel | None,
        rubrics_channel: Channel | None = None,
        *,
        cooperative_yield: bool,
    ) -> dict[str, torch.Tensor]:
        self.rollout_results: list[EmbodiedRolloutResult] = [
            EmbodiedRolloutResult(
                max_episode_length=self.cfg.env.train.max_episode_steps,
            )
            for _ in range(self.stage_num)
        ]
        env_metrics = defaultdict(list)
        use_rubrics_pipeline = (
            rubrics_channel is not None
            and actor_channel is not None
            and bool(self.cfg.algorithm.get("use_rubrics_reward", False))
        )
        drop_train_clips = (
            use_rubrics_pipeline and self._drop_train_clips_from_trajectory()
        )
        compact_train_clips_for_rubrics = drop_train_clips and not bool(
            self.cfg.get("rubrics", {}).get("save_full_trajectory", True)
        )
        log_cpu_memory(
            self.logger,
            "env.interact.start",
            env_rank=self._rank,
            rollout_epoch=self.rollout_epoch,
            stage_num=self.stage_num,
            rubrics_pipeline=use_rubrics_pipeline,
        )

        for epoch in range(self.rollout_epoch):
            epoch_reward_start = [
                len(self.rollout_results[stage_id].rewards)
                for stage_id in range(self.stage_num)
            ]
            epoch_clip_start = [
                len(self.rollout_results[stage_id].high_freq_episode_clips)
                for stage_id in range(self.stage_num)
            ]
            env_outputs = self.bootstrap_step()
            for stage_id in range(self.stage_num):
                env_output: EnvOutput = env_outputs[stage_id]
                env_batch = env_output.to_dict()
                self.send_env_batch(
                    output_channel,
                    {
                        "obs": env_batch["obs"],
                        "final_obs": env_batch["final_obs"],
                    },
                )

            for _ in range(self.n_train_chunk_steps):
                for stage_id in range(self.stage_num):
                    if cooperative_yield:
                        await asyncio.sleep(0)

                    env_output = env_outputs[stage_id]
                    curr_obs = env_output.obs
                    if env_output.intervene_actions is not None:
                        self.rollout_results[stage_id].update_last_actions(
                            env_output.intervene_actions,
                            env_output.intervene_flags,
                        )

                    rollout_result = self.recv_rollout_results(
                        input_channel, mode="train"
                    )
                    rewards = self.compute_bootstrap_rewards(
                        env_output, rollout_result.bootstrap_values
                    )
                    current_end_t = len(self.rollout_results[stage_id].rewards)
                    high_freq_episode_clips = []
                    if env_output.high_freq_episode_clips:
                        (
                            raw_clip_count,
                            raw_clip_frame_count,
                            raw_clip_gib,
                        ) = self._summarize_high_freq_episode_clips(
                            env_output.high_freq_episode_clips
                        )
                        for clip in env_output.high_freq_episode_clips:
                            clip_copy = self._copy_train_clip_for_rollout(
                                clip,
                                end_t=current_end_t,
                                compact_for_rubrics=compact_train_clips_for_rubrics,
                            )
                            high_freq_episode_clips.append(clip_copy)
                        (
                            stored_clip_count,
                            stored_clip_frame_count,
                            stored_clip_gib,
                        ) = self._summarize_high_freq_episode_clips(
                            high_freq_episode_clips
                        )
                        log_cpu_memory(
                            self.logger,
                            "env.interact.attach_train_clips",
                            env_rank=self._rank,
                            stage_id=stage_id,
                            epoch=epoch,
                            end_t=current_end_t,
                            raw_clips=raw_clip_count,
                            raw_clip_frames=raw_clip_frame_count,
                            raw_clip_gib=round(raw_clip_gib, 3),
                            stored_clips=stored_clip_count,
                            stored_clip_frames=stored_clip_frame_count,
                            stored_clip_gib=round(stored_clip_gib, 3),
                            compacted=compact_train_clips_for_rubrics,
                        )
                        self._release_high_freq_episode_clips(
                            env_output.high_freq_episode_clips
                        )
                        env_output.high_freq_episode_clips = None
                    if high_freq_episode_clips:
                        (
                            clip_count,
                            clip_frame_count,
                            clip_gib,
                        ) = self._summarize_high_freq_episode_clips(
                            high_freq_episode_clips
                        )
                        self.logger.debug(
                            "[EnvWorker] attach rubrics clips to chunk_step_result "
                            f"stage_id={stage_id} "
                            f"end_t={current_end_t} "
                            f"count={clip_count} "
                            f"frames={clip_frame_count} "
                            f"frame_gib={clip_gib:.3f} "
                            f"env_ids={[int(clip.get('env_id', -1)) for clip in high_freq_episode_clips]}"
                        )
                    chunk_step_result = ChunkStepResult(
                        actions=rollout_result.forward_inputs.get("action", None),
                        prev_logprobs=rollout_result.prev_logprobs
                        if self.collect_prev_infos
                        else None,
                        prev_values=rollout_result.prev_values
                        if self.collect_prev_infos
                        else None,
                        forward_inputs=rollout_result.forward_inputs,
                        versions=rollout_result.versions,
                        dones=env_output.dones,
                        truncations=env_output.truncations,
                        terminations=env_output.terminations,
                        episode_ends=env_output.episode_ends,
                        rewards=rewards,
                        high_freq_episode_clips=high_freq_episode_clips,
                    )
                    self.rollout_results[stage_id].append_step_result(chunk_step_result)
                    if rollout_result.save_flags is not None:
                        self.rollout_results[stage_id].mark_last_step_with_flags(
                            rollout_result.save_flags
                        )

                    env_output, env_info = self.env_interact_step(
                        rollout_result.actions, stage_id
                    )
                    env_batch = env_output.to_dict()
                    self.send_env_batch(
                        output_channel,
                        {
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                    )
                    if self.collect_transitions:
                        next_obs = (
                            env_output.final_obs
                            if env_output.dones.any() and self.cfg.env.train.auto_reset
                            else env_output.obs
                        )
                        self.rollout_results[stage_id].append_transitions(
                            curr_obs, next_obs
                        )

                    env_outputs[stage_id] = env_output
                    self.record_env_metrics(env_metrics, env_info, epoch)

            for stage_id in range(self.stage_num):
                env_output = env_outputs[stage_id]
                if env_output.intervene_actions is not None:
                    self.rollout_results[stage_id].update_last_actions(
                        env_output.intervene_actions,
                        env_output.intervene_flags,
                    )

                rollout_result = self.recv_rollout_results(input_channel, mode="train")
                rewards = self.compute_bootstrap_rewards(
                    env_output, rollout_result.bootstrap_values
                )
                current_end_t = len(self.rollout_results[stage_id].rewards)
                high_freq_episode_clips = []
                if env_output.high_freq_episode_clips:
                    (
                        raw_clip_count,
                        raw_clip_frame_count,
                        raw_clip_gib,
                    ) = self._summarize_high_freq_episode_clips(
                        env_output.high_freq_episode_clips
                    )
                    for clip in env_output.high_freq_episode_clips:
                        clip_copy = self._copy_train_clip_for_rollout(
                            clip,
                            end_t=current_end_t,
                            compact_for_rubrics=compact_train_clips_for_rubrics,
                        )
                        high_freq_episode_clips.append(clip_copy)
                    (
                        stored_clip_count,
                        stored_clip_frame_count,
                        stored_clip_gib,
                    ) = self._summarize_high_freq_episode_clips(
                        high_freq_episode_clips
                    )
                    log_cpu_memory(
                        self.logger,
                        "env.interact.attach_train_clips",
                        env_rank=self._rank,
                        stage_id=stage_id,
                        epoch=epoch,
                        end_t=current_end_t,
                        raw_clips=raw_clip_count,
                        raw_clip_frames=raw_clip_frame_count,
                        raw_clip_gib=round(raw_clip_gib, 3),
                        stored_clips=stored_clip_count,
                        stored_clip_frames=stored_clip_frame_count,
                        stored_clip_gib=round(stored_clip_gib, 3),
                        compacted=compact_train_clips_for_rubrics,
                    )
                    self._release_high_freq_episode_clips(
                        env_output.high_freq_episode_clips
                    )
                    env_output.high_freq_episode_clips = None
                if high_freq_episode_clips:
                    (
                        clip_count,
                        clip_frame_count,
                        clip_gib,
                    ) = self._summarize_high_freq_episode_clips(
                        high_freq_episode_clips
                    )
                    self.logger.debug(
                        "[EnvWorker] attach final rubrics clips to chunk_step_result "
                        f"stage_id={stage_id} "
                        f"end_t={current_end_t} "
                        f"count={clip_count} "
                        f"frames={clip_frame_count} "
                        f"frame_gib={clip_gib:.3f} "
                        f"env_ids={[int(clip.get('env_id', -1)) for clip in high_freq_episode_clips]}"
                    )
                chunk_step_result = ChunkStepResult(
                    prev_values=rollout_result.prev_values
                    if self.collect_prev_infos
                    else None,
                    dones=env_output.dones,
                    truncations=env_output.truncations,
                    terminations=env_output.terminations,
                    episode_ends=env_output.episode_ends,
                    rewards=rewards,
                    high_freq_episode_clips=high_freq_episode_clips,
                )
                self.rollout_results[stage_id].append_step_result(chunk_step_result)

            self.store_last_obs_and_intervened_info(env_outputs)
            if use_rubrics_pipeline:
                for stage_id in range(self.stage_num):
                    result = self.rollout_results[stage_id]
                    n_chunk_steps = len(result.rewards) - epoch_reward_start[stage_id]
                    epoch_clips = result.high_freq_episode_clips[
                        epoch_clip_start[stage_id] :
                    ]
                    env = self.env_list[stage_id]
                    task_ids = (
                        torch.tensor(env.task_ids, dtype=torch.int32)
                        if hasattr(env, "task_ids")
                        else result.task_ids
                    )
                    await self.send_rubrics_payloads(
                        rubrics_channel,
                        stage_id=stage_id,
                        epoch_idx=epoch,
                        n_chunk_steps=n_chunk_steps,
                        high_freq_episode_clips=epoch_clips,
                        task_ids=task_ids,
                        routes=self._actor_routes_for_stage(stage_id),
                    )
                    if drop_train_clips:
                        (
                            _clip_count,
                            release_frame_count,
                            release_gib,
                        ) = self._summarize_high_freq_episode_clips(
                            result.high_freq_episode_clips
                        )
                        released_clips = self._release_high_freq_episode_clips(
                            result.high_freq_episode_clips
                        )
                        if stage_id < len(env_outputs):
                            self._release_high_freq_episode_clips(
                                env_outputs[stage_id].high_freq_episode_clips
                            )
                            env_outputs[stage_id].high_freq_episode_clips = None
                        epoch_clips.clear()
                        trimmed = trim_cpu_memory()
                        log_cpu_memory(
                            self.logger,
                            "env.interact.after_epoch_clip_clear",
                            env_rank=self._rank,
                            stage_id=stage_id,
                            epoch=epoch,
                            released_clips=released_clips,
                            released_clip_frames=release_frame_count,
                            released_clip_gib=round(release_gib, 3),
                            remaining_clips=len(result.high_freq_episode_clips),
                            trimmed=trimmed,
                        )
            self.finish_rollout()
            log_cpu_memory(
                self.logger,
                "env.interact.after_epoch",
                env_rank=self._rank,
                epoch=epoch,
                rollout_result_steps=[
                    len(result.rewards) for result in self.rollout_results
                ],
                rollout_result_clips=[
                    len(result.high_freq_episode_clips)
                    for result in self.rollout_results
                ],
            )

        if actor_channel is not None:
            for stage_id in range(self.stage_num):
                # fill task_ids from env into rollout_result before sending
                env = self.env_list[stage_id]
                if hasattr(env, "task_ids"):
                    self.rollout_results[stage_id].task_ids = torch.tensor(
                        env.task_ids, dtype=torch.int32
                    )
                if drop_train_clips:
                    dropped_clips = len(
                        self.rollout_results[stage_id].high_freq_episode_clips
                    )
                    self.rollout_results[stage_id].high_freq_episode_clips = []
                    log_cpu_memory(
                        self.logger,
                        "env.interact.drop_train_clips",
                        env_rank=self._rank,
                        stage_id=stage_id,
                        dropped_clips=dropped_clips,
                    )
                routes = (
                    self._actor_routes_for_stage(stage_id)
                    if use_rubrics_pipeline
                    else None
                )
                await self.send_rollout_trajectories(
                    self.rollout_results[stage_id],
                    actor_channel,
                    stage_id=stage_id,
                    routes=routes,
                )
                self.rollout_results[stage_id] = EmbodiedRolloutResult(
                    max_episode_length=self.cfg.env.train.max_episode_steps,
                )
            self.rollout_results = []
            gc.collect()
            trimmed = trim_cpu_memory()
            log_cpu_memory(
                self.logger,
                "env.interact.after_rollout_clear",
                env_rank=self._rank,
                trimmed=trimmed,
            )

        for key, value in env_metrics.items():
            env_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return env_metrics

    @Worker.timer("interact")
    async def interact(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel | None = None,
        rubrics_channel: Channel | None = None,
    ):
        with self.crash_context(
            "interact",
            train_num_envs_per_stage=self.train_num_envs_per_stage,
            stage_num=self.stage_num,
        ):
            env_metrics = await self._run_interact_once(
                input_channel,
                output_channel,
                actor_channel,
                rubrics_channel,
                cooperative_yield=False,
            )

        for env in self.env_list:
            if self.enable_offload and hasattr(env, "offload"):
                env.offload()

        return env_metrics

    def evaluate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        eval_step: int | str | None = None,
    ):
        eval_metrics = defaultdict(list)
        if self.behavior_recorder is not None:
            self.behavior_recorder.set_eval_step(eval_step)
            self.behavior_recorder.reset()

        for eval_rollout_epoch in range(self.cfg.algorithm.eval_rollout_epoch):
            with self.crash_context(
                "evaluate",
                eval_rollout_epoch=eval_rollout_epoch,
                n_eval_chunk_steps=self.n_eval_chunk_steps,
            ):
                if not self.cfg.env.eval.auto_reset or eval_rollout_epoch == 0:
                    for stage_id in range(self.stage_num):
                        with self.crash_context(
                            "evaluate_reset",
                            eval_rollout_epoch=eval_rollout_epoch,
                            stage_id=stage_id,
                        ):
                            self.eval_env_list[stage_id].is_start = True
                            extracted_obs, infos = self.eval_env_list[stage_id].reset()
                            if self.behavior_recorder is not None:
                                self.behavior_recorder.reset_episode_buffers(
                                    stage_id=stage_id
                                )
                            env_output = EnvOutput(
                                obs=extracted_obs,
                                final_obs=infos["final_observation"]
                                if "final_observation" in infos
                                else None,
                            )
                            env_batch = env_output.to_dict()
                            self.send_env_batch(
                                output_channel,
                                {
                                    "obs": env_batch["obs"],
                                    "final_obs": env_batch["final_obs"],
                                },
                                mode="eval",
                            )

                for eval_step in range(self.n_eval_chunk_steps):
                    for stage_id in range(self.stage_num):
                        with self.crash_context(
                            "evaluate_step",
                            eval_rollout_epoch=eval_rollout_epoch,
                            eval_step=eval_step,
                            stage_id=stage_id,
                        ):
                            action_payload = self.recv_chunk_actions(
                                input_channel, mode="eval"
                            )
                            action_meta = None
                            raw_chunk_actions = action_payload
                            if isinstance(action_payload, dict):
                                raw_chunk_actions = action_payload["actions"]
                                action_meta = {
                                    key: value
                                    for key, value in action_payload.items()
                                    if key != "actions"
                                }
                            env_output, env_info = self.env_evaluate_step(
                                raw_chunk_actions, stage_id, action_meta=action_meta
                            )
                            if env_output.high_freq_episode_clips:
                                if self._episode_video_log_enabled():
                                    self._save_eval_episode_artifacts(
                                        env_output.high_freq_episode_clips,
                                        env=self.eval_env_list[stage_id],
                                    )
                                else:
                                    self._release_high_freq_episode_clips(
                                        env_output.high_freq_episode_clips
                                    )
                                env_output.high_freq_episode_clips = None

                            for key, value in env_info.items():
                                eval_metrics[key].append(value)

                            if self.cfg.env.eval.auto_reset:
                                if (
                                    eval_rollout_epoch
                                    == self.cfg.algorithm.eval_rollout_epoch - 1
                                    and eval_step == self.n_eval_chunk_steps - 1
                                ):
                                    continue
                            else:
                                if eval_step == self.n_eval_chunk_steps - 1:
                                    continue
                            env_batch = env_output.to_dict()
                            self.send_env_batch(
                                output_channel,
                                {
                                    "obs": env_batch["obs"],
                                    "final_obs": env_batch["final_obs"],
                                },
                                mode="eval",
                            )

                self.finish_rollout(mode="eval")
        for stage_id in range(self.stage_num):
            if self.cfg.env.eval.get("enable_offload", False) and hasattr(
                self.eval_env_list[stage_id], "offload"
            ):
                self.eval_env_list[stage_id].offload()

        for key, value in list(eval_metrics.items()):
            eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        if self.behavior_recorder is not None:
            eval_metrics["__behavior_summary__"] = self.behavior_recorder.summary()

        return eval_metrics

    def get_actor_split_num(self):
        send_num = self._component_placement.get_world_size("env") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(recv_num, send_num)
        return split_num
