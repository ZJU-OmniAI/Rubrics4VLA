"""
RubricsRewardProcessor: post-processes rollout_batch after env collection,
scores completed episodes via VLM, and overwrites their rewards.
"""

import asyncio
import json
import logging
import os
import time
from typing import Optional

import imageio
import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image

from rlinf.algorithms.rewards.rubrics.batch_file_client import (
    BatchFileClient,
    BatchFileRequest,
)
from rlinf.algorithms.rewards.rubrics.vlm_scorer import (
    VLMScorer,
    body_for_openai_sdk,
)
from rlinf.utils.episode_artifacts import (
    EpisodeArtifactBuilder,
    EpisodeArtifactWriter,
)

logger = logging.getLogger(__name__)

# Import evolver lazily to avoid circular deps and keep the existing path clean
def _make_evolver(evolving_cfg, scorer, rubric_config):
    from rlinf.algorithms.rewards.rubrics.evolver import RubricsEvolver
    return RubricsEvolver(evolving_cfg, scorer, rubric_config)


def _with_rank_suffix(filename: str, rank: Optional[int]) -> str:
    if rank is None:
        return filename
    stem, ext = os.path.splitext(filename)
    return f"{stem}_rank{rank}{ext}"


_MISSING = object()


def _cfg_get(cfg, *keys, default=None):
    value = cfg
    for key in keys:
        if value is None:
            return default
        found = _MISSING
        if isinstance(value, dict):
            found = value.get(key, _MISSING)
        elif hasattr(value, "get"):
            try:
                found = value.get(key, _MISSING)
            except Exception:
                found = _MISSING
        if found is _MISSING:
            found = getattr(value, key, _MISSING)
        if found is _MISSING:
            return default
        value = found
    return value


async def _maybe_async(value):
    if hasattr(value, "__await__"):
        return await value
    return value


async def _wait_channel_work(work):
    if hasattr(work, "async_wait"):
        return await work.async_wait()
    return await _maybe_async(work)


class ActorLocalBatchRateLimiter:
    """Fixed-window async limiter shared by all score tasks in one actor."""

    def __init__(self, batch_size: int, interval_seconds: float):
        self.batch_size = max(0, int(batch_size))
        self.interval_seconds = max(0.0, float(interval_seconds))
        self._lock = asyncio.Lock()
        self._window_start = 0.0
        self._used_in_window = 0

    @property
    def enabled(self) -> bool:
        return self.batch_size > 0 and self.interval_seconds > 0.0

    async def acquire(self) -> float:
        if not self.enabled:
            return 0.0

        waited = 0.0
        while True:
            async with self._lock:
                now = time.monotonic()
                if (
                    self._window_start <= 0.0
                    or now - self._window_start >= self.interval_seconds
                ):
                    self._window_start = now
                    self._used_in_window = 0

                if self._used_in_window < self.batch_size:
                    self._used_in_window += 1
                    return waited

                sleep_for = self.interval_seconds - (now - self._window_start)
                sleep_for = max(sleep_for, 0.0)

            await asyncio.sleep(sleep_for)
            waited += sleep_for


class RubricsRewardProcessor:
    """
    Called in actor after _process_received_rollout_batch and before compute_advantages.

    Identifies completed episodes, extracts key frames, calls VLMScorer asynchronously,
    and overwrites rewards[end_t, env_id, -1] with the fused rubric reward.
    """

    def __init__(
        self,
        cfg: DictConfig,
        scorer: VLMScorer,
        actor_rank: int = 0,
        actor_world_size: int = 1,
    ):
        self.cfg = cfg
        self.scorer = scorer
        self.actor_rank = actor_rank
        self.actor_world_size = actor_world_size
        self.is_primary_rank = actor_rank == 0
        self.task_suite_name = _cfg_get(cfg, "env", "train", "task_suite_name")
        self.direct_vlm = bool(cfg.rubrics.get("direct_vlm", False))
        required = [] if self.direct_vlm else cfg.rubrics.get("required_task_keys", [])
        for task_key in required:
            if scorer.get_rubric_config(task_key=task_key) is None:
                raise ValueError(
                    f"Missing required paper rubric {task_key!r}. Generate it from "
                    "initial rollouts with scripts/vlm_eval/generate_evolved_rubrics.py "
                    "and place the JSON in rubrics.rubrics_dir."
                )
        if self.direct_vlm:
            if cfg.rubrics.get("evolving", {}).get("enabled", False):
                raise ValueError("C.1 direct scoring requires rubrics.evolving.enabled=false")
            if cfg.rubrics.get("api_mode", "openai") != "openai":
                raise ValueError("C.1 direct scoring uses online OpenAI-compatible transport")
        self.frame_fraction = cfg.rubrics.get("frame_fraction")
        if self.frame_fraction is not None and not 0 < self.frame_fraction <= 1:
            raise ValueError("rubrics.frame_fraction must be in (0, 1]")
        self.frame_interval = cfg.rubrics.get("frame_interval", 10)
        self.max_frames = cfg.rubrics.get("max_frames", 16)
        self.save_log = cfg.rubrics.get("save_log", False)
        # Use runner log path as base so rubrics logs co-locate with tensorboard/video
        runner_log_path = cfg.runner.logger.get("log_path", "logs")
        default_log_dir = os.path.join(runner_log_path, "rubrics")
        self.log_dir = cfg.rubrics.get("log_dir", default_log_dir)
        if not os.path.isabs(self.log_dir):
            self.log_dir = os.path.join(runner_log_path, self.log_dir)
        self.save_every_n_steps = cfg.rubrics.get("save_every_n_steps", 10)
        self.save_full_trajectory = cfg.rubrics.get("save_full_trajectory", True)
        self.scoring_batch_size = int(cfg.rubrics.get("scoring_batch_size", 0) or 0)
        self.scoring_batch_interval_seconds = float(
            cfg.rubrics.get("scoring_batch_interval_seconds", 0.0) or 0.0
        )
        self.scoring_rate_limit_scope = str(
            cfg.rubrics.get("scoring_rate_limit_scope", "actor")
        )
        self.pipeline_save_log_on_score_complete = bool(
            cfg.rubrics.get("pipeline_save_log_on_score_complete", False)
        )
        self.pipeline_ordered_scores_jsonl = bool(
            cfg.rubrics.get("pipeline_ordered_scores_jsonl", True)
        )
        self._scoring_limiter = ActorLocalBatchRateLimiter(
            batch_size=self.scoring_batch_size,
            interval_seconds=self.scoring_batch_interval_seconds,
        )
        self._global_ep_counter = 0  # monotone episode index for naming

        # task_suite is set lazily via LiberoEnv (available if imported)
        self._task_suite = None

        # Evolvers: dict[stable_lookup_key -> RubricsEvolver]
        # Populated when rubrics.evolving.enabled=true and evolved-format configs are loaded.
        self.evolvers: dict = {}
        _evolving_cfg = cfg.rubrics.get("evolving", {})
        if _evolving_cfg.get("enabled", False):
            _snapshot_dir = _evolving_cfg.get("snapshot_dir", None)
            _log_snapshot_dir = _evolving_cfg.get("log_snapshot_dir", None)
            _save_snapshots_to_log = _evolving_cfg.get("save_snapshots_to_log", True)
            if _save_snapshots_to_log and not _log_snapshot_dir:
                _log_snapshot_dir = os.path.join(
                    self._rubrics_log_root(), "evolved_rubrics"
                )
            if _snapshot_dir or _log_snapshot_dir:
                _evolving_cfg = dict(_evolving_cfg)
                if _snapshot_dir:
                    _evolving_cfg["snapshot_dir"] = _snapshot_dir
                if _log_snapshot_dir:
                    _evolving_cfg["log_snapshot_dir"] = _log_snapshot_dir
            # Iterate by stable task key when available.  Description-based
            # indexes collapse distinct MetaWorld tasks that share wording
            # (for example push and push-back), which would otherwise leave
            # one task without its own evolver.
            _rubric_configs = getattr(scorer, "rubric_configs_by_key", None)
            if not isinstance(_rubric_configs, dict) or not _rubric_configs:
                _rubric_configs = getattr(scorer, "rubric_configs", {})
            if not isinstance(_rubric_configs, dict):
                _rubric_configs = {}
            for _task_desc, _rc in _rubric_configs.items():
                if VLMScorer.is_evolved_format(_rc):
                    _lookup_key = self._canonical_task_key(
                        _rc.get("task_key")
                    ) or _task_desc
                    self.evolvers[_lookup_key] = _make_evolver(
                        _evolving_cfg, scorer, _rc
                    )
            if self.evolvers:
                logger.info(
                    f"[Rubrics] Evolver enabled for {len(self.evolvers)} task(s): "
                    f"{list(self.evolvers)}"
                )
            else:
                logger.warning(
                    "[Rubrics] evolving.enabled=true but no evolved-format rubric configs "
                    "loaded; evolver inactive. Load evolved JSON files via rubrics_dir."
                )

    def _rubrics_log_root(self) -> str:
        return os.path.join(self.log_dir, "rubrics_log")

    def should_save_logs(self, global_step: int) -> bool:
        return bool(
            self.save_log
            and self.save_every_n_steps > 0
            and global_step % self.save_every_n_steps == 0
        )

    def _rate_limit_enabled(self) -> bool:
        return (
            self.scoring_rate_limit_scope == "actor"
            and self._scoring_limiter.enabled
        )

    async def _acquire_scoring_token(self, ep: dict) -> None:
        if not self._rate_limit_enabled():
            return
        waited = await self._scoring_limiter.acquire()
        logger.debug(
            "[Rubrics] scoring token acquired "
            f"actor_rank={self.actor_rank} "
            f"batch_size={self.scoring_batch_size} "
            f"interval={self.scoring_batch_interval_seconds} "
            f"wait_seconds={waited:.3f} "
            f"epoch_idx={ep.get('epoch_idx')} "
            f"shard_id={ep.get('shard_id')} "
            f"local_env_id={ep.get('local_env_id', ep.get('env_id'))}"
        )

    def _should_sync_evolvers(self) -> bool:
        return (
            self.actor_world_size > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )

    @staticmethod
    def _scope_evolver_metrics(lookup_key: str, metrics: dict) -> dict:
        scoped: dict = {}
        prefix = f"rubrics/by_task/{lookup_key}/"
        for name, value in metrics.items():
            suffix = name[len("rubrics/"):] if name.startswith("rubrics/") else name
            scoped[f"{prefix}{suffix}"] = value
        return scoped

    async def _sync_evolver_states(self) -> dict:
        """Broadcast rank0 evolver states to all actor ranks."""
        synced_metrics: dict = {}
        if not self.evolvers:
            return synced_metrics
        synced_metrics["rubrics/evolver_task_count"] = float(len(self.evolvers))

        for lookup_key in sorted(self.evolvers):
            evolver = self.evolvers[lookup_key]
            payload = [None]
            if self.is_primary_rank:
                await evolver.get_current_rubric_config()
                payload[0] = evolver.state_dict()

            if self._should_sync_evolvers():
                torch.distributed.broadcast_object_list(payload, src=0)

            state = payload[0]
            if state is not None and not self.is_primary_rank:
                evolver.load_state_dict(state)

            metrics = evolver.get_metrics()
            synced_metrics.update(metrics)
            synced_metrics.update(self._scope_evolver_metrics(lookup_key, metrics))

        return synced_metrics

    def _get_task_suite(self):
        if not self.task_suite_name:
            return None
        if self._task_suite is None:
            try:
                try:
                    from liberoplus.liberoplus.benchmark import get_benchmark_dict
                except ImportError:
                    from libero.libero.benchmark import get_benchmark_dict
                benchmarks = get_benchmark_dict()
                suite_name = self.task_suite_name
                self._task_suite = benchmarks[suite_name]()
            except Exception as e:
                logger.warning(f"Could not load task suite '{self.task_suite_name}': {e}")
        return self._task_suite

    def _get_task_description(self, task_id: Optional[int]) -> Optional[str]:
        if task_id is None:
            return None
        suite = self._get_task_suite()
        if suite is None:
            return None
        try:
            return suite.get_task(task_id).language
        except Exception:
            return None

    def _legacy_task_description(self, ep: dict) -> Optional[str]:
        return ep.get("task_description") or self._get_task_description(
            ep.get("task_id")
        )

    @staticmethod
    def _canonical_task_key(task_key: Optional[str]) -> Optional[str]:
        if task_key is None:
            return None
        value = str(task_key).strip().replace("-", "_")
        return value or None

    def _stable_episode_task_key(self, ep: dict) -> Optional[str]:
        task_key = self._canonical_task_key(ep.get("task_key"))
        if task_key:
            return task_key

        suite_name = self._canonical_task_key(self.task_suite_name)
        if not suite_name or not suite_name.startswith("libero"):
            return None

        task_id = ep.get("task_id")
        if task_id is None:
            return None
        try:
            task_id = int(task_id)
        except (TypeError, ValueError):
            return None
        return f"{suite_name}_task_{task_id}"

    def _episode_lookup_key(self, ep: dict) -> Optional[str]:
        return self._stable_episode_task_key(ep) or self._legacy_task_description(ep)

    def _get_rubric_config_for_episode(
        self, ep: dict, legacy_task_desc: Optional[str]
    ) -> Optional[dict]:
        task_key = ep.get("task_key")
        by_key = getattr(self.scorer, "rubric_configs_by_key", None)
        if task_key and isinstance(by_key, dict):
            rubric_config = by_key.get(task_key)
            if rubric_config is not None:
                return rubric_config
        if legacy_task_desc:
            by_desc = getattr(self.scorer, "rubric_configs", {})
            if isinstance(by_desc, dict):
                return by_desc.get(legacy_task_desc)
        return None

    def build_episodes_from_clips(
        self,
        clips_or_payload,
        *,
        task_ids=None,
        epoch_idx: Optional[int] = None,
        n_chunk_steps: Optional[int] = None,
        shard_id: Optional[int] = None,
        env_rank: Optional[int] = None,
        stage_id: Optional[int] = None,
        split_idx: Optional[int] = None,
        validate_epoch: bool = False,
    ) -> list[dict]:
        """Convert env-side high-frequency clips into rubrics episode records."""
        if isinstance(clips_or_payload, dict):
            payload = clips_or_payload
            high_freq_episode_clips = payload.get("high_freq_episode_clips") or []
            task_ids = payload.get("task_ids", task_ids)
            epoch_idx = payload.get("epoch_idx", epoch_idx)
            n_chunk_steps = payload.get("n_chunk_steps", n_chunk_steps)
            shard_id = payload.get("shard_id", shard_id)
            env_rank = payload.get("env_rank", env_rank)
            stage_id = payload.get("stage_id", stage_id)
            split_idx = payload.get("split_idx", split_idx)
        else:
            high_freq_episode_clips = clips_or_payload or []

        episodes = []
        for clip in high_freq_episode_clips:
            env_id = int(clip["env_id"])
            end_t = int(clip["end_t"])
            raw_end_t = end_t

            episode_epoch_idx = epoch_idx
            if n_chunk_steps is not None:
                inferred_epoch_idx = raw_end_t // int(n_chunk_steps)
                if validate_epoch:
                    if episode_epoch_idx is None:
                        episode_epoch_idx = inferred_epoch_idx
                    elif int(episode_epoch_idx) != inferred_epoch_idx:
                        raise ValueError(
                            "Rubrics payload epoch mismatch: "
                            f"raw_end_t={raw_end_t}, n_chunk_steps={n_chunk_steps}, "
                            f"payload_epoch_idx={episode_epoch_idx}, "
                            f"inferred_epoch_idx={inferred_epoch_idx}, "
                            f"shard_id={shard_id}."
                        )

            task_id = clip.get("task_id")
            if task_id is None and task_ids is not None and env_id < len(task_ids):
                task_id = int(task_ids[env_id])
            frames = clip.get("frames")
            num_frames = self._num_frames_in_clip(frames)
            if bool(clip.get("frames_are_key_frames", False)):
                all_frames = []
                key_frames = self._extract_all_frames_from_clip(frames)
            elif self.save_full_trajectory:
                all_frames = self._extract_all_frames_from_clip(frames)
                key_frames = self._extract_key_frames_from_clip(
                    frames,
                    all_frames=all_frames,
                )
            else:
                all_frames = []
                key_frames = self._extract_key_frames_from_clip(frames)
            num_artifact_frames = int(clip.get("num_artifact_frames", num_frames))
            success = float(clip.get("success", 0.0))
            success_once = bool(clip.get("success_once", bool(success)))
            success_at_end = bool(clip.get("success_at_end", bool(success)))
            episodes.append(
                {
                    "env_id": env_id,
                    "local_env_id": env_id,
                    "raw_end_t": raw_end_t,
                    "epoch_idx": epoch_idx,
                    "n_chunk_steps": n_chunk_steps,
                    "shard_id": shard_id,
                    "env_rank": env_rank,
                    "stage_id": stage_id,
                    "split_idx": split_idx,
                    "start_t": None,
                    "end_t": end_t,
                    "fps": int(clip.get("fps", self.cfg.rubrics.get("video_fps", 4))),
                    "success": float(success_once),
                    "success_once": success_once,
                    "success_at_end": success_at_end,
                    "task_key": clip.get("task_key"),
                    "task_id": task_id,
                    "task_description": clip.get("task_description"),
                    "all_frames": all_frames,
                    "key_frames": key_frames,
                    "frame_source": clip.get("frame_source"),
                    "resolution": clip.get("resolution"),
                    "frame_stride": clip.get("frame_stride"),
                    "num_artifact_frames": num_artifact_frames,
                    "artifact_native_resolution": bool(
                        clip.get("artifact_native_resolution", False)
                    ),
                    "artifact_frame_source": clip.get("artifact_frame_source"),
                    "artifact_source_resolution": clip.get(
                        "artifact_source_resolution"
                    ),
                }
            )
        return episodes

    @staticmethod
    def _empty_scored_result() -> dict:
        return {
            "rubric_rewards": [],
            "fallback_flags": [],
            "scores_list": [],
            "triggered_list": [],
            "fallback_reasons": [],
            "arm_summaries": [],
        }

    async def score_episodes(
        self,
        episodes: list,
        *,
        batch_limiter_channel=None,
        batch_group_meta: Optional[dict] = None,
    ) -> dict:
        """Score rubrics episodes without mutating rollout batch or evolver state."""
        if not episodes:
            return self._empty_scored_result()
        if getattr(self.scorer, "api_mode", "openai") == "openai_batch_file":
            (
                rubric_rewards,
                fallback_flags,
                scores_list,
                triggered_list,
                fallback_reasons,
                arm_summaries,
            ) = await self._score_all_episodes_batch_file(
                episodes,
                batch_limiter_channel=batch_limiter_channel,
                batch_group_meta=batch_group_meta,
            )
            return {
                "rubric_rewards": rubric_rewards,
                "fallback_flags": fallback_flags,
                "scores_list": scores_list,
                "triggered_list": triggered_list,
                "fallback_reasons": fallback_reasons,
                "arm_summaries": arm_summaries,
            }
        if getattr(self.scorer, "api_mode", "openai") == "openai_batch_chat":
            (
                rubric_rewards,
                fallback_flags,
                scores_list,
                triggered_list,
                fallback_reasons,
                arm_summaries,
            ) = await self._score_all_episodes_batch_chat(episodes)
            return {
                "rubric_rewards": rubric_rewards,
                "fallback_flags": fallback_flags,
                "scores_list": scores_list,
                "triggered_list": triggered_list,
                "fallback_reasons": fallback_reasons,
                "arm_summaries": arm_summaries,
            }
        if self._rate_limit_enabled():
            estimated_batches = (
                len(episodes) + self.scoring_batch_size - 1
            ) // self.scoring_batch_size
            logger.info(
                "[Rubrics] scoring rate limit "
                f"actor_rank={self.actor_rank} episodes={len(episodes)} "
                f"batch_size={self.scoring_batch_size} "
                f"interval={self.scoring_batch_interval_seconds} "
                f"estimated_batches={estimated_batches} "
                f"scope={self.scoring_rate_limit_scope}"
            )
        (
            rubric_rewards,
            fallback_flags,
            scores_list,
            triggered_list,
            fallback_reasons,
            arm_summaries,
        ) = await self._score_all_episodes(episodes)
        return {
            "rubric_rewards": rubric_rewards,
            "fallback_flags": fallback_flags,
            "scores_list": scores_list,
            "triggered_list": triggered_list,
            "fallback_reasons": fallback_reasons,
            "arm_summaries": arm_summaries,
        }

    def _batch_file_cfg(self, key: str, default=None):
        batch_cfg = self.cfg.rubrics.get("batch_file", {})
        if isinstance(batch_cfg, dict):
            return batch_cfg.get(key, default)
        if hasattr(batch_cfg, "get"):
            try:
                return batch_cfg.get(key, default)
            except Exception:
                pass
        return getattr(batch_cfg, key, default)

    def _batch_chat_cfg(self, key: str, default=None):
        batch_cfg = self.cfg.rubrics.get("batch_chat", {})
        if isinstance(batch_cfg, dict):
            return batch_cfg.get(key, default)
        if hasattr(batch_cfg, "get"):
            try:
                return batch_cfg.get(key, default)
            except Exception:
                pass
        return getattr(batch_cfg, key, default)

    def _batch_file_artifact_dir(
        self,
        batch_group_meta: Optional[dict],
        request_count: int,
    ) -> Optional[str]:
        if not bool(self._batch_file_cfg("save_jsonl_artifacts", False)):
            return None

        runner_log_path = self.cfg.runner.logger.get("log_path", "logs")
        root = self._batch_file_cfg(
            "artifact_dir",
            os.path.join(runner_log_path, "rubrics", "batch_file"),
        )
        if not os.path.isabs(root):
            root = os.path.join(runner_log_path, root)

        meta = batch_group_meta or {}
        step = int(meta.get("global_step", 0))
        actor_rank = int(meta.get("actor_rank", self.actor_rank))
        epoch_idx = meta.get("epoch_idx", "unknown")
        group_name = (
            f"actor{actor_rank}_epoch{epoch_idx}_n{int(request_count)}"
        )
        return os.path.join(root, f"step{step:06d}", group_name)

    def _batch_custom_id(self, ep: dict, index: int, batch_group_meta: Optional[dict]):
        meta = batch_group_meta or {}
        global_step = meta.get("global_step", 0)
        epoch_idx = ep.get("epoch_idx", meta.get("epoch_idx", -1))
        return (
            f"step{global_step}_actor{self.actor_rank}_epoch{epoch_idx}"
            f"_sh{ep.get('shard_id', -1)}"
            f"_env{ep.get('local_env_id', ep.get('env_id', -1))}"
            f"_t{ep.get('raw_end_t', ep.get('end_t', -1))}"
            f"_i{index}"
        )

    async def _prepare_episode_scoring_context(
        self, ep: dict
    ) -> tuple[Optional[dict], Optional[str]]:
        legacy_task_desc = self._legacy_task_description(ep)
        lookup_key = self._episode_lookup_key(ep)

        evolver = self.evolvers.get(lookup_key) if lookup_key else None
        weights = evolver.get_current_weights() if evolver is not None else None
        ep["rubrics_lookup_key"] = lookup_key
        ep["rubrics_phase"] = (
            evolver.get_current_phase() if evolver is not None else None
        )
        ep["rubrics_phase_weights"] = weights

        if evolver is not None:
            rubric_config = await evolver.get_current_rubric_config()
        else:
            rubric_config = self._get_rubric_config_for_episode(ep, legacy_task_desc)

        prompt_task = legacy_task_desc or (rubric_config or {}).get("task")
        if rubric_config is None or not ep["key_frames"] or not prompt_task:
            fallback_reason = (
                "missing_rubric_config_or_prompt_or_frames "
                f"task_key={ep.get('task_key')} "
                f"task_id={ep.get('task_id')} "
                f"task_description={legacy_task_desc!r}"
            )
            return None, fallback_reason

        return {
            "ep": ep,
            "rubric_config": rubric_config,
            "prompt_task": prompt_task,
            "weights": weights,
            "is_evolved": VLMScorer.is_evolved_format(rubric_config),
        }, None

    def _fallback_episode_result(
        self,
        ep: dict,
        fallback_reason: str,
        arm_summary: Optional[str] = None,
    ) -> tuple[float, bool, Optional[dict], Optional[dict], str, Optional[str]]:
        logger.warning(fallback_reason)
        return ep["success"], True, None, None, fallback_reason, arm_summary

    def _result_lists_from_episode_results(
        self,
        results: list[
            Optional[
                tuple[
                    float,
                    bool,
                    Optional[dict],
                    Optional[dict],
                    str,
                    Optional[str],
                ]
            ]
        ],
    ) -> tuple[list[float], list[bool], list, list, list[str], list[Optional[str]]]:
        missing = [idx for idx, result in enumerate(results) if result is None]
        if missing:
            raise RuntimeError(f"Missing rubrics scoring results at indices {missing}")
        normalized = results
        return (
            [r for r, _, _, _, _, _ in normalized],
            [f for _, f, _, _, _, _ in normalized],
            [s for _, _, s, _, _, _ in normalized],
            [t for _, _, _, t, _, _ in normalized],
            [reason for _, _, _, _, reason, _ in normalized],
            [summary for _, _, _, _, _, summary in normalized],
        )

    def _score_batch_response(
        self,
        context: dict,
        response_body: dict,
        mode_label: str = "batch_file",
    ) -> tuple[float, bool, Optional[dict], Optional[dict], str, Optional[str]]:
        ep = context["ep"]
        rubric_config = context["rubric_config"]
        raw, reason = self.scorer.openai_response_to_text(response_body)
        if raw is None:
            return self._fallback_episode_result(
                ep, f"{mode_label}_response_error: {reason}"
            )

        arm_summary = None
        if context["is_evolved"]:
            scores, triggered = self.scorer._parse_evolved_response(
                raw, rubric_config
            )
            if scores is None:
                return self._fallback_episode_result(
                    ep, f"{mode_label}_evolved_parse_error: {raw[:200]!r}"
                )
            parsed = self.scorer._try_parse_scores(raw)
            raw_summary = parsed.get("arm_summary") if isinstance(parsed, dict) else None
            if isinstance(raw_summary, str) and raw_summary.strip():
                arm_summary = raw_summary
        else:
            scores, arm_summary, reason = self.scorer._parse_classic_response(
                raw, rubric_config
            )
            triggered = None
            if scores is None:
                return self._fallback_episode_result(
                    ep, f"{mode_label}_response_parse_error: {reason}"
                )

        rubric_reward = self.scorer.fuse_reward(
            scores, ep["success"], weights=context["weights"]
        )
        return rubric_reward, False, scores, triggered, "", arm_summary

    async def _acquire_batch_job_token(self, batch_limiter_channel):
        if batch_limiter_channel is None:
            return None, 0.0
        start = time.monotonic()
        token = await _wait_channel_work(
            batch_limiter_channel.get(async_op=True)
        )
        return token, time.monotonic() - start

    async def _release_batch_job_token(self, batch_limiter_channel, token) -> None:
        if batch_limiter_channel is None or token is None:
            return
        work = batch_limiter_channel.put(token, async_op=True)
        if work is not None:
            await _wait_channel_work(work)

    async def _score_all_episodes_batch_file(
        self,
        episodes: list,
        *,
        batch_limiter_channel=None,
        batch_group_meta: Optional[dict] = None,
    ) -> tuple[list[float], list[bool], list, list, list[str], list[Optional[str]]]:
        send_as_video = self.cfg.rubrics.get("send_as_video", False)
        video_fps = self.cfg.rubrics.get("video_fps", 4)
        endpoint = str(self._batch_file_cfg("endpoint", "/v1/chat/completions"))

        results: list[
            Optional[
                tuple[float, bool, Optional[dict], Optional[dict], str, Optional[str]]
            ]
        ] = [None] * len(episodes)
        requests: list[BatchFileRequest] = []
        request_contexts: dict[str, dict] = {}

        for index, ep in enumerate(episodes):
            context, fallback_reason = await self._prepare_episode_scoring_context(ep)
            if context is None:
                results[index] = self._fallback_episode_result(ep, fallback_reason)
                continue

            if context["is_evolved"]:
                body = self.scorer.build_openai_evolved_body(
                    ep["key_frames"],
                    context["prompt_task"],
                    context["rubric_config"],
                    send_as_video,
                    video_fps,
                )
            else:
                body = self.scorer.build_openai_classic_body(
                    ep["key_frames"],
                    context["prompt_task"],
                    context["rubric_config"],
                    send_as_video,
                    video_fps,
                )
            custom_id = self._batch_custom_id(ep, index, batch_group_meta)
            context["index"] = index
            context["custom_id"] = custom_id
            requests.append(
                BatchFileRequest(custom_id=custom_id, body=body, url=endpoint)
            )
            request_contexts[custom_id] = context

        if not requests:
            return self._result_lists_from_episode_results(results)

        logger.info(
            "[Rubrics] batch file scoring "
            f"actor_rank={self.actor_rank} requests={len(requests)} "
            f"episodes={len(episodes)} epoch_idx="
            f"{(batch_group_meta or {}).get('epoch_idx')}"
        )

        token = None
        queue_wait_seconds = 0.0
        batch_result = None
        try:
            token, queue_wait_seconds = await self._acquire_batch_job_token(
                batch_limiter_channel
            )
            client = BatchFileClient(
                self.scorer._ensure_openai_client(),
                endpoint=endpoint,
                completion_window=str(
                    self._batch_file_cfg("completion_window", "24h")
                ),
                poll_interval_seconds=float(
                    self._batch_file_cfg("poll_interval_seconds", 60.0)
                ),
                timeout_seconds=float(
                    self._batch_file_cfg("timeout_seconds", self.scorer.total_timeout)
                ),
            )
            artifact_dir = self._batch_file_artifact_dir(
                batch_group_meta, len(requests)
            )
            batch_result = await client.submit_and_collect(
                requests,
                artifact_dir=artifact_dir,
                queue_wait_seconds=queue_wait_seconds,
            )
        except Exception as exc:
            fallback_reason = f"batch_file_exception: {exc}"
            logger.exception(
                "[Rubrics] batch file scoring failed before job result "
                f"actor_rank={self.actor_rank}"
            )
            for _custom_id, context in request_contexts.items():
                index = context["index"]
                if results[index] is None:
                    results[index] = self._fallback_episode_result(
                        context["ep"], fallback_reason
                    )
            return self._result_lists_from_episode_results(results)
        finally:
            await self._release_batch_job_token(batch_limiter_channel, token)

        if batch_result is None:
            for _custom_id, context in request_contexts.items():
                index = context["index"]
                if results[index] is None:
                    results[index] = self._fallback_episode_result(
                        context["ep"], "batch_file_no_result"
                    )
            return self._result_lists_from_episode_results(results)

        if batch_result.status != "completed":
            reason = batch_result.error_reason or f"batch_file_{batch_result.status}"
            logger.warning(
                "[Rubrics] batch file job did not complete "
                f"actor_rank={self.actor_rank} status={batch_result.status} "
                f"reason={reason}"
            )
            for custom_id, context in request_contexts.items():
                index = context["index"]
                if results[index] is None:
                    results[index] = self._fallback_episode_result(
                        context["ep"], reason
                    )
            return self._result_lists_from_episode_results(results)

        for custom_id, context in request_contexts.items():
            index = context["index"]
            if custom_id in batch_result.outputs:
                results[index] = self._score_batch_response(
                    context, batch_result.outputs[custom_id], mode_label="batch_file"
                )
            elif custom_id in batch_result.errors:
                results[index] = self._fallback_episode_result(
                    context["ep"],
                    f"batch_file_error custom_id={custom_id} "
                    f"{str(batch_result.errors[custom_id])[:300]}",
                )
            else:
                results[index] = self._fallback_episode_result(
                    context["ep"],
                    f"batch_file_missing_output custom_id={custom_id}",
                )

        return self._result_lists_from_episode_results(results)

    def _batch_chat_max_inflight_requests(self) -> int:
        configured = self._batch_chat_cfg("max_inflight_requests_per_actor", None)
        if configured is not None:
            return max(1, int(configured))
        if self.scoring_batch_size > 0:
            return max(1, int(self.scoring_batch_size))
        return 16

    def _batch_chat_timeout_seconds(self) -> float:
        timeout = float(
            self._batch_chat_cfg("timeout_seconds", self.scorer.batch_chat_timeout)
        )
        return min(3600.0, max(60.0, timeout))

    async def _score_one_episode_batch_chat(
        self,
        ep: dict,
        index: int,
        semaphore: asyncio.Semaphore,
    ) -> tuple[float, bool, Optional[dict], Optional[dict], str, Optional[str]]:
        send_as_video = self.cfg.rubrics.get("send_as_video", False)
        video_fps = self.cfg.rubrics.get("video_fps", 4)
        context, fallback_reason = await self._prepare_episode_scoring_context(ep)
        if context is None:
            return self._fallback_episode_result(ep, fallback_reason)

        if context["is_evolved"]:
            body = self.scorer.build_openai_evolved_body(
                ep["key_frames"],
                context["prompt_task"],
                context["rubric_config"],
                send_as_video,
                video_fps,
            )
        else:
            body = self.scorer.build_openai_classic_body(
                ep["key_frames"],
                context["prompt_task"],
                context["rubric_config"],
                send_as_video,
                video_fps,
            )
        context["index"] = index
        timeout_seconds = self._batch_chat_timeout_seconds()

        async with semaphore:
            try:
                response = await asyncio.wait_for(
                    self.scorer._ensure_batch_chat_client().chat.completions.create(
                        **body_for_openai_sdk(body)
                    ),
                    timeout=timeout_seconds,
                )
            except asyncio.TimeoutError:
                return self._fallback_episode_result(
                    ep,
                    f"batch_chat_timeout after {timeout_seconds}s",
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None) or getattr(
                    getattr(exc, "response", None), "status_code", None
                )
                if status in (429, 502, 503, 504):
                    reason = f"batch_chat_http_error {status}: {str(exc)[:200]}"
                else:
                    reason = f"batch_chat_error: {exc}"
                return self._fallback_episode_result(ep, reason)

        response_body = (
            response.model_dump() if hasattr(response, "model_dump") else response
        )
        return self._score_batch_response(
            context, response_body, mode_label="batch_chat"
        )

    async def _score_all_episodes_batch_chat(
        self,
        episodes: list,
    ) -> tuple[list[float], list[bool], list, list, list[str], list[Optional[str]]]:
        max_inflight = self._batch_chat_max_inflight_requests()
        logger.info(
            "[Rubrics] batch chat scoring "
            f"actor_rank={self.actor_rank} episodes={len(episodes)} "
            f"max_inflight_requests_per_actor={max_inflight} "
            f"base_url={getattr(self.scorer, 'batch_chat_base_url', '')}"
        )
        semaphore = asyncio.Semaphore(max_inflight)
        results = await asyncio.gather(
            *[
                self._score_one_episode_batch_chat(ep, index, semaphore)
                for index, ep in enumerate(episodes)
            ]
        )
        return self._result_lists_from_episode_results(results)

    @staticmethod
    def _sort_episode_score_pairs(
        episodes: list, scored_result: dict, *, pipeline: bool = False
    ) -> list[tuple[dict, float, bool, Optional[dict], Optional[dict], str, Optional[str]]]:
        pairs = []
        for i, ep in enumerate(episodes):
            pairs.append(
                (
                    ep,
                    scored_result["rubric_rewards"][i],
                    scored_result["fallback_flags"][i],
                    scored_result["scores_list"][i],
                    scored_result["triggered_list"][i],
                    scored_result["fallback_reasons"][i],
                    scored_result["arm_summaries"][i],
                )
            )
        if pipeline:
            pairs.sort(
                key=lambda item: (
                    item[0].get("epoch_idx")
                    if item[0].get("epoch_idx") is not None
                    else -1,
                    item[0].get("stage_id")
                    if item[0].get("stage_id") is not None
                    else -1,
                    item[0].get("env_rank")
                    if item[0].get("env_rank") is not None
                    else -1,
                    item[0].get("shard_id")
                    if item[0].get("shard_id") is not None
                    else -1,
                    item[0].get("local_env_id", item[0].get("env_id", -1)),
                    item[0].get("raw_end_t", item[0].get("end_t", -1)),
                )
            )
        else:
            pairs.sort(key=lambda item: (item[0]["end_t"], item[0]["env_id"]))
        return pairs

    @staticmethod
    def pipeline_sort_key(ep: dict) -> tuple:
        return (
            ep.get("epoch_idx") if ep.get("epoch_idx") is not None else -1,
            ep.get("stage_id") if ep.get("stage_id") is not None else -1,
            ep.get("env_rank") if ep.get("env_rank") is not None else -1,
            ep.get("shard_id") if ep.get("shard_id") is not None else -1,
            ep.get("local_env_id", ep.get("env_id", -1)),
            ep.get("raw_end_t", ep.get("end_t", -1)),
        )

    @staticmethod
    def pipeline_record_sort_key(record: dict) -> tuple:
        return (
            record.get("epoch_idx") if record.get("epoch_idx") is not None else -1,
            record.get("stage_id") if record.get("stage_id") is not None else -1,
            record.get("env_rank") if record.get("env_rank") is not None else -1,
            record.get("shard_id") if record.get("shard_id") is not None else -1,
            record.get("local_env_id", record.get("env_id", -1)),
            record.get("raw_end_t", record.get("end_t", -1)),
            record.get("env_id", -1),
            record.get("end_t", -1),
        )

    @staticmethod
    def pipeline_episode_log_key(ep: dict) -> str:
        def _field(name: str, default: int = -1):
            value = ep.get(name)
            return default if value is None else value

        return (
            f"e{_field('epoch_idx')}"
            f"_st{_field('stage_id')}"
            f"_er{_field('env_rank')}"
            f"_sh{_field('shard_id')}"
            f"_le{_field('local_env_id', ep.get('env_id', -1))}"
            f"_t{_field('raw_end_t', ep.get('end_t', -1))}"
        )

    def map_pipeline_episode_indices(
        self,
        episodes: list,
        *,
        actor_raw_batch_size: int,
        shard_env_offsets: dict[int, int],
        validate: bool = True,
    ) -> list:
        for ep in episodes:
            raw_end_t = int(ep["raw_end_t"])
            n_chunk_steps = int(ep["n_chunk_steps"])
            epoch_idx = int(ep["epoch_idx"])
            if validate:
                inferred_epoch_idx = raw_end_t // n_chunk_steps
                if inferred_epoch_idx != epoch_idx:
                    raise ValueError(
                        "Rubrics episode epoch mismatch during pipeline mapping: "
                        f"raw_end_t={raw_end_t}, n_chunk_steps={n_chunk_steps}, "
                        f"epoch_idx={epoch_idx}, inferred={inferred_epoch_idx}."
                    )
            shard_id = ep.get("shard_id")
            if shard_id not in shard_env_offsets:
                raise ValueError(
                    f"Missing shard offset for rubrics shard_id={shard_id}."
                )
            final_end_t = raw_end_t % n_chunk_steps
            final_env_id = (
                epoch_idx * int(actor_raw_batch_size)
                + int(shard_env_offsets[shard_id])
                + int(ep.get("local_env_id", ep["env_id"]))
            )
            ep["end_t"] = final_end_t
            ep["env_id"] = final_env_id
            ep["pipeline_indices_mapped"] = True
        return episodes

    def save_scored_episode_logs(
        self,
        episodes: list,
        scored_result: dict,
        *,
        global_step: int,
        pipeline: bool = False,
        actor_raw_batch_size: Optional[int] = None,
        shard_env_offsets: Optional[dict[int, int]] = None,
        write_jsonl: bool = True,
        strict_artifacts: bool = False,
        evolver_update_deferred: bool = False,
    ) -> list[dict]:
        """Save per-episode rubrics logs without reward/evolver side effects."""
        if not episodes:
            return []
        if not self.should_save_logs(global_step):
            if not pipeline:
                self._global_ep_counter += len(episodes)
            return []

        if pipeline:
            if actor_raw_batch_size is None or shard_env_offsets is None:
                raise ValueError(
                    "actor_raw_batch_size and shard_env_offsets are required "
                    "for pipeline rubrics logging."
                )
            self.map_pipeline_episode_indices(
                episodes,
                actor_raw_batch_size=actor_raw_batch_size,
                shard_env_offsets=shard_env_offsets,
            )
            for ep in episodes:
                ep["evolver_update_deferred"] = bool(evolver_update_deferred)

        records = []
        pairs = self._sort_episode_score_pairs(
            episodes, scored_result, pipeline=pipeline
        )
        for i, (
            ep,
            rubric_reward,
            fallback,
            scores,
            _triggered,
            fallback_reason,
            arm_summary,
        ) in enumerate(pairs):
            ep_idx = (
                self.pipeline_episode_log_key(ep)
                if pipeline
                else self._global_ep_counter + i
            )
            record = self._save_episode_log(
                global_step=global_step,
                ep=ep,
                ep_idx=ep_idx,
                scores=scores,
                rubric_reward=rubric_reward,
                fallback=fallback,
                fallback_reason=fallback_reason,
                arm_summary=arm_summary,
                write_jsonl=write_jsonl,
                strict_artifacts=strict_artifacts,
            )
            records.append(record)
        if not pipeline:
            self._global_ep_counter += len(episodes)
        return records

    def append_score_records_jsonl(self, records: list[dict]) -> None:
        if not records:
            return
        log_root = self._rubrics_log_root()
        os.makedirs(log_root, exist_ok=True)
        rank_suffix = self.actor_rank if self.actor_world_size > 1 else None
        jsonl_path = os.path.join(
            log_root, _with_rank_suffix("scores.jsonl", rank_suffix)
        )
        try:
            with open(jsonl_path, "a") as f:
                for record in sorted(records, key=self.pipeline_record_sort_key):
                    f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.warning(f"Failed to append ordered rubrics scores.jsonl: {e}")
            raise

    def _gather_evolution_episodes(self, pairs: list) -> list[dict]:
        """Collect scored episode evidence across actor shards on rank zero.

        Do not retain full videos or rollout tensors in evolution statistics.
        Each rank keeps at most the configured window per task before transfer.
        """
        by_task = {}
        for ep, reward, fallback, _, triggered, _, _ in pairs:
            key = self._episode_lookup_key(ep)
            if fallback or key not in self.evolvers or triggered is None:
                continue
            record = {name: ep.get(name) for name in (
                "task_id", "task_key", "task_description", "success", "key_frames",
                "epoch_idx", "stage_id", "env_rank", "shard_id", "end_t", "env_id",
            )}
            record.update(triggered=triggered, rubric_reward=reward,
                          evolution_task_key=key, actor_rank=self.actor_rank)
            by_task.setdefault(key, []).append(record)
        local = [ep for key, records in by_task.items()
                 for ep in records[-self.evolvers[key].window_size:]]
        if not self._should_sync_evolvers():
            return local
        gathered = [None] * self.actor_world_size if self.is_primary_rank else None
        torch.distributed.gather_object(local, gathered, dst=0)
        if not self.is_primary_rank:
            return []
        episodes = [ep for shard in gathered for ep in shard]
        def order(ep):
            return tuple(ep.get(key) if ep.get(key) is not None else -1 for key in
                         ("epoch_idx", "end_t", "stage_id", "env_rank", "actor_rank", "env_id"))
        return sorted(episodes, key=order)

    async def apply_scored_rewards(
        self,
        rollout_batch: dict,
        episodes: list,
        scored_result: dict,
        *,
        global_step: int = 0,
        actor_raw_batch_size: Optional[int] = None,
        shard_env_offsets: Optional[dict[int, int]] = None,
        pipeline: bool = False,
        save_logs: bool = True,
    ) -> dict:
        """Apply scored rubrics rewards and run logging/evolver side effects once."""
        rewards = rollout_batch.get("rewards")
        if rewards is None:
            return rollout_batch

        if not episodes:
            rollout_batch["rubrics/fallback_rate"] = 1.0
            if not self.evolvers:
                return rollout_batch

        if pipeline:
            if actor_raw_batch_size is None:
                raise ValueError("actor_raw_batch_size is required for pipeline apply.")
            if shard_env_offsets is None:
                raise ValueError("shard_env_offsets is required for pipeline apply.")
            self.map_pipeline_episode_indices(
                episodes,
                actor_raw_batch_size=actor_raw_batch_size,
                shard_env_offsets=shard_env_offsets,
            )

        pairs = self._sort_episode_score_pairs(
            episodes, scored_result, pipeline=pipeline
        )

        for ep, rubric_reward, *_ in pairs:
            final_end_t = int(ep["end_t"])
            final_env_id = int(ep["env_id"])
            # The binary success can occur before the last action in a chunk.
            # Replace the whole completed chunk's reward, otherwise chunk-level
            # reduction would add the original success bonus to the rubric score.
            rewards[final_end_t, final_env_id, :] = 0
            rewards[final_end_t, final_env_id, -1] = rubric_reward

        rollout_batch["rewards"] = rewards
        fallback_flags = scored_result["fallback_flags"]
        fallback_rate = sum(fallback_flags) / max(len(fallback_flags), 1)
        rollout_batch["rubrics/fallback_rate"] = fallback_rate

        rubric_rewards = scored_result["rubric_rewards"]
        logger.info(
            f"[Rubrics] step={global_step}, episodes={len(episodes)}, "
            f"fallback_rate={fallback_rate:.2f}, "
            f"avg_reward={sum(rubric_rewards)/max(len(rubric_rewards),1):.3f}"
        )

        if self.evolvers:
            evolution_episodes = self._gather_evolution_episodes(pairs)
            if self.is_primary_rank:
                by_evolver: dict = {}
                for ep in evolution_episodes:
                    by_evolver.setdefault(ep["evolution_task_key"], []).append(ep)

                for lookup_key in sorted(by_evolver):
                    eps = by_evolver[lookup_key]
                    evolver = self.evolvers[lookup_key]
                    evolver.update_stats(eps)
                    await evolver.maybe_evolve(global_step)

            evolver_metrics = await self._sync_evolver_states()
            if evolver_metrics:
                rollout_batch.update(evolver_metrics)

        if save_logs:
            self.save_scored_episode_logs(
                episodes,
                scored_result,
                global_step=global_step,
                pipeline=pipeline,
                actor_raw_batch_size=actor_raw_batch_size,
                shard_env_offsets=shard_env_offsets,
            )
        elif not pipeline:
            self._global_ep_counter += len(episodes)

        return rollout_batch


    async def process(self, rollout_batch: dict, global_step: int = 0) -> dict:
        """
        Main entry point.

        rollout_batch key fields:
          rewards:      [T, B, num_action_chunks]
          high_freq_episode_clips: list[dict] completed in env-side RecordVideo
          task_ids:     [B]  (new field, int32)
        """
        rewards = rollout_batch.get("rewards")
        task_ids = rollout_batch.get("task_ids")
        high_freq_episode_clips = rollout_batch.get("high_freq_episode_clips") or []

        if rewards is None:
            return rollout_batch

        episodes = self.build_episodes_from_clips(
            high_freq_episode_clips,
            task_ids=task_ids,
        )
        episodes.sort(key=lambda ep: (ep["end_t"], ep["env_id"]))
        episode_summary = [
            {
                "env_id": ep["env_id"],
                "end_t": ep["end_t"],
                "success": ep["success"],
                "num_frames": ep.get("num_artifact_frames", len(ep["all_frames"])),
            }
            for ep in episodes
        ]
        logger.debug(
            "[Rubrics] rubrics clip summary "
            f"step={global_step} "
            f"episodes={episode_summary}"
        )

        if not episodes:
            rollout_batch["rubrics/fallback_rate"] = 1.0
            return rollout_batch

        # Async VLM scoring (caller must await; asyncio.run() not allowed in Ray async actors)
        scored_result = await self.score_episodes(episodes)
        return await self.apply_scored_rewards(
            rollout_batch,
            episodes,
            scored_result,
            global_step=global_step,
        )

    def _find_episode_boundaries(
        self,
        terminations: torch.Tensor,
        truncations: Optional[torch.Tensor],
        episode_ends: Optional[torch.Tensor],
        B: int,
        T: int,
    ) -> list[dict]:
        """
        Find all episode end positions per env.
        Prefer explicit env-provided episode_ends when available; otherwise fall back
        to chunk-end terminations/truncations.
        Returns list of dicts with keys: env_id, start_t, end_t, success.
        """
        episodes = []
        edge_len = int(terminations.shape[0])
        for env_id in range(B):
            term_mask_full = terminations[:, env_id].bool()
            trunc_mask_full = (
                truncations[:, env_id].bool()
                if truncations is not None
                else torch.zeros_like(term_mask_full)
            )
            if episode_ends is not None:
                end_mask = episode_ends[:, env_id, -1].bool()
            else:
                end_mask = term_mask_full[:, -1] | trunc_mask_full[:, -1]
            end_t_list = torch.where(end_mask)[0].tolist()

            start_t = 0
            for raw_end_t in end_t_list:
                # If the episode boundary is reported on the extra bootstrap row (T),
                # map it back onto the last real rollout chunk (T-1) for reward overwrite
                # and video extraction.
                if raw_end_t >= T:
                    end_t = T - 1
                else:
                    end_t = raw_end_t
                end_t = max(end_t, start_t)
                success_row = min(raw_end_t, edge_len - 1)
                success = float(term_mask_full[success_row].any().item())
                episodes.append({
                    "env_id": env_id,
                    "start_t": start_t,
                    "end_t": end_t,
                    "success": success,
                })
                start_t = raw_end_t + 1 if raw_end_t < T else T

        return episodes

    def _extract_all_frames(
        self,
        main_images: Optional[torch.Tensor],
        env_id: int,
        start_t: int,
        end_t: int,
    ) -> list:
        """
        Extract ALL frames for the episode (start_t to end_t inclusive) as PIL images.
        Used for generating full_trajectory.mp4.
        """
        if main_images is None:
            return []
        frames_tensor = main_images[start_t : end_t + 1, env_id]  # [L, H, W, C]
        return self._tensor_to_pil_list(frames_tensor)

    def _extract_all_frames_from_clip(self, frames: Optional[torch.Tensor]) -> list:
        """Convert a stored high-frequency clip tensor/array to PIL frames."""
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

    def _num_frames_in_clip(self, frames: Optional[torch.Tensor]) -> int:
        if frames is None:
            return 0
        if torch.is_tensor(frames):
            return int(frames.shape[0]) if frames.dim() > 0 else 0
        arr = np.asarray(frames)
        return int(arr.shape[0]) if arr.ndim > 0 else 0

    def _key_frame_indices(self, n: int) -> list[int]:
        fraction = getattr(self, "frame_fraction", None)
        if fraction is not None:
            from utils.video_utils import retained_frame_indices

            return retained_frame_indices(n, fraction)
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
        frames: Optional[torch.Tensor],
        *,
        all_frames: Optional[list] = None,
    ) -> list:
        if all_frames is not None:
            return self._extract_key_frames(all_frames)
        n = self._num_frames_in_clip(frames)
        return [self._pil_from_clip_frame(frames, idx) for idx in self._key_frame_indices(n)]

    def _extract_key_frames(self, all_frames: list) -> list:
        """
        Subsample key frames from all_frames using frame_interval.
        Always includes first and last frame; at most max_frames total.
        """
        if not all_frames:
            return []
        indices = self._key_frame_indices(len(all_frames))
        return [all_frames[i] for i in indices]

    def _tensor_to_pil_list(self, tensor: torch.Tensor) -> list:
        """
        Convert [L, H, W, C] tensor (uint8 or float [0,1]) to list of PIL images.
        """
        arr = tensor.cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    async def _score_all_episodes(
        self, episodes: list
    ) -> tuple[list[float], list[bool], list, list, list[str], list[Optional[str]]]:
        """Concurrently score all episodes; return rewards, fallback flags, scores, triggers, fallback reasons, and arm summaries."""
        tasks = [self._score_one_episode(ep) for ep in episodes]
        results = await asyncio.gather(*tasks)
        normalized = []
        for result in results:
            if len(result) == 4:
                reward, fallback, scores, triggered = result
                fallback_reason = ""
                arm_summary = None
            else:
                reward, fallback, scores, triggered, fallback_reason, arm_summary = result
            normalized.append(
                (reward, fallback, scores, triggered, fallback_reason, arm_summary)
            )
        rewards = [r for r, _, _, _, _, _ in normalized]
        fallback_flags = [f for _, f, _, _, _, _ in normalized]
        scores_list = [s for _, _, s, _, _, _ in normalized]
        triggered_list = [t for _, _, _, t, _, _ in normalized]
        fallback_reasons = [reason for _, _, _, _, reason, _ in normalized]
        arm_summaries = [summary for _, _, _, _, _, summary in normalized]
        return rewards, fallback_flags, scores_list, triggered_list, fallback_reasons, arm_summaries

    async def _score_one_episode(
        self, ep: dict
    ) -> tuple[float, bool, Optional[dict], Optional[dict], str, Optional[str]]:
        """
        Score one episode with VLMScorer.

        Returns (rubric_reward, fallback, scores_dict, triggered_dict, fallback_reason, arm_summary).
        On fallback: returns (ep["success"], True, None, None, reason, None).

        Branches on rubric format:
          - Evolved format (subgoal_progress + error points): uses score_async_evolved,
            returns triggered booleans derived from the model's error-id output for evolver stats.
          - Classic format (anchors): uses score_async, triggered is None.

        If an evolver exists for this task, uses its current rubric config (may differ
        from the originally loaded config after evolution) and its phase-based weights.
        """
        legacy_task_desc = self._legacy_task_description(ep)
        if self.direct_vlm:
            # C.1 only uses task text and video. Do not expose the rubric,
            # environment success or error annotations to this judge.
            from model.rubrics import direct_vlm_reward

            if not legacy_task_desc or not ep.get("key_frames"):
                return ep["success"], True, None, None, "missing_task_or_frames", None
            await self._acquire_scoring_token(ep)
            scores, _, reason, _ = await self.scorer.score_async_evolved(
                ep["key_frames"], legacy_task_desc, {},
                send_as_video=self.cfg.rubrics.get("send_as_video", False),
                video_fps=self.cfg.rubrics.get("video_fps", 4),
                return_reason=True, direct=True,
            )
            if scores is None:
                return ep["success"], True, None, None, reason, None
            reward = direct_vlm_reward(ep["success"], scores)
            return reward, False, scores, None, "", None

        lookup_key = self._episode_lookup_key(ep)

        # Pick rubric config: evolver's current (possibly evolved) config takes precedence
        evolver = self.evolvers.get(lookup_key) if lookup_key else None
        weights = evolver.get_current_weights() if evolver is not None else None
        ep["rubrics_lookup_key"] = lookup_key
        ep["rubrics_phase"] = (
            evolver.get_current_phase() if evolver is not None else None
        )
        ep["rubrics_phase_weights"] = weights
        if evolver is not None:
            rubric_config = await evolver.get_current_rubric_config()
        else:
            rubric_config = self._get_rubric_config_for_episode(ep, legacy_task_desc)

        prompt_task = legacy_task_desc or (rubric_config or {}).get("task")

        if rubric_config is None or not ep["key_frames"] or not prompt_task:
            fallback_reason = (
                "missing_rubric_config_or_prompt_or_frames "
                f"task_key={ep.get('task_key')} "
                f"task_id={ep.get('task_id')} "
                f"task_description={legacy_task_desc!r}"
            )
            logger.warning(fallback_reason)
            return ep["success"], True, None, None, fallback_reason, None

        # Phase-based weights from evolver (None → fuse_reward uses fixed defaults)

        send_as_video = self.cfg.rubrics.get("send_as_video", False)
        video_fps = self.cfg.rubrics.get("video_fps", 4)

        if VLMScorer.is_evolved_format(rubric_config):
            # Evolved path: model returns subgoal_progress + error ids; scorer converts
            # them into scores plus bool-per-point triggers for evolver stats.
            await self._acquire_scoring_token(ep)
            evolved_result = await self.scorer.score_async_evolved(
                ep["key_frames"], prompt_task, rubric_config,
                send_as_video=send_as_video, video_fps=video_fps,
                return_reason=True,
            )
            if len(evolved_result) == 2:
                scores, triggered = evolved_result
                fallback_reason = ""
                arm_summary = None
            else:
                scores, triggered, fallback_reason, arm_summary = evolved_result
            if scores is None:
                return ep["success"], True, None, None, fallback_reason, arm_summary
            rubric_reward = self.scorer.fuse_reward(scores, ep["success"], weights=weights)
            return rubric_reward, False, scores, triggered, "", arm_summary
        else:
            # Classic path: scores only, no triggered output
            await self._acquire_scoring_token(ep)
            classic_result = await self.scorer.score_async(
                ep["key_frames"], prompt_task, rubric_config,
                send_as_video=send_as_video, video_fps=video_fps,
                return_reason=True,
            )
            if isinstance(classic_result, tuple):
                if len(classic_result) == 2:
                    scores, fallback_reason = classic_result
                    arm_summary = None
                else:
                    scores, fallback_reason, arm_summary = classic_result
            else:
                scores = classic_result
                fallback_reason = ""
                arm_summary = None
            if scores is None:
                return ep["success"], True, None, None, fallback_reason, arm_summary
            rubric_reward = self.scorer.fuse_reward(scores, ep["success"], weights=weights)
            return rubric_reward, False, scores, None, "", arm_summary

    def _save_episode_log(
        self,
        global_step: int,
        ep: dict,
        ep_idx: int | str,
        scores: Optional[dict],
        rubric_reward: float,
        fallback: bool,
        fallback_reason: str = "",
        arm_summary: Optional[str] = None,
        write_jsonl: bool = True,
        strict_artifacts: bool = False,
    ) -> dict:
        """
        Save per-episode artifacts to disk:
          {log_dir}/rubrics_log/
            step{step:06d}/
              env{env_id}_ep{ep_idx}/
                full_trajectory[_rank{rank}].mp4   -- all frames from start_t to end_t
              key_frames.mp4        -- frames sent to VLM
                score[_rank{rank}].json            -- complete scoring record
            scores[_rank{rank}].jsonl              -- cumulative JSONL (one line per episode)
        """
        env_id = ep["env_id"]
        task_desc = self._legacy_task_description(ep)
        all_frames = ep.get("all_frames", [])
        key_frames = ep.get("key_frames", [])

        log_root = self._rubrics_log_root()
        ep_dir = os.path.join(
            log_root,
            f"step{global_step:06d}",
            f"env{env_id}_ep{ep_idx}",
        )
        os.makedirs(ep_dir, exist_ok=True)

        video_fps = self.cfg.rubrics.get("video_fps", 4)
        full_video_fps = max(1, int(ep.get("fps", video_fps)))
        rank_suffix = self.actor_rank if self.actor_world_size > 1 else None

        # Save full trajectory video
        if self.save_full_trajectory and all_frames:
            full_video_path = os.path.join(
                ep_dir, _with_rank_suffix("full_trajectory.mp4", rank_suffix)
            )
            try:
                with imageio.get_writer(full_video_path, fps=full_video_fps) as writer:
                    for img in all_frames:
                        writer.append_data(np.array(img))
            except Exception as e:
                logger.warning(f"Failed to save full_trajectory.mp4: {e}")
                if strict_artifacts:
                    raise

        # Save key frames (format depends on VLM input mode)
        send_as_video = self.cfg.rubrics.get("send_as_video", False)
        if key_frames:
            if send_as_video:
                kf_video_path = os.path.join(
                    ep_dir, _with_rank_suffix("key_frames.mp4", rank_suffix)
                )
                try:
                    with imageio.get_writer(kf_video_path, fps=video_fps) as writer:
                        for img in key_frames:
                            writer.append_data(np.array(img))
                except Exception as e:
                    logger.warning(f"Failed to save key_frames.mp4: {e}")
                    if strict_artifacts:
                        raise
            else:
                kf_dir_name = _with_rank_suffix("key_frames", rank_suffix)
                kf_dir = os.path.join(ep_dir, kf_dir_name)
                try:
                    os.makedirs(kf_dir, exist_ok=True)
                    for i, img in enumerate(key_frames):
                        img.save(os.path.join(kf_dir, f"frame_{i:03d}.jpg"), quality=90)
                except Exception as e:
                    logger.warning(f"Failed to save key frame JPEGs: {e}")
                    if strict_artifacts:
                        raise

        lookup_key = ep.get("rubrics_lookup_key") or self._episode_lookup_key(ep)
        evolver = self.evolvers.get(lookup_key) if lookup_key else None
        phase = ep.get("rubrics_phase")
        phase_weights = ep.get("rubrics_phase_weights")
        phase_at_log = (
            ep.get("rubrics_phase_at_log")
            if "rubrics_phase_at_log" in ep
            else phase if ep.get("evolver_update_deferred") else None
        )
        if phase_at_log is None and not ep.get("evolver_update_deferred"):
            phase_at_log = evolver.get_current_phase() if evolver is not None else None

        # Build score record
        record = {
            "global_step": global_step,
            "actor_rank": self.actor_rank,
            "actor_world_size": self.actor_world_size,
            "env_id": env_id,
            "episode_log_key": str(ep_idx),
            "epoch_idx": ep.get("epoch_idx"),
            "stage_id": ep.get("stage_id"),
            "env_rank": ep.get("env_rank"),
            "shard_id": ep.get("shard_id"),
            "split_idx": ep.get("split_idx"),
            "local_env_id": ep.get("local_env_id"),
            "raw_end_t": ep.get("raw_end_t"),
            "n_chunk_steps": ep.get("n_chunk_steps"),
            "evolver_update_deferred": bool(ep.get("evolver_update_deferred", False)),
            "lookup_key": lookup_key,
            "task_key": ep.get("task_key"),
            "task_id": ep.get("task_id"),
            "task_description": task_desc,
            "rubrics_phase": phase,
            "rubrics_phase_weights": phase_weights,
            "rubrics_phase_at_log": phase_at_log,
            "success": ep["success"],
            "success_once": bool(ep.get("success_once", ep["success"])),
            "success_at_end": bool(ep.get("success_at_end", ep["success"])),
            "episode_length": ep["end_t"] - ep["start_t"] + 1
            if ep.get("start_t") is not None
            else None,
            "end_t": ep["end_t"],
            "frame_source": ep.get("frame_source"),
            "resolution": ep.get("resolution"),
            "frame_stride": ep.get("frame_stride"),
            "num_all_frames": int(ep.get("num_artifact_frames", len(all_frames))),
            "num_artifact_frames": int(
                ep.get("num_artifact_frames", len(all_frames))
            ),
            "artifact_native_resolution": bool(
                ep.get("artifact_native_resolution", False)
            ),
            "artifact_frame_source": ep.get("artifact_frame_source"),
            "artifact_source_resolution": ep.get("artifact_source_resolution"),
            "num_key_frames": len(key_frames),
            "scores": scores,
            "arm_summary": arm_summary,
            "rubric_reward": rubric_reward,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
        }

        # Save per-episode score.json
        score_path = os.path.join(
            ep_dir, _with_rank_suffix("score.json", rank_suffix)
        )
        try:
            with open(score_path, "w") as f:
                json.dump(record, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save score.json: {e}")
            raise

        # Append to cumulative scores.jsonl
        jsonl_path = os.path.join(
            log_root, _with_rank_suffix("scores.jsonl", rank_suffix)
        )
        if write_jsonl:
            try:
                with open(jsonl_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
            except Exception as e:
                logger.warning(f"Failed to append to scores.jsonl: {e}")
                raise

        return record


class EpisodeVideoLogger:
    """
    Optional episode artifact logger for non-rubrics runs.

    Consumes env-side high-frequency episode clips and saves:
      - full_trajectory.mp4
      - key_frames.mp4
      - episode.json / episodes.jsonl metadata
    """

    def __init__(
        self,
        cfg: DictConfig,
        actor_rank: int = 0,
        actor_world_size: int = 1,
    ):
        self.cfg = cfg
        self.actor_rank = actor_rank
        self.actor_world_size = actor_world_size
        self.is_primary_rank = actor_rank == 0
        self.task_suite_name = _cfg_get(cfg, "env", "train", "task_suite_name")
        self.frame_interval = cfg.episode_video_log.get("frame_interval", 10)
        self.max_frames = cfg.episode_video_log.get("max_frames", 16)
        self.save_every_n_steps = cfg.episode_video_log.get("save_every_n_steps", 10)
        self.video_fps = cfg.episode_video_log.get("video_fps", 4)
        self.send_as_video = cfg.episode_video_log.get("send_as_video", True)
        self.save_full_trajectory = cfg.episode_video_log.get(
            "save_full_trajectory", True
        )
        self.save_key_frames = cfg.episode_video_log.get("save_key_frames", True)
        runner_log_path = cfg.runner.logger.get("log_path", "logs")
        default_log_dir = os.path.join(runner_log_path, "episode_videos")
        self.log_dir = cfg.episode_video_log.get("log_dir", default_log_dir)
        if not os.path.isabs(self.log_dir):
            self.log_dir = os.path.join(runner_log_path, self.log_dir)
        self._global_ep_counter = 0
        self._task_suite = None
        self._artifact_builder = EpisodeArtifactBuilder(
            frame_interval=self.frame_interval,
            max_frames=self.max_frames,
            task_description_resolver=lambda task_id: self._get_task_description(task_id),
            retain_all_frames=self.save_full_trajectory,
        )
        self._artifact_writer = EpisodeArtifactWriter(
            log_root=self._episode_log_root(),
            video_fps=self.video_fps,
            send_as_video=self.send_as_video,
            save_full_trajectory=self.save_full_trajectory,
            save_key_frames=self.save_key_frames,
        )

    def _episode_log_root(self) -> str:
        base_dir = os.path.join(self.log_dir, "episode_video_log")
        if self.actor_world_size > 1:
            base_dir = os.path.join(base_dir, f"actor_rank_{self.actor_rank}")
        return base_dir

    def _get_task_suite(self):
        if not self.task_suite_name:
            return None
        if self._task_suite is None:
            try:
                try:
                    from liberoplus.liberoplus.benchmark import get_benchmark_dict
                except ImportError:
                    from libero.libero.benchmark import get_benchmark_dict
                benchmarks = get_benchmark_dict()
                self._task_suite = benchmarks[self.task_suite_name]()
            except Exception as e:
                logger.warning(f"Could not load task suite '{self.task_suite_name}': {e}")
        return self._task_suite

    def _get_task_description(self, task_id: Optional[int]) -> Optional[str]:
        if task_id is None:
            return None
        suite = self._get_task_suite()
        if suite is None:
            return None
        try:
            return suite.get_task(task_id).language
        except Exception:
            return None

    def _tensor_to_pil_list(self, tensor: torch.Tensor) -> list:
        arr = tensor.cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    def _extract_all_frames_from_clip(self, frames: Optional[torch.Tensor]) -> list:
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

    def _extract_key_frames(self, all_frames: list) -> list:
        if not all_frames:
            return []
        n = len(all_frames)
        if n <= 2:
            return all_frames[:]

        indices = list(range(0, n - 1, self.frame_interval))
        if (n - 1) not in indices:
            indices.append(n - 1)

        if len(indices) > self.max_frames:
            step = (len(indices) - 1) / (self.max_frames - 1)
            indices = [indices[round(i * step)] for i in range(self.max_frames)]

        return [all_frames[i] for i in indices]

    def _save_episode_log(self, global_step: int, ep: dict, ep_idx: int) -> None:
        self._artifact_writer.write(
            [ep],
            artifact_group=f"step{global_step:06d}",
            episode_index_base=ep_idx,
            global_step=global_step,
            actor_rank=self.actor_rank,
            actor_world_size=self.actor_world_size,
        )

    async def process(self, rollout_batch: dict, global_step: int = 0) -> dict:
        task_ids = rollout_batch.get("task_ids")
        high_freq_episode_clips = rollout_batch.get("high_freq_episode_clips") or []

        episodes = self._artifact_builder.build_from_clips(
            high_freq_episode_clips,
            task_ids=task_ids,
        )
        episodes.sort(
            key=lambda ep: (
                ep["end_t"] if ep.get("end_t") is not None else float("inf"),
                ep["env_id"],
            )
        )
        if not episodes:
            return rollout_batch

        if global_step % self.save_every_n_steps == 0:
            for i, ep in enumerate(episodes):
                self._save_episode_log(
                    global_step=global_step,
                    ep=ep,
                    ep_idx=self._global_ep_counter + i,
                )
        self._global_ep_counter += len(episodes)
        return rollout_batch
