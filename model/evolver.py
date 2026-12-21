"""
RubricsEvolver: video-grounded error-item evolution with fixed equal weights.
Curriculum weighting is an explicitly selected legacy option, not the paper method.

Only active when cfg.rubrics.evolving.enabled = true.
Completely inert otherwise — zero cost to existing pipeline.
"""

import asyncio
import json
import logging
import os
import random
import re
from collections import deque
from typing import Optional

from omegaconf import DictConfig

from model.vlm_scorer import enabled_dimension_names

logger = logging.getLogger(__name__)

_PROGRESS_DIM = "subgoal_progress"
_DEDUCTIVE_DIMS = (
    "environmental_constraints",
    "motion_specification",
    "interaction_quality",
)
_DIM_ID_PREFIX = {
    "environmental_constraints": "ec",
    "motion_specification": "ms",
    "interaction_quality": "iq",
}

_DEFAULT_PHASE_WEIGHTS = {
    1: {"success": 1.0, "subgoal_progress": 0.6, "environmental_constraints": 0.1,
        "motion_specification": 0.1, "interaction_quality": 0.2, "normalizer": 2.0},
    2: {"success": 1.0, "subgoal_progress": 0.4, "environmental_constraints": 0.2,
        "motion_specification": 0.2, "interaction_quality": 0.2, "normalizer": 2.0},
    3: {"success": 0.5, "subgoal_progress": 0.3, "environmental_constraints": 0.4,
        "motion_specification": 0.4, "interaction_quality": 0.4, "normalizer": 2.0},
}


def _deep_copy(obj):
    return json.loads(json.dumps(obj))


def _order_dimensions(config: dict) -> None:
    dims = config.get("dimensions")
    if not isinstance(dims, dict):
        return
    ordered = {}
    for dim in (_PROGRESS_DIM, *_DEDUCTIVE_DIMS):
        if dim in dims:
            ordered[dim] = dims[dim]
    for dim, value in dims.items():
        if dim not in ordered:
            ordered[dim] = value
    config["dimensions"] = ordered


def _active_deductive_dims(config: dict) -> tuple[str, ...]:
    dims = config.get("dimensions", {})
    active = set(enabled_dimension_names(config))
    return tuple(
        dim
        for dim in _DEDUCTIVE_DIMS
        if dim in active and isinstance(dims.get(dim), dict) and "points" in dims[dim]
    )


def _build_episode_pairs(fail_eps: list[dict], succ_eps: list[dict]) -> list[tuple[dict, dict]]:
    pair_count = min(len(fail_eps), len(succ_eps))
    return [(fail_eps[i], succ_eps[i]) for i in range(pair_count)]


class RubricsEvolver:
    """
    Manages:
      1. Curriculum weight scheduling (Phase 1/2/3 based on sliding success rate)
      2. Trigger-rate tracking per error point
      3. Periodic VLM-driven replacement of mastered error points

    Usage in RubricsRewardProcessor:
        evolver = RubricsEvolver(cfg, scorer, initial_rubric_config)

        # After each training step:
        evolver.update_stats(episodes)          # episodes have "success", optionally "triggered"
        await evolver.maybe_evolve(global_step) # no-op if conditions not met

        # When scoring:
        rubric_cfg = evolver.get_current_rubric_config()
        weights    = evolver.get_current_weights()
        reward     = scorer.fuse_reward(scores, success, weights=weights)
    """

    def __init__(self, cfg: DictConfig, scorer, initial_rubric_config: dict):
        """
        Args:
            cfg: the rubrics.evolving sub-config
            scorer: VLMScorer instance (used for generate_replacement_point)
            initial_rubric_config: the evolved rubric JSON dict (may be mutated in-place over time)
        """
        self.scorer = scorer

        self.weighting_mode = cfg.get("weighting_mode", "equal")
        if self.weighting_mode not in {"equal", "curriculum", "success_progress", "quality"}:
            raise ValueError(f"unknown weighting_mode: {self.weighting_mode!r}")
        self.fill_missing_points = bool(cfg.get("fill_missing_points", False))
        self.comparison_pair_count = int(cfg.get("comparison_pair_count", 5))
        if self.comparison_pair_count < 2:
            raise ValueError("comparison_pair_count must be at least two")
        # Legacy curriculum config (inactive for the paper's equal weights).
        self.window_size: int = cfg.get("window_size", 100)
        self.hysteresis: int = cfg.get("hysteresis", 50)
        thresholds = list(cfg.get("phase_thresholds", [0.3, 0.7]))
        self._low_thresh: float = thresholds[0]
        self._high_thresh: float = thresholds[1]

        # Build phase weight table (config overrides defaults)
        self._phase_weights: dict = {k: dict(v) for k, v in _DEFAULT_PHASE_WEIGHTS.items()}
        for phase_key, w in (cfg.get("phase_weights") or {}).items():
            phase_num = int(str(phase_key).replace("phase", ""))
            self._phase_weights[phase_num].update(dict(w))

        # Evolution config
        self.evolution_interval: int = cfg.get("evolution_interval", 1)
        self.min_phase_for_evolution: int = cfg.get("min_phase_for_evolution", 1)
        self.mastered_threshold: float = cfg.get("mastered_threshold", 0.02)
        self.min_fail_episodes: int = cfg.get("min_fail_episodes", 2)
        self.replace_per_evolution: Optional[int] = cfg.get("replace_per_evolution", None)
        self.target_points_per_dimension: int = cfg.get("target_points_per_dimension", 5)
        self.max_frames_per_video: Optional[int] = cfg.get("max_frames_per_video", None)
        self.snapshot_dir: str = cfg.get("snapshot_dir", "rubrics_configs/snapshots")
        self.log_snapshot_dir: Optional[str] = cfg.get("log_snapshot_dir", None)
        self._rng = random.Random(cfg.get("seed", 42))
        if self.window_size <= 0 or self.evolution_interval <= 0:
            raise ValueError("window_size and evolution_interval must be positive")
        if not 0 <= self.mastered_threshold <= 1:
            raise ValueError("mastered_threshold must be in [0, 1]")
        if self.replace_per_evolution is not None and self.replace_per_evolution <= 0:
            raise ValueError("replace_per_evolution must be positive or null (all)")

        # Sliding state
        self._success_buf: deque = deque(maxlen=self.window_size)
        # trigger_buf[dim][point_id] = deque of bool
        self._trigger_buf: dict[str, dict[str, deque]] = {}
        # Episode pool for diff comparison
        self._fail_pool: deque = deque(maxlen=200)
        self._succ_pool: deque = deque(maxlen=200)
        self._recent_episodes: deque = deque(maxlen=self.window_size)

        # Phase state (monotone — only advances, never goes back)
        self._phase: int = 1
        self._candidate_phase: int = 1
        self._hysteresis_counter: int = 0

        # Evolution state
        self._last_evolution_step: int = -(self.evolution_interval + 1)
        self._evolution_count: int = 0
        self._selection_evidence: list[dict] = []
        self._last_replaced: list = []           # ids replaced in the most recent evolution
        self._pending_evolution_task: Optional[asyncio.Task] = None  # background task

        # Rubric config (deep-copied so we don't mutate the caller's object)
        self._rubric_config: dict = _deep_copy(initial_rubric_config)
        _order_dimensions(self._rubric_config)
        self._deductive_dims = _active_deductive_dims(self._rubric_config)
        self._next_point_idx: dict[str, int] = {}
        self._rebuild_next_point_idx()
        self._rebuild_trigger_buf()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_stats(self, episodes: list[dict]) -> None:
        """
        Update sliding statistics after each training step.

        Each episode dict must have:
          - success: float (0 or 1)
        Optionally:
          - triggered: dict[dim][point_id] = bool   (from evolved VLM scoring)
          - key_frames: list of PIL images           (kept for diff comparison)
        """
        for ep in episodes:
            self._success_buf.append(float(ep["success"]))

            triggered = ep.get("triggered")
            if triggered:
                for dim in self._deductive_dims:
                    if dim not in triggered:
                        continue
                    for pid, fired in triggered[dim].items():
                        buf = self._trigger_buf.get(dim, {}).get(pid)
                        if buf is not None:
                            buf.append(bool(fired))

            pool = self._fail_pool if ep["success"] == 0.0 else self._succ_pool
            pool.append(ep)
            self._recent_episodes.append(ep)

        if self.weighting_mode == "curriculum":
            self._update_phase()

    def get_current_phase(self) -> int:
        return self._phase

    def get_current_weights(self) -> dict:
        """Return equal weights by default, with S7 ablations and legacy curriculum."""
        if self.weighting_mode in {"success_progress", "quality"}:
            if set(enabled_dimension_names(self._rubric_config)) != {_PROGRESS_DIM, *_DEDUCTIVE_DIMS}:
                raise ValueError("S7 ablations require all five dimensions")
            primary, quality = ((0.30, 0.40 / 3) if self.weighting_mode == "success_progress"
                                else (0.125, 0.25))
            return {"success": primary, _PROGRESS_DIM: primary, "normalizer": 1.0,
                    **{d: quality for d in _DEDUCTIVE_DIMS}}
        if self.weighting_mode == "curriculum":
            return self._phase_weights[self._phase]
        names = enabled_dimension_names(self._rubric_config)
        return {"success": 1.0, **{name: 1.0 for name in names},
                "normalizer": float(1 + len(names))}

    async def get_current_rubric_config(self) -> dict:
        """Return current rubric config, waiting for any in-flight evolution to finish first."""
        if (
            self._pending_evolution_task is not None
            and not self._pending_evolution_task.done()
        ):
            try:
                await self._pending_evolution_task
            except Exception as e:
                logger.warning(f"[RubricsEvolver] pending evolution task raised: {e}")
        return self._rubric_config

    def get_metrics(self) -> dict:
        """Return dict of metrics for the training logger."""
        m: dict = {
            "rubrics/current_phase": float(self._phase),
            "rubrics/success_rate_ema": self._success_rate(),
            "rubrics/evolution_count": float(self._evolution_count),
            "rubrics/replaced_points": ",".join(self._last_replaced),
        }
        active_dim_names = enabled_dimension_names(self._rubric_config)
        for dim_name in (_PROGRESS_DIM, *self._deductive_dims):
            if dim_name not in active_dim_names:
                continue
            w = self.get_current_weights().get(dim_name, 0.0)
            m[f"rubrics/weight_{dim_name}"] = w
        for dim, pid_map in self._trigger_buf.items():
            for pid, buf in pid_map.items():
                if buf:
                    m[f"rubrics/trigger_rate/{dim}/{pid}"] = sum(buf) / len(buf)
        return m

    async def maybe_evolve(self, global_step: int) -> bool:
        """
        Schedule error-point evolution as a background task if conditions are met.
        Returns True if a task was scheduled, False if conditions not met or already running.

        The actual VLM call runs in the background; get_current_rubric_config() will
        await the task before the next scoring round, so scoring always uses a stable config.
        """
        # Don't start a second evolution while one is already running
        if (
            self._pending_evolution_task is not None
            and not self._pending_evolution_task.done()
        ):
            return False
        if self._phase < self.min_phase_for_evolution:
            return False
        if global_step - self._last_evolution_step < self.evolution_interval:
            return False
        if len(self._fail_pool) < self.min_fail_episodes:
            return False
        if not self._succ_pool:
            return False

        fill_slots = self._find_fill_slots() if self.fill_missing_points else []
        evolution_mode = "fill" if fill_slots else "replace"
        if fill_slots:
            item_count = min(len(fill_slots), len(self._fail_pool), len(self._succ_pool))
            if item_count <= 0:
                return False
            items = fill_slots[:item_count]
        else:
            items = self._find_candidates()
            if not items:
                return False
            item_count = len(items)

        # Successful references are ranked by the actual reward computed by the
        # judge. Failures and candidate validation use the recent episode window.
        recent = list(self._recent_episodes)
        fail_eps = [ep for ep in recent if ep["success"] == 0.0 and ep.get("key_frames")]
        succ_eps = sorted(
            (ep for ep in recent if ep["success"] == 1.0 and ep.get("key_frames")),
            key=lambda ep: ep.get("rubric_reward", 0.0), reverse=True,
        )
        if len(fail_eps) < max(2, self.min_fail_episodes) or not succ_eps:
            return False
        fail_eps = fail_eps[-self.comparison_pair_count:]
        succ_eps = succ_eps[:self.comparison_pair_count]
        # One successful reference can ground several distinct failed videos.
        succ_eps = [succ_eps[i % len(succ_eps)] for i in range(len(fail_eps))]

        self._pending_evolution_task = asyncio.create_task(
            self._run_evolution_task(items, fail_eps, succ_eps, global_step, evolution_mode)
        )
        logger.info(
            f"[RubricsEvolver] step={global_step} evolution task scheduled "
            f"(mode={evolution_mode}, items={item_count})"
        )
        return True

    async def _run_evolution_task(
        self,
        items: list[dict],
        fail_eps: list[dict],
        succ_eps: list[dict],
        global_step: int,
        mode: str,
    ) -> None:
        """Background coroutine: call VLM, apply replacements, update state."""
        self._selection_evidence = []
        if mode == "fill":
            changes = await self._run_fill(items, fail_eps, succ_eps)
        else:
            changes = await self._run_replacement(items, fail_eps, succ_eps)
        if not changes:
            return
        self._last_replaced = changes
        self._last_evolution_step = global_step
        self._evolution_count += 1
        self._save_snapshot(global_step)
        logger.info(
            f"[RubricsEvolver] step={global_step} evolution #{self._evolution_count} "
            f"(mode={mode}): {changes}"
        )

    def state_dict(self) -> dict:
        return {
            "phase": self._phase,
            "candidate_phase": self._candidate_phase,
            "hysteresis_counter": self._hysteresis_counter,
            "last_evolution_step": self._last_evolution_step,
            "evolution_count": self._evolution_count,
            "success_buf": list(self._success_buf),
            "rubric_config": _deep_copy(self._rubric_config),
            "trigger_buffers": {dim: {pid: list(buf) for pid, buf in points.items()}
                                for dim, points in self._trigger_buf.items()},
            "next_point_idx": dict(self._next_point_idx),
        }

    def load_state_dict(self, state: dict) -> None:
        self._phase = state.get("phase", 1)
        self._candidate_phase = state.get("candidate_phase", 1)
        self._hysteresis_counter = state.get("hysteresis_counter", 0)
        self._last_evolution_step = state.get("last_evolution_step", -(self.evolution_interval + 1))
        self._evolution_count = state.get("evolution_count", 0)
        self._success_buf.clear()
        for v in state.get("success_buf", []):
            self._success_buf.append(v)
        if "rubric_config" in state:
            self._rubric_config = _deep_copy(state["rubric_config"])
            self._deductive_dims = _active_deductive_dims(self._rubric_config)
            self._rebuild_next_point_idx()
            self._rebuild_trigger_buf()
            for dim, points in state.get("trigger_buffers", {}).items():
                for pid, values in points.items():
                    if pid in self._trigger_buf.get(dim, {}):
                        self._trigger_buf[dim][pid].extend(bool(v) for v in values)
            for dim, next_id in state.get("next_point_idx", {}).items():
                self._next_point_idx[dim] = max(self._next_point_idx.get(dim, 1), next_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _success_rate(self) -> float:
        if not self._success_buf:
            return 0.0
        return sum(self._success_buf) / len(self._success_buf)

    def _update_phase(self) -> None:
        """Advance phase with hysteresis (monotone — never decreases)."""
        rate = self._success_rate()
        if rate >= self._high_thresh:
            target = 3
        elif rate >= self._low_thresh:
            target = 2
        else:
            target = 1

        # Only consider advancing, not retreating
        target = max(target, self._phase)

        if target != self._candidate_phase:
            self._candidate_phase = target
            self._hysteresis_counter = 0
        else:
            self._hysteresis_counter += 1

        if (
            self._candidate_phase > self._phase
            and self._hysteresis_counter >= self.hysteresis
        ):
            logger.info(
                f"[RubricsEvolver] Phase {self._phase} → {self._candidate_phase} "
                f"(success_rate={rate:.3f})"
            )
            self._phase = self._candidate_phase
            self._hysteresis_counter = 0

    def _rebuild_trigger_buf(self) -> None:
        """Rebuild trigger buffers from current rubric config."""
        self._trigger_buf = {}
        for dim in self._deductive_dims:
            self._trigger_buf[dim] = {}
            dim_cfg = self._rubric_config.get("dimensions", {}).get(dim, {})
            for pt in dim_cfg.get("points", []):
                self._trigger_buf[dim][pt["id"]] = deque(maxlen=self.window_size)

    def _rebuild_next_point_idx(self) -> None:
        """Track the next monotonically increasing point id per dimension."""
        self._next_point_idx = {}
        for dim in self._deductive_dims:
            prefix = _DIM_ID_PREFIX[dim]
            max_idx = 0
            dim_cfg = self._rubric_config.get("dimensions", {}).get(dim, {})
            for pt in dim_cfg.get("points", []):
                pid = str(pt.get("id", ""))
                match = re.fullmatch(rf"{prefix}_(\d+)", pid)
                if match:
                    max_idx = max(max_idx, int(match.group(1)))
            self._next_point_idx[dim] = max_idx + 1

    def _assign_new_point_id(self, dim: str, point: dict) -> dict:
        """Overwrite any model-supplied id with the next monotonic id for this dim."""
        next_idx = self._next_point_idx.get(dim, 1)
        self._next_point_idx[dim] = next_idx + 1
        return {
            "id": f"{_DIM_ID_PREFIX[dim]}_{next_idx}",
            "description": point.get("description", ""),
        }

    def _find_fill_slots(self) -> list[dict]:
        """
        Return one slot per missing point until every deductive dimension reaches
        target_points_per_dimension. Slots are interleaved across dimensions.
        """
        missing_by_dim = {
            dim: max(
                0,
                self.target_points_per_dimension
                - len(self._rubric_config.get("dimensions", {}).get(dim, {}).get("points", [])),
            )
            for dim in self._deductive_dims
        }
        slots: list[dict] = []
        while any(missing_by_dim.values()):
            for dim in self._deductive_dims:
                if missing_by_dim[dim] <= 0:
                    continue
                slots.append({"dim": dim})
                missing_by_dim[dim] -= 1
        return slots

    def _find_candidates(self) -> list[dict]:
        """
        Return up to replace_per_evolution error points with the lowest
        trigger rates (below mastered_threshold).
        Each item: {"dim": str, "point": dict, "trigger_rate": float}
        """
        scored: list = []
        for dim in self._deductive_dims:
            dim_cfg = self._rubric_config.get("dimensions", {}).get(dim, {})
            for pt in dim_cfg.get("points", []):
                buf = self._trigger_buf.get(dim, {}).get(pt["id"], deque())
                if not buf:
                    continue
                rate = sum(buf) / len(buf)
                if rate < self.mastered_threshold:
                    scored.append({"dim": dim, "point": pt, "trigger_rate": rate})

        self._rng.shuffle(scored)
        scored.sort(key=lambda x: x["trigger_rate"])
        return scored if self.replace_per_evolution is None else scored[: self.replace_per_evolution]

    async def _run_fill(
        self,
        fill_slots: list[dict],
        fail_eps: list[dict],
        succ_eps: list[dict],
    ) -> list[str]:
        """
        Generate additional points for dimensions that have not yet reached the
        target point count.
        """
        added: list[str] = []
        episode_pairs = _build_episode_pairs(fail_eps, succ_eps)
        if not episode_pairs:
            return added

        for idx, slot in enumerate(fill_slots[: len(episode_pairs)]):
            dim = slot["dim"]
            dim_cfg = self._rubric_config.get("dimensions", {}).get(dim, {})
            all_points = dim_cfg.get("points", [])
            fail_ep, succ_ep = episode_pairs[idx]
            fail_frames = fail_ep.get("key_frames", [])
            succ_frames = succ_ep.get("key_frames", [])
            if not fail_frames or not succ_frames:
                continue

            new_pt = await self.scorer.generate_additional_point(
                task_description=self._rubric_config.get("task", ""),
                dim=dim,
                all_points=all_points,
                fail_frames=fail_frames,
                succ_frames=succ_frames,
                max_frames_per_video=self.max_frames_per_video,
            )
            if new_pt is None:
                continue
            new_pt = self._assign_new_point_id(dim, new_pt)

            pts_list = dim_cfg.setdefault("points", [])
            pts_list.append(new_pt)
            self._trigger_buf[dim][new_pt["id"]] = deque(maxlen=self.window_size)
            added.append(f"{dim}/+{new_pt['id']}")

        return added

    async def _run_replacement(
        self,
        candidates: list[dict],
        fail_eps: list[dict],
        succ_eps: list[dict],
    ) -> list[str]:
        """
        For each candidate, call VLM to generate a replacement, then apply it.
        Returns list of "dim/old_id→new_id" strings for logging.
        """
        replaced: list[str] = []
        episode_pairs = _build_episode_pairs(fail_eps, succ_eps)
        if not episode_pairs:
            return replaced

        for cand in candidates:
            dim = cand["dim"]
            dim_cfg = self._rubric_config.get("dimensions", {}).get(dim, {})
            all_points = dim_cfg.get("points", [])
            old_id = cand["point"]["id"]
            retained = [p for p in all_points if p["id"] != old_id]
            proposals = await asyncio.gather(*[
                self.scorer.generate_replacement_point(
                    task_description=self._rubric_config.get("task", ""),
                    dim=dim, all_points=retained, candidate=cand["point"],
                    fail_frames=fail_ep.get("key_frames", []),
                    succ_frames=succ_ep.get("key_frames", []),
                    max_frames_per_video=self.max_frames_per_video,
                ) for fail_ep, succ_ep in episode_pairs
            ])
            # Assign IDs before filtering. Equal descriptions from different
            # pairs are separate evidence and must survive until aggregation.
            evidence = [
                {"pair_id": f"pair_{idx}", "description": p["description"]}
                for idx, p in enumerate(proposals, 1) if p is not None
            ]
            if not evidence:
                continue
            selected = await self.scorer.select_replacement_point(
                task_description=self._rubric_config.get("task", ""),
                dim=dim, all_points=retained, proposals=evidence,
            )
            if selected is None:
                continue
            new_pt = self._assign_new_point_id(dim, selected)
            self._selection_evidence.append({
                "dimension": dim, "old_id": old_id, "new_id": new_pt["id"],
                "candidates": evidence, "selected": selected,
            })
            pts_list = dim_cfg.setdefault("points", [])
            for i, pt in enumerate(pts_list):
                if pt["id"] == old_id:
                    pts_list[i] = new_pt
                    # Reset trigger buffer
                    self._trigger_buf[dim].pop(old_id, None)
                    self._trigger_buf[dim][new_pt["id"]] = deque(maxlen=self.window_size)
                    replaced.append(f"{dim}/{old_id}→{new_pt['id']}")
                    break

        return replaced

    def _save_snapshot(self, global_step: int) -> None:
        try:
            # Keep snapshots isolated by stable task key.  MetaWorld has no
            # numeric task id in its rubric files and several tasks can share
            # the same natural-language description, so a global task_<id>
            # filename would overwrite unrelated evolutions.
            raw_task_key = self._rubric_config.get("task_key")
            task_key = str(
                raw_task_key or self._rubric_config.get("task_id", "unknown")
            ).strip().replace("-", "_")
            safe_task_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_key) or "unknown"
            filename = (
                f"{safe_task_key}_step{global_step:06d}.json"
                if raw_task_key
                else f"task_{safe_task_key}_step{global_step:06d}.json"
            )
            for snapshot_dir in (self.snapshot_dir, self.log_snapshot_dir):
                if not snapshot_dir:
                    continue
                task_snapshot_dir = (
                    os.path.join(snapshot_dir, safe_task_key) if raw_task_key else snapshot_dir
                )
                os.makedirs(task_snapshot_dir, exist_ok=True)
                path = os.path.join(task_snapshot_dir, filename)
                with open(path, "w") as f:
                    snapshot = dict(self._rubric_config)
                    if self._selection_evidence:
                        snapshot["selection_evidence"] = self._selection_evidence
                    json.dump(snapshot, f, indent=2)
        except Exception as e:
            logger.warning(f"[RubricsEvolver] snapshot save failed: {e}")
