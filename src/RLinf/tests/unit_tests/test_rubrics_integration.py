# ruff: noqa: D103
"""
Integration test for rubrics VLM scoring against real API.
Legacy protocol smoke tests using synthetic images, not a paper-quality evaluation.
Requires RUN_VLM_INTEGRATION=1 and VLM_API_KEY; optional VLM_API_BASE/VLM_MODEL.

Run:
    cd tests/unit_tests && pytest test_rubrics_integration.py -v -s
"""

import asyncio
import json
import sys
import types
import os

# bypass rlinf.algorithms __init__.py (pulls in DTensor etc.)
_RLINF_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
for _name, _subpath in [
    ("rlinf.algorithms", "rlinf/algorithms"),
    ("rlinf.algorithms.rewards", "rlinf/algorithms/rewards"),
]:
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__path__ = [os.path.join(_RLINF_ROOT, _subpath)]
        _m.__package__ = _name
        sys.modules[_name] = _m

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_VLM_INTEGRATION") != "1" or not os.environ.get("VLM_API_KEY"),
    reason="Real VLM integration requires RUN_VLM_INTEGRATION=1 and VLM_API_KEY",
)
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Config from yaml (read directly to avoid hydra dependency in test)
# ---------------------------------------------------------------------------
_YAML_PATH = os.path.join(
    _RLINF_ROOT,
    "examples/embodiment/config/libero_goal_grpo_openpi_rubrics.yaml",
)
_RUBRICS_DIR = os.path.join(_RLINF_ROOT, "rubrics_configs")

def _load_api_config():
    """Parse only the rubrics block from the yaml (minimal parser)."""
    import yaml
    with open(_YAML_PATH) as f:
        cfg = yaml.safe_load(f)
    config = cfg.get("rubrics", {})
    config["vlm_api_key"] = os.environ["VLM_API_KEY"]
    config["vlm_api_base"] = os.environ.get("VLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    config["vlm_model"] = os.environ.get("VLM_MODEL", "qwen3.7-plus")
    return config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dummy_frames(n: int = 4, size: int = 128) -> list:
    """Return n random PIL images (simulate key frames)."""
    return [Image.fromarray(np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)) for _ in range(n)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestVLMScorerIntegration:
    @pytest.fixture(autouse=True)
    def load_scorer(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer
        cfg = _load_api_config()
        self.scorer = VLMScorer(
            api_base=cfg["vlm_api_base"],
            api_key=cfg["vlm_api_key"],
            model=cfg["vlm_model"],
            timeout=float(cfg.get("timeout", 30.0)),
            temperature=float(cfg.get("temperature", 0.0)),
            max_tokens=int(cfg.get("max_tokens", 256)),
        )
        self.scorer.load_rubric_configs(_RUBRICS_DIR)

    def test_rubric_configs_loaded(self):
        """Rubric configs for task 6 should be loaded from rubrics_configs/."""
        assert len(self.scorer.rubric_configs) > 0, "No rubric configs loaded"
        task_desc = "put the cream cheese in the bowl"
        assert task_desc in self.scorer.rubric_configs, (
            f"Expected task '{task_desc}' in rubric_configs. "
            f"Available: {list(self.scorer.rubric_configs.keys())}"
        )
        print(f"\n[OK] Loaded {len(self.scorer.rubric_configs)} rubric configs")

    def test_score_async_success_episode(self):
        """Call real VLM API with dummy frames for a 'success' episode."""
        task_desc = "put the cream cheese in the bowl"
        rubric_config = self.scorer.rubric_configs[task_desc]
        frames = _make_dummy_frames(n=4)

        scores = asyncio.run(self.scorer.score_async(frames, task_desc, rubric_config))

        print(f"\n[VLM response] scores: {scores}")
        assert scores is not None, "VLM returned None (fallback triggered) — check API/model"
        assert set(scores.keys()) >= {"task_progress", "smoothness", "manipulation_quality", "safety"}
        for k, v in scores.items():
            assert 0.0 <= v <= 1.0, f"Score {k}={v} out of [0,1]"

    def test_fuse_reward_from_real_scores(self):
        """Score a dummy episode then fuse the reward."""
        task_desc = "put the cream cheese in the bowl"
        rubric_config = self.scorer.rubric_configs[task_desc]
        frames = _make_dummy_frames(n=4)

        scores = asyncio.run(self.scorer.score_async(frames, task_desc, rubric_config))
        if scores is None:
            pytest.skip("VLM API returned None — cannot test fuse_reward")

        reward_success = self.scorer.fuse_reward(scores, success=1.0)
        reward_fail    = self.scorer.fuse_reward(scores, success=0.0)

        print(f"\n[fuse_reward] success={reward_success:.4f}  fail={reward_fail:.4f}")
        assert 0.0 <= reward_success <= 1.0
        assert 0.0 <= reward_fail    <= 1.0
        assert reward_success > reward_fail, (
            "Success reward should be higher than fail reward (success weight=1.0)"
        )

    def test_processor_with_real_api(self):
        """End-to-end: RubricsRewardProcessor with real VLM on a mock rollout_batch."""
        from unittest.mock import MagicMock
        from rlinf.algorithms.rewards.rubrics.processor import RubricsRewardProcessor

        T, B, C = 5, 1, 1
        rewards = torch.zeros(T, B, C)
        terminations = torch.zeros(T, B, C, dtype=torch.bool)
        truncations  = torch.zeros(T, B, C, dtype=torch.bool)
        terminations[3, 0, -1] = True  # episode ends at t=3 with success

        main_images = torch.randint(0, 256, (T, B, 128, 128, 3), dtype=torch.uint8)

        rollout_batch = {
            "rewards": rewards,
            "terminations": terminations,
            "truncations": truncations,
            "task_ids": torch.tensor([6], dtype=torch.int32),
            "forward_inputs": {"main_images": main_images},
            "high_freq_episode_clips": [{"env_id": 0, "start_t": 0, "end_t": 3,
                "task_id": 6, "task_description": "put the cream cheese in the bowl",
                "success": 1.0, "fps": 4, "frames": main_images[:4, 0]}],
        }

        cfg = MagicMock()
        cfg.env.train.task_suite_name = "libero_goal"
        cfg.rubrics.get = MagicMock(side_effect=lambda k, default=None: {
            "frame_interval": 5,
            "max_frames": 4,
            "save_log": False,
            "log_dir": "/tmp/rubrics_integration",
            "save_every_n_steps": 999999,
            "video_fps": 4,
            "temperature": 0.0,
            "max_tokens": 256,
        }.get(k, default))

        proc = RubricsRewardProcessor(cfg, self.scorer)
        result = asyncio.run(proc.process(rollout_batch, global_step=0))

        reward_at_termination = float(result["rewards"][3, 0, -1])
        fallback_rate = result["rubrics/fallback_rate"]

        print(f"\n[processor] reward@termination={reward_at_termination:.4f}  fallback_rate={fallback_rate:.2f}")

        assert 0.0 <= reward_at_termination <= 1.0, f"Reward {reward_at_termination} out of range"
        # all other positions should remain 0
        assert float(result["rewards"][0, 0, -1]) == 0.0
        assert float(result["rewards"][4, 0, -1]) == 0.0

        assert fallback_rate == 0.0, "VLM API failed; processor only used fallback"
