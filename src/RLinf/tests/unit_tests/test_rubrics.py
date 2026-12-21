# ruff: noqa: D103
"""
Unit tests for rubrics-as-reward components.
No VLM API calls required - all external calls are mocked.

Run:
    cd tests/unit_tests && pytest test_rubrics.py -v
"""

import asyncio
import json
import sys
import time
import types
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

# rlinf/algorithms/__init__.py pulls in modules that need a specific torch build
# (e.g. DTensor). Pre-register stubs with correct __path__ so Python can still
# locate subpackages on disk without executing the problematic __init__.py.
import os as _os
_RLINF_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../.."))

for _name, _subpath in [
    ("rlinf.algorithms", "rlinf/algorithms"),
    ("rlinf.algorithms.rewards", "rlinf/algorithms/rewards"),
]:
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__path__ = [_os.path.join(_RLINF_ROOT, _subpath)]
        _m.__package__ = _name
        sys.modules[_name] = _m


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_rollout_batch(T: int, B: int, C: int = 1):
    """Build a minimal rollout_batch dict."""
    rewards = torch.zeros(T, B, C)
    terminations = torch.zeros(T, B, C, dtype=torch.bool)
    truncations = torch.zeros(T, B, C, dtype=torch.bool)
    # main_images: uint8 [T, B, H, W, 3]
    main_images = torch.randint(0, 256, (T, B, 64, 64, 3), dtype=torch.uint8)
    return {
        "rewards": rewards,
        "terminations": terminations,
        "truncations": truncations,
        "forward_inputs": {"main_images": main_images},
    }


def make_episode_clip(
    env_id: int,
    end_t: int,
    success: float,
    frames: Optional[torch.Tensor] = None,
    success_once: Optional[bool] = None,
    success_at_end: Optional[bool] = None,
):
    """Build a completed high-frequency episode clip for RubricsRewardProcessor."""
    if frames is None:
        frames = torch.randint(0, 256, (3, 64, 64, 3), dtype=torch.uint8)
    clip = {
        "env_id": env_id,
        "end_t": end_t,
        "success": success,
        "task_id": 6,
        "task_description": "put the cream cheese in the bowl",
        "frames": frames,
        "fps": 4,
    }
    if success_once is not None:
        clip["success_once"] = success_once
    if success_at_end is not None:
        clip["success_at_end"] = success_at_end
    return clip


def make_mock_scorer(scores: Optional[dict] = None):
    """Return a VLMScorer mock that returns fixed scores (or None for fallback)."""
    scorer = MagicMock()
    scorer.api_mode = "openai"
    scorer.rubric_configs = {
        "put the cream cheese in the bowl": {"dimensions": {}}
    }
    scorer.score_async = AsyncMock(return_value=scores)
    scorer.fuse_reward = MagicMock(side_effect=lambda s, success, weights=None: (
        1.0 * success
        + 0.4 * s.get("task_progress", 0.0)
        + 0.2 * s.get("smoothness", 0.0)
        + 0.2 * s.get("manipulation_quality", 0.0)
        + 0.2 * s.get("safety", 0.0)
    ) / 2.0)
    return scorer


def make_processor(scorer, task_suite_name="libero_goal", rubrics_overrides=None):
    """Build a RubricsRewardProcessor with a mock config."""
    from rlinf.algorithms.rewards.rubrics.processor import RubricsRewardProcessor

    rubrics_values = {
        "frame_interval": 5,
        "max_frames": 8,
        "save_log": False,
        "log_dir": "/tmp/rubrics_test",
        "save_every_n_steps": 999999,
        "video_fps": 4,
        "temperature": 0.0,
        "max_tokens": 256,
    }
    if rubrics_overrides:
        rubrics_values.update(rubrics_overrides)

    cfg = MagicMock()
    cfg.env.train.task_suite_name = task_suite_name
    cfg.rubrics.get = MagicMock(side_effect=lambda k, default=None: rubrics_values.get(k, default))

    proc = RubricsRewardProcessor(cfg, scorer)
    # patch _get_task_description to return a fixed string
    proc._get_task_description = MagicMock(
        return_value="put the cream cheese in the bowl"
    )
    return proc


# ===========================================================================
# 1. VLMScorer unit tests
# ===========================================================================

class TestVLMScorer:
    def test_load_rubric_configs(self, tmp_path):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        rubric = {
            "task": "put the cream cheese in the bowl",
            "task_id": 6,
            "dimensions": {
                "task_progress": {"scale": [0, 1], "description": "...", "anchors": {}},
                "smoothness": {"scale": [0, 1], "description": "...", "anchors": {}},
                "manipulation_quality": {"scale": [0, 1], "description": "...", "anchors": {}},
                "safety": {"scale": [0, 1], "description": "...", "anchors": {}},
            },
        }
        (tmp_path / "libero_goal_task_6.json").write_text(json.dumps(rubric))

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        scorer.load_rubric_configs(str(tmp_path))

        assert "put the cream cheese in the bowl" in scorer.rubric_configs
        assert scorer.rubric_configs["put the cream cheese in the bowl"]["task_id"] == 6

    def test_load_rubric_configs_applies_global_enabled_dimensions(self, tmp_path):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        rubric = {
            "task": "put the cream cheese in the bowl",
            "task_id": 6,
            "dimensions": {
                "task_progress": {"description": "...", "anchors": {}},
                "smoothness": {"description": "...", "anchors": {}},
                "safety": {"description": "...", "anchors": {}},
            },
        }
        (tmp_path / "libero_goal_task_6.json").write_text(json.dumps(rubric))

        scorer = VLMScorer(
            api_base="http://fake",
            api_key="fake",
            model="fake",
            enabled_dimensions=["task_progress", "safety"],
        )
        scorer.load_rubric_configs(str(tmp_path))
        loaded = scorer.rubric_configs["put the cream cheese in the bowl"]

        assert loaded["enabled_dimensions"] == ["task_progress", "safety"]
        assert scorer._score_keys_for_config(loaded) == ["task_progress", "safety"]

    def test_fuse_reward_success(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        scores = {
            "task_progress": 1.0,
            "smoothness": 1.0,
            "manipulation_quality": 1.0,
            "safety": 1.0,
        }
        reward = scorer.fuse_reward(scores, success=1.0)
        # (1.0 + 0.4 + 0.2 + 0.2 + 0.2) / 2.0 = 2.0 / 2.0 = 1.0
        assert abs(reward - 1.0) < 1e-6

    def test_fuse_reward_failure(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        scores = {"task_progress": 0.0, "smoothness": 0.0, "manipulation_quality": 0.0, "safety": 0.0}
        reward = scorer.fuse_reward(scores, success=0.0)
        assert abs(reward - 0.0) < 1e-6

    def test_fuse_reward_range(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        scores = {"task_progress": 0.8, "smoothness": 0.7, "manipulation_quality": 0.9, "safety": 1.0}
        reward = scorer.fuse_reward(scores, success=1.0)
        assert 0.0 <= reward <= 1.0

    def test_build_prompt_contains_task(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        rubric_config = {
            "dimensions": {
                "task_progress": {"description": "some desc", "anchors": {"0.0": "bad", "1.0": "good"}},
                "smoothness": {"description": "smooth desc", "anchors": {}},
                "manipulation_quality": {"description": "manip desc", "anchors": {}},
                "safety": {"description": "safety desc", "anchors": {}},
            }
        }
        system_prompt, user_prompt = scorer.build_prompt("put the cream cheese in the bowl", rubric_config)
        assert "put the cream cheese in the bowl" in user_prompt
        assert "task_progress" in user_prompt
        assert "JSON" in system_prompt

    def test_batch_chat_client_and_extra_body(self):
        from rlinf.algorithms.rewards.rubrics import vlm_scorer as scorer_mod
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import (
            VLMScorer,
            body_for_openai_sdk,
        )

        created = {}

        class FakeAsyncOpenAI:
            def __init__(self, **kwargs):
                created.update(kwargs)

        with patch.object(scorer_mod, "AsyncOpenAI", FakeAsyncOpenAI):
            scorer = VLMScorer(
                api_base="https://normal.example/v1",
                api_key="fake",
                model="qwen3.6-plus",
                batch_chat_base_url="https://batch.example/v1",
                batch_chat_timeout=1200.0,
                batch_chat_max_retries=0,
                vlm_extra_body={"enable_thinking": False},
            )
            scorer.batch_chat_client = None
            body = scorer.build_openai_chat_body(
                system_prompt="system",
                user_prompt="user",
                frames=[],
                send_as_video=False,
                video_fps=4,
            )
            scorer._ensure_batch_chat_client()

        assert body["enable_thinking"] is False
        assert "extra_body" not in body
        sdk_body = body_for_openai_sdk(body)
        assert "enable_thinking" not in sdk_body
        assert sdk_body["extra_body"] == {"enable_thinking": False}
        assert created["base_url"] == "https://batch.example/v1"
        assert created["timeout"] == 1200.0
        assert created["max_retries"] == 0

    def test_score_async_invalid_json_returns_none(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "not a json at all"
        scorer.client = MagicMock()
        scorer.client.chat.completions.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(scorer.score_async([], "task", {"dimensions": {"task_progress": {}}}))
        assert result is None

    def test_score_async_out_of_range_returns_none(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "task_progress": 1.5,  # out of [0,1]
            "smoothness": 0.5,
            "manipulation_quality": 0.5,
            "safety": 0.5,
        })
        scorer.client = MagicMock()
        scorer.client.chat.completions.create = AsyncMock(return_value=mock_response)

        rubric = {"dimensions": {k: {} for k in ["task_progress", "smoothness", "manipulation_quality", "safety"]}}
        result = asyncio.run(scorer.score_async([], "task", rubric))
        assert result is None

    def test_openai_video_payload_qwen_data_uri(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="qwen")
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=json.dumps({"subgoal_progress": 1.0})))
        ]
        scorer.client = MagicMock()
        scorer.client.chat.completions.create = AsyncMock(return_value=mock_response)
        rubric = {"dimensions": {"subgoal_progress": {}}}
        frames = [Image.new("RGB", (8, 8), "red")]

        with patch.object(scorer, "_frames_to_video_b64", return_value="VIDEO_B64"):
            result = asyncio.run(
                scorer.score_async(
                    frames, "task", rubric, send_as_video=True, video_fps=4
                )
            )

        assert result == {"subgoal_progress": 1.0}
        messages = scorer.client.chat.completions.create.await_args.kwargs["messages"]
        content = messages[1]["content"]
        assert content[0] == {
            "type": "video_url",
            "video_url": {"url": "data:video/mp4;base64,VIDEO_B64"},
        }
        assert content[-1]["type"] == "text"

    def test_openai_video_payload_glm_raw_base64(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(
            api_base="http://fake",
            api_key="fake",
            model="glm-4.6v",
            video_b64_raw=True,
        )
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=json.dumps({"subgoal_progress": 1.0})))
        ]
        scorer.client = MagicMock()
        scorer.client.chat.completions.create = AsyncMock(return_value=mock_response)
        rubric = {"dimensions": {"subgoal_progress": {}}}
        frames = [Image.new("RGB", (8, 8), "red")]

        with patch.object(scorer, "_frames_to_video_b64", return_value="VIDEO_B64"):
            asyncio.run(
                scorer.score_async(
                    frames, "task", rubric, send_as_video=True, video_fps=4
                )
            )

        messages = scorer.client.chat.completions.create.await_args.kwargs["messages"]
        content = messages[1]["content"]
        assert content[0] == {
            "type": "video_url",
            "video_url": {"url": "VIDEO_B64"},
        }

    def test_openai_video_payload_direct_field_includes_fps(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(
            api_base="http://fake",
            api_key="fake",
            model="direct-video-model",
            video_content_type="video",
            video_field_direct=True,
        )
        content = None
        with patch.object(scorer, "_frames_to_video_b64", return_value="VIDEO_B64"):
            content = scorer._build_openai_content(
                [Image.new("RGB", (8, 8), "red")],
                "prompt",
                send_as_video=True,
                video_fps=7,
            )

        assert content[0] == {
            "type": "video",
            "video": "data:video/mp4;base64,VIDEO_B64",
            "fps": 7,
        }
        assert content[-1] == {"type": "text", "text": "prompt"}

    def test_openai_video_support_false_falls_back_to_images(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(
            api_base="http://fake",
            api_key="fake",
            model="image-only-model",
            video_support=False,
        )
        frames = [Image.new("RGB", (8, 8), "red")]

        with patch.object(scorer, "_frames_to_video_b64") as video_mock:
            content = scorer._build_openai_content(
                frames, "prompt", send_as_video=True, video_fps=4
            )

        video_mock.assert_not_called()
        assert content[0]["type"] == "image_url"
        assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert content[-1] == {"type": "text", "text": "prompt"}

    def test_evolved_openai_video_uses_shared_payload_helper(self):
        from rlinf.algorithms.rewards.rubrics.vlm_scorer import VLMScorer

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="qwen")
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content='{"arm_summary": "ok"}'))
        ]
        scorer.client = MagicMock()
        scorer.client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(scorer, "_frames_to_video_b64", return_value="VIDEO_B64"):
            raw, reason = asyncio.run(
                scorer._call_evolved_openai(
                    [Image.new("RGB", (8, 8), "red")],
                    "system",
                    "user",
                    send_as_video=True,
                    video_fps=4,
                )
            )

        assert raw == '{"arm_summary": "ok"}'
        assert reason == ""
        messages = scorer.client.chat.completions.create.await_args.kwargs["messages"]
        content = messages[1]["content"]
        assert content[0] == {
            "type": "video_url",
            "video_url": {"url": "data:video/mp4;base64,VIDEO_B64"},
        }


# ===========================================================================
# 2. RubricsRewardProcessor unit tests
# ===========================================================================

class TestRubricsRewardProcessor:

    def test_single_episode_termination_reward_overwrite(self):
        """Termination at end_t=3, env_id=0: rewards[3,0,-1] should be rubric_reward."""
        T, B, C = 5, 2, 1
        batch = make_rollout_batch(T, B, C)
        batch["terminations"][3, 0, -1] = True
        batch["task_ids"] = torch.tensor([6, 6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [make_episode_clip(0, 3, 1.0)]

        scores = {"task_progress": 0.8, "smoothness": 0.7, "manipulation_quality": 0.9, "safety": 1.0}
        scorer = make_mock_scorer(scores)
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        rewards = result["rewards"]

        expected = scorer.fuse_reward(scores, success=1.0)
        assert abs(float(rewards[3, 0, -1]) - expected) < 1e-5
        # other positions should remain 0
        assert float(rewards[3, 1, -1]) == 0.0
        assert float(rewards[0, 0, -1]) == 0.0

    def test_truncation_episode_success_zero(self):
        """Truncation (not termination) → success=0, reward = fuse_reward(scores, 0)."""
        T, B, C = 5, 1, 1
        batch = make_rollout_batch(T, B, C)
        batch["truncations"][4, 0, -1] = True
        batch["task_ids"] = torch.tensor([6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [make_episode_clip(0, 4, 0.0)]

        scores = {"task_progress": 0.5, "smoothness": 0.5, "manipulation_quality": 0.5, "safety": 0.5}
        scorer = make_mock_scorer(scores)
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        rewards = result["rewards"]

        expected = scorer.fuse_reward(scores, success=0.0)
        assert abs(float(rewards[4, 0, -1]) - expected) < 1e-5

    def test_fallback_on_scorer_none(self):
        """When scorer returns None, reward falls back to success (0 or 1)."""
        T, B, C = 4, 1, 1
        batch = make_rollout_batch(T, B, C)
        batch["terminations"][2, 0, -1] = True
        batch["task_ids"] = torch.tensor([6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [make_episode_clip(0, 2, 1.0)]

        scorer = make_mock_scorer(None)  # VLM failure
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        rewards = result["rewards"]

        # fallback: reward = success = 1.0 (termination)
        assert abs(float(rewards[2, 0, -1]) - 1.0) < 1e-5
        assert result["rubrics/fallback_rate"] == 1.0

    def test_clip_success_once_is_used_for_rubrics_success(self):
        """Rubrics success should match env success_once when endpoint success is narrower."""
        T, B, C = 3, 1, 1
        batch = make_rollout_batch(T, B, C)
        batch["task_ids"] = torch.tensor([6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [
            make_episode_clip(
                0,
                2,
                0.0,
                success_once=True,
                success_at_end=False,
            )
        ]

        scores = {"task_progress": 0.0, "smoothness": 0.0, "manipulation_quality": 0.0, "safety": 0.0}
        scorer = make_mock_scorer(scores)
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))

        assert abs(float(result["rewards"][2, 0, -1]) - 0.5) < 1e-5
        scorer.fuse_reward.assert_called_once_with(scores, 1.0, weights=None)

    def test_fallback_rate_partial(self):
        """2 episodes, 1 fallback → fallback_rate = 0.5."""
        T, B, C = 5, 2, 1
        batch = make_rollout_batch(T, B, C)
        batch["terminations"][2, 0, -1] = True  # env 0: success
        batch["terminations"][3, 1, -1] = True  # env 1: success
        batch["task_ids"] = torch.tensor([6, 6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [
            make_episode_clip(0, 2, 1.0),
            make_episode_clip(1, 3, 1.0),
        ]

        call_count = [0]
        async def mock_score(*args, **kwargs):
            call_count[0] += 1
            return {"task_progress": 0.9, "smoothness": 0.8, "manipulation_quality": 0.9, "safety": 1.0} if call_count[0] == 1 else None

        scorer = make_mock_scorer()
        scorer.score_async = mock_score
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        assert abs(result["rubrics/fallback_rate"] - 0.5) < 1e-5

    def test_multiple_episodes_per_env_auto_reset(self):
        """auto_reset: env 0 has 2 episodes (termination at t=1 and t=3)."""
        T, B, C = 5, 1, 1
        batch = make_rollout_batch(T, B, C)
        batch["terminations"][1, 0, -1] = True
        batch["terminations"][3, 0, -1] = True
        batch["task_ids"] = torch.tensor([6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [
            make_episode_clip(0, 1, 1.0),
            make_episode_clip(0, 3, 1.0),
        ]

        scores = {"task_progress": 1.0, "smoothness": 1.0, "manipulation_quality": 1.0, "safety": 1.0}
        scorer = make_mock_scorer(scores)
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        rewards = result["rewards"]
        expected = scorer.fuse_reward(scores, success=1.0)

        assert abs(float(rewards[1, 0, -1]) - expected) < 1e-5
        assert abs(float(rewards[3, 0, -1]) - expected) < 1e-5
        assert scorer.score_async.call_count == 2

    def test_no_episodes_no_change(self):
        """No termination or truncation: rewards unchanged, fallback_rate=1.0."""
        T, B, C = 4, 2, 1
        batch = make_rollout_batch(T, B, C)
        original_rewards = batch["rewards"].clone()

        scorer = make_mock_scorer()
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        assert torch.allclose(result["rewards"], original_rewards)
        assert result["rubrics/fallback_rate"] == 1.0

    def test_no_main_images_triggers_fallback(self):
        """No images available → key_frames empty → fallback."""
        T, B, C = 3, 1, 1
        batch = make_rollout_batch(T, B, C)
        # remove images
        batch["forward_inputs"] = {}
        batch["terminations"][2, 0, -1] = True
        batch["task_ids"] = torch.tensor([6], dtype=torch.int32)
        batch["high_freq_episode_clips"] = [
            make_episode_clip(0, 2, 1.0, frames=torch.empty((0, 64, 64, 3), dtype=torch.uint8))
        ]

        scorer = make_mock_scorer({"task_progress": 0.9, "smoothness": 0.9, "manipulation_quality": 0.9, "safety": 0.9})
        proc = make_processor(scorer)

        result = asyncio.run(proc.process(batch, global_step=0))
        # fallback since no frames → reward = success = 1.0
        assert abs(float(result["rewards"][2, 0, -1]) - 1.0) < 1e-5
        assert result["rubrics/fallback_rate"] == 1.0

    def test_pipeline_apply_maps_epoch_shard_local_indices(self):
        """pipeline writes env_id = epoch_idx * actor_raw_batch_size + shard_offset + local_env_id."""
        T, B, C = 4, 6, 1
        batch = make_rollout_batch(T, B, C)
        scorer = make_mock_scorer(
            {"task_progress": 1.0, "smoothness": 1.0, "manipulation_quality": 1.0, "safety": 1.0}
        )
        proc = make_processor(scorer)

        payloads = [
            {
                "epoch_idx": 0,
                "n_chunk_steps": 4,
                "shard_id": 10,
                "task_ids": torch.tensor([6, 6], dtype=torch.int32),
                "high_freq_episode_clips": [make_episode_clip(1, 2, 1.0)],
            },
            {
                "epoch_idx": 1,
                "n_chunk_steps": 4,
                "shard_id": 11,
                "task_ids": torch.tensor([6, 6], dtype=torch.int32),
                "high_freq_episode_clips": [make_episode_clip(0, 7, 1.0)],
            },
            {
                "epoch_idx": 2,
                "n_chunk_steps": 4,
                "shard_id": 10,
                "task_ids": torch.tensor([6, 6], dtype=torch.int32),
                "high_freq_episode_clips": [make_episode_clip(1, 10, 1.0)],
            },
        ]
        episodes = []
        for payload in payloads:
            episodes.extend(
                proc.build_episodes_from_clips(payload, validate_epoch=True)
            )

        scored = {
            "rubric_rewards": [0.25, 0.5, 0.75],
            "fallback_flags": [False, False, False],
            "scores_list": [{}, {}, {}],
            "triggered_list": [None, None, None],
            "fallback_reasons": ["", "", ""],
            "arm_summaries": [None, None, None],
        }
        result = asyncio.run(
            proc.apply_scored_rewards(
                batch,
                episodes,
                scored,
                global_step=0,
                actor_raw_batch_size=2,
                shard_env_offsets={10: 0, 11: 2},
                pipeline=True,
            )
        )

        assert float(result["rewards"][2, 1, -1]) == pytest.approx(0.25)
        assert float(result["rewards"][3, 4, -1]) == pytest.approx(0.5)
        assert float(result["rewards"][2, 5, -1]) == pytest.approx(0.75)

    def test_pipeline_immediate_log_uses_deterministic_key_and_ordered_jsonl(self, tmp_path):
        log_dir = tmp_path / "rubrics"
        scorer = make_mock_scorer(
            {"task_progress": 1.0, "smoothness": 1.0, "manipulation_quality": 1.0, "safety": 1.0}
        )
        proc = make_processor(
            scorer,
            rubrics_overrides={
                "save_log": True,
                "log_dir": str(log_dir),
                "save_every_n_steps": 1,
                "send_as_video": False,
                "pipeline_save_log_on_score_complete": True,
                "pipeline_ordered_scores_jsonl": True,
            },
        )

        payload = {
            "epoch_idx": 1,
            "stage_id": 0,
            "env_rank": 2,
            "split_idx": 0,
            "shard_id": 7,
            "n_chunk_steps": 4,
            "task_ids": torch.tensor([6, 6], dtype=torch.int32),
            "high_freq_episode_clips": [make_episode_clip(1, 6, 1.0)],
        }
        episodes = proc.build_episodes_from_clips(payload, validate_epoch=True)
        scored = {
            "rubric_rewards": [0.8],
            "fallback_flags": [False],
            "scores_list": [{"task_progress": 1.0}],
            "triggered_list": [None],
            "fallback_reasons": [""],
            "arm_summaries": [None],
        }

        records = proc.save_scored_episode_logs(
            episodes,
            scored,
            global_step=0,
            pipeline=True,
            actor_raw_batch_size=2,
            shard_env_offsets={7: 4},
            write_jsonl=False,
            evolver_update_deferred=True,
        )

        ep_key = "e1_st0_er2_sh7_le1_t6"
        score_path = (
            log_dir
            / "rubrics_log"
            / "step000000"
            / f"env7_ep{ep_key}"
            / "score.json"
        )
        assert score_path.exists()
        assert not (log_dir / "rubrics_log" / "scores.jsonl").exists()
        record = json.loads(score_path.read_text())
        assert record["episode_log_key"] == ep_key
        assert record["env_id"] == 7
        assert record["end_t"] == 2
        assert record["raw_end_t"] == 6
        assert record["success"] == 1.0
        assert record["success_once"] is True
        assert record["success_at_end"] is True
        assert record["evolver_update_deferred"] is True

        proc.append_score_records_jsonl(records)
        jsonl_path = log_dir / "rubrics_log" / "scores.jsonl"
        lines = jsonl_path.read_text().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["episode_log_key"] == ep_key

    def test_actor_local_rate_limiter_shared_across_concurrent_payloads(self):
        scorer = make_mock_scorer(
            {"task_progress": 1.0, "smoothness": 1.0, "manipulation_quality": 1.0, "safety": 1.0}
        )
        call_times = []

        async def score_async(*args, **kwargs):
            call_times.append(asyncio.get_running_loop().time())
            return {
                "task_progress": 1.0,
                "smoothness": 1.0,
                "manipulation_quality": 1.0,
                "safety": 1.0,
            }

        scorer.score_async = score_async
        proc = make_processor(
            scorer,
            rubrics_overrides={
                "scoring_batch_size": 2,
                "scoring_batch_interval_seconds": 0.05,
                "scoring_rate_limit_scope": "actor",
            },
        )

        episodes_a = [
            proc.build_episodes_from_clips([make_episode_clip(0, 0, 1.0)])[0],
            proc.build_episodes_from_clips([make_episode_clip(0, 0, 1.0)])[0],
        ]
        episodes_b = [
            proc.build_episodes_from_clips([make_episode_clip(0, 0, 1.0)])[0],
            proc.build_episodes_from_clips([make_episode_clip(0, 0, 1.0)])[0],
        ]

        async def run_two_payloads():
            return await asyncio.gather(
                proc.score_episodes(episodes_a),
                proc.score_episodes(episodes_b),
            )

        asyncio.run(run_two_payloads())

        assert len(call_times) == 4
        sorted_times = sorted(call_times)
        assert sorted_times[1] - sorted_times[0] < 0.04
        assert sorted_times[2] - sorted_times[0] >= 0.045

    def test_rate_limiter_does_not_gate_fallback_without_frames(self):
        scorer = make_mock_scorer(
            {"task_progress": 1.0, "smoothness": 1.0, "manipulation_quality": 1.0, "safety": 1.0}
        )
        proc = make_processor(
            scorer,
            rubrics_overrides={
                "scoring_batch_size": 1,
                "scoring_batch_interval_seconds": 10.0,
                "scoring_rate_limit_scope": "actor",
            },
        )
        empty_clip = make_episode_clip(
            0,
            0,
            1.0,
            frames=torch.empty((0, 64, 64, 3), dtype=torch.uint8),
        )
        episodes = proc.build_episodes_from_clips([empty_clip])

        start = time.monotonic()
        scored = asyncio.run(proc.score_episodes(episodes))
        elapsed = time.monotonic() - start

        assert elapsed < 0.5
        assert scored["fallback_flags"] == [True]
        assert not scorer.score_async.await_args_list

    def test_batch_file_output_jsonl_parses_out_of_order(self):
        from rlinf.algorithms.rewards.rubrics.batch_file_client import (
            parse_batch_output_jsonl,
        )

        text = "\n".join(
            [
                json.dumps(
                    {
                        "custom_id": "b",
                        "response": {
                            "status_code": 200,
                            "body": {"choices": [{"message": {"content": "{}"}}]},
                        },
                    }
                ),
                json.dumps(
                    {
                        "custom_id": "a",
                        "response": {
                            "status_code": 200,
                            "body": {"choices": [{"message": {"content": "{}"}}]},
                        },
                    }
                ),
                json.dumps({"custom_id": "c", "error": {"message": "bad"}}),
            ]
        )

        outputs, errors = parse_batch_output_jsonl(text)

        assert list(outputs) == ["b", "a"]
        assert set(errors) == {"c"}

    def test_score_episodes_batch_file_restores_episode_order_and_releases_token(
        self,
        tmp_path,
    ):
        from rlinf.algorithms.rewards.rubrics import processor as processor_mod
        from rlinf.algorithms.rewards.rubrics.batch_file_client import BatchFileResult

        scorer = make_mock_scorer()
        scorer.api_mode = "openai_batch_file"
        scorer.rubric_configs = {
            "put the cream cheese in the bowl": {
                "dimensions": {
                    "task_progress": {},
                    "smoothness": {},
                    "manipulation_quality": {},
                    "safety": {},
                }
            }
        }
        scorer.build_openai_classic_body = MagicMock(
            side_effect=lambda *args, **kwargs: {
                "model": "fake",
                "messages": [],
            }
        )
        scorer.openai_response_to_text = MagicMock(
            side_effect=lambda body: (
                body["choices"][0]["message"]["content"],
                "",
            )
        )
        scorer._parse_classic_response = MagicMock(
            side_effect=lambda raw, _rubric: (
                json.loads(raw),
                f"summary-{int(json.loads(raw)['task_progress'])}",
                "",
            )
        )
        scorer._ensure_openai_client = MagicMock(return_value=MagicMock())

        proc = make_processor(
            scorer,
            rubrics_overrides={
                "batch_file": {
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                    "poll_interval_seconds": 0.01,
                    "timeout_seconds": 1.0,
                    "save_jsonl_artifacts": False,
                    "artifact_dir": str(tmp_path),
                }
            },
        )
        episodes = [
            proc.build_episodes_from_clips([make_episode_clip(0, i, 1.0)])[0]
            for i in range(2)
        ]

        class FakeLimiter:
            def __init__(self):
                self.tokens = [{"slot": 0}]
                self.released = []

            def get(self, async_op=False):
                class Work:
                    async def async_wait(inner_self):
                        return self.tokens.pop()

                return Work()

            def put(self, token, async_op=False):
                self.released.append(token)

                class Work:
                    async def async_wait(inner_self):
                        return None

                return Work()

        async def fake_submit(self, requests, artifact_dir=None, queue_wait_seconds=0.0):
            outputs = {}
            for request in reversed(requests):
                index = int(request.custom_id.rsplit("_i", 1)[1])
                payload = {
                    "task_progress": float(index),
                    "smoothness": 1.0,
                    "manipulation_quality": 1.0,
                    "safety": 1.0,
                }
                outputs[request.custom_id] = {
                    "choices": [
                        {"message": {"content": json.dumps(payload)}}
                    ]
                }
            return BatchFileResult(status="completed", outputs=outputs)

        limiter = FakeLimiter()
        with patch.object(
            processor_mod.BatchFileClient,
            "submit_and_collect",
            fake_submit,
        ):
            scored = asyncio.run(
                proc.score_episodes(
                    episodes,
                    batch_limiter_channel=limiter,
                    batch_group_meta={"global_step": 1, "epoch_idx": 0},
                )
            )

        assert limiter.released == [{"slot": 0}]
        assert scored["fallback_flags"] == [False, False]
        assert scored["scores_list"][0]["task_progress"] == 0.0
        assert scored["scores_list"][1]["task_progress"] == 1.0
        assert scored["arm_summaries"] == ["summary-0", "summary-1"]

    def test_score_episodes_batch_file_releases_token_on_exception(self):
        from rlinf.algorithms.rewards.rubrics import processor as processor_mod

        scorer = make_mock_scorer()
        scorer.api_mode = "openai_batch_file"
        scorer.rubric_configs = {
            "put the cream cheese in the bowl": {
                "dimensions": {"task_progress": {}}
            }
        }
        scorer.build_openai_classic_body = MagicMock(return_value={"model": "fake"})
        scorer._ensure_openai_client = MagicMock(return_value=MagicMock())

        proc = make_processor(scorer)
        episodes = proc.build_episodes_from_clips([make_episode_clip(0, 0, 1.0)])

        class FakeLimiter:
            def __init__(self):
                self.released = []

            def get(self, async_op=False):
                class Work:
                    async def async_wait(inner_self):
                        return {"slot": 0}

                return Work()

            def put(self, token, async_op=False):
                self.released.append(token)

                class Work:
                    async def async_wait(inner_self):
                        return None

                return Work()

        async def boom(*args, **kwargs):
            raise RuntimeError("boom")

        limiter = FakeLimiter()
        with patch.object(
            processor_mod.BatchFileClient,
            "submit_and_collect",
            boom,
        ):
            scored = asyncio.run(
                proc.score_episodes(
                    episodes,
                    batch_limiter_channel=limiter,
                )
            )

        assert limiter.released == [{"slot": 0}]
        assert scored["fallback_flags"] == [True]
        assert scored["rubric_rewards"] == [1.0]
        assert scored["fallback_reasons"][0].startswith("batch_file_exception")

    def test_score_episodes_batch_chat_restores_order_and_fallbacks(self):
        scorer = make_mock_scorer()
        scorer.api_mode = "openai_batch_chat"
        scorer.batch_chat_base_url = "https://batch.example/v1"
        scorer.batch_chat_timeout = 60.0
        scorer.rubric_configs = {
            "put the cream cheese in the bowl": {
                "dimensions": {
                    "task_progress": {},
                    "smoothness": {},
                    "manipulation_quality": {},
                    "safety": {},
                }
            }
        }
        scorer.build_openai_classic_body = MagicMock(
            side_effect=lambda *_args, **_kwargs: {
                "model": "fake",
                "messages": [],
                "enable_thinking": False,
            }
        )
        scorer.openai_response_to_text = MagicMock(
            side_effect=lambda body: (
                body["choices"][0]["message"]["content"],
                "",
            )
        )
        scorer._parse_classic_response = MagicMock(
            side_effect=lambda raw, _rubric: (
                json.loads(raw),
                f"summary-{int(json.loads(raw)['task_progress'])}",
                "",
            )
        )

        class FakeCompletions:
            def __init__(self):
                self.calls = 0
                self.bodies = []

            async def create(self, **_body):
                self.calls += 1
                self.bodies.append(_body)
                if self.calls == 2:
                    raise RuntimeError("queued timeout")
                payload = {
                    "task_progress": 0.0,
                    "smoothness": 1.0,
                    "manipulation_quality": 1.0,
                    "safety": 1.0,
                }
                return {
                    "choices": [
                        {"message": {"content": json.dumps(payload)}}
                    ]
                }

        fake_completions = FakeCompletions()
        fake_client = MagicMock()
        fake_client.chat.completions = fake_completions
        scorer._ensure_batch_chat_client = MagicMock(return_value=fake_client)

        proc = make_processor(
            scorer,
            rubrics_overrides={
                "batch_chat": {
                    "timeout_seconds": 60.0,
                    "max_inflight_requests_per_actor": 1,
                }
            },
        )
        episodes = [
            proc.build_episodes_from_clips([make_episode_clip(0, i, 1.0)])[0]
            for i in range(2)
        ]

        scored = asyncio.run(proc.score_episodes(episodes))

        assert scored["fallback_flags"] == [False, True]
        assert scored["scores_list"][0]["task_progress"] == 0.0
        assert scored["scores_list"][1] is None
        assert scored["arm_summaries"] == ["summary-0", None]
        assert scored["fallback_reasons"][1].startswith("batch_chat_error")
        assert "enable_thinking" not in fake_completions.bodies[0]
        assert fake_completions.bodies[0]["extra_body"] == {"enable_thinking": False}


# ===========================================================================
# 3. embodied_io_struct task_ids propagation
# ===========================================================================

class TestTaskIdsInTrajectory:
    def test_task_ids_survives_to_trajectory(self):
        from rlinf.data.embodied_io_struct import EmbodiedRolloutResult

        result = EmbodiedRolloutResult(max_episode_length=10)
        result.task_ids = torch.tensor([3, 6], dtype=torch.int32)

        traj = result.to_trajectory()
        assert traj.task_ids is not None
        assert traj.task_ids.tolist() == [3, 6]

    def test_task_ids_splits_correctly(self):
        """to_splited_trajectories should split [B] task_ids on dim=0."""
        from rlinf.data.embodied_io_struct import EmbodiedRolloutResult
        import torch

        B = 4
        result = EmbodiedRolloutResult(max_episode_length=10)
        result.task_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        # need at least one T-shaped tensor so trajectories aren't empty
        result.rewards = [torch.zeros(B, 1) for _ in range(3)]  # T=3

        trajs = result.to_splited_trajectories(split_size=2)
        assert len(trajs) == 2
        assert trajs[0].task_ids.tolist() == [0, 1]
        assert trajs[1].task_ids.tolist() == [2, 3]

    def test_sized_trajectory_split_keeps_tensors_task_ids_and_clips_aligned(self):
        from rlinf.data.embodied_io_struct import EmbodiedRolloutResult

        B = 5
        result = EmbodiedRolloutResult(max_episode_length=10)
        result.task_ids = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        result.rewards = [torch.arange(B, dtype=torch.float32).unsqueeze(-1)]
        result.high_freq_episode_clips = [
            make_episode_clip(0, 0, 1.0),
            make_episode_clip(2, 0, 1.0),
            make_episode_clip(4, 0, 1.0),
        ]

        trajs = result.to_sized_trajectories([2, 3])

        assert trajs[0].task_ids.tolist() == [0, 1]
        assert trajs[1].task_ids.tolist() == [2, 3, 4]
        assert trajs[0].rewards.shape == (1, 2, 1)
        assert trajs[1].rewards.shape == (1, 3, 1)
        assert [clip["env_id"] for clip in trajs[0].high_freq_episode_clips] == [0]
        assert [clip["env_id"] for clip in trajs[1].high_freq_episode_clips] == [0, 2]

    def test_legacy_trajectory_split_uses_balanced_sizes_for_uneven_batch(self):
        from rlinf.data.embodied_io_struct import EmbodiedRolloutResult

        B = 5
        result = EmbodiedRolloutResult(max_episode_length=10)
        result.task_ids = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        result.rewards = [torch.zeros(B, 1)]
        result.high_freq_episode_clips = [
            make_episode_clip(0, 0, 1.0),
            make_episode_clip(2, 0, 1.0),
            make_episode_clip(4, 0, 1.0),
        ]

        trajs = result.to_splited_trajectories(split_size=2)

        assert trajs[0].task_ids.tolist() == [0, 1, 2]
        assert trajs[1].task_ids.tolist() == [3, 4]
        assert [clip["env_id"] for clip in trajs[0].high_freq_episode_clips] == [0, 2]
        assert [clip["env_id"] for clip in trajs[1].high_freq_episode_clips] == [1]

    def test_convert_trajectories_to_batch_cats_task_ids(self):
        """convert_trajectories_to_batch should cat [B] task_ids on dim=0."""
        from rlinf.data.embodied_io_struct import Trajectory, convert_trajectories_to_batch

        T, B = 3, 2
        def make_traj(task_ids_list):
            t = Trajectory()
            t.rewards = torch.zeros(T, B, 1)
            t.terminations = torch.zeros(T, B, 1, dtype=torch.bool)
            t.truncations = torch.zeros(T, B, 1, dtype=torch.bool)
            t.task_ids = torch.tensor(task_ids_list, dtype=torch.int32)
            return t

        batch = convert_trajectories_to_batch([make_traj([0, 1]), make_traj([2, 3])])
        assert "task_ids" in batch
        assert batch["task_ids"].tolist() == [0, 1, 2, 3]


# ===========================================================================
# 4. LiberoEnv task_ids_filter (import-level smoke test, no libero dependency)
# ===========================================================================

class TestLiberoEnvFilterSmoke:
    def test_compute_total_num_group_envs_with_filter(self):
        """
        Smoke-test _compute_total_num_group_envs with task_ids_filter.
        Uses a mock task_suite so libero doesn't need to be installed.
        """
        try:
            from rlinf.envs.libero.libero_env import LiberoEnv
        except ImportError:
            pytest.skip("libero not installed")

        # mock the whole LiberoEnv init except the method under test
        with patch.object(LiberoEnv, "__init__", lambda self, *a, **kw: None):
            env = LiberoEnv.__new__(LiberoEnv)

            # set up mock task_suite
            mock_suite = MagicMock()
            mock_suite.get_num_tasks.return_value = 3
            # task 0: 5 trials, task 1: 3 trials, task 2: 7 trials
            mock_suite.get_task_init_states.side_effect = lambda tid: [None] * [5, 3, 7][tid]
            env.task_suite = mock_suite

            # filter: only task 2
            env.task_ids_filter = [2]
            env._compute_total_num_group_envs()

            assert env.total_num_group_envs == 7
            assert env.trial_id_bins == [0, 0, 7]

    def test_compute_total_num_group_envs_no_filter(self):
        try:
            from rlinf.envs.libero.libero_env import LiberoEnv
        except ImportError:
            pytest.skip("libero not installed")

        with patch.object(LiberoEnv, "__init__", lambda self, *a, **kw: None):
            env = LiberoEnv.__new__(LiberoEnv)

            mock_suite = MagicMock()
            mock_suite.get_num_tasks.return_value = 3
            mock_suite.get_task_init_states.side_effect = lambda tid: [None] * [5, 3, 7][tid]
            env.task_suite = mock_suite
            env.task_ids_filter = None  # no filter

            env._compute_total_num_group_envs()

            assert env.total_num_group_envs == 15
            assert env.trial_id_bins == [5, 3, 7]
