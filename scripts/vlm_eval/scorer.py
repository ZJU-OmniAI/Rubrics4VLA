"""
Core scoring logic: per-video scoring and multi-model task scoring.
"""

import asyncio
import time
from typing import Optional

from vlm_eval.api_client import call_vlm_repair_json, call_vlm_with_usage
from model.rubrics import (
    _build_evolved_return_format,
    build_prompt,
    fuse_reward,
    is_evolved_format,
    parse_classic_response,
    parse_evolved_response,
)
from utils.video_utils import extract_key_frames, load_video_frames

_RETRYABLE = (
    "timeout",
    "http_error 429",
    "http_error 502",
    "http_error 503",
    "http_error 504",
    "evolved_parse_error",
    "json_parse_error",
)


async def score_video(
    cfg: dict,
    video_meta: dict,
    rubric_config: dict,
    task_description: str,
    send_as_video: bool = False,
    with_explanation: bool = False,
    describe_only: bool = False,
) -> dict:
    """
    Score one video with the given model config and rubric.

    Returns a result dict containing scores, errors, arm_summary, reward, latency,
    raw model output, and the prompt that was sent.
    """
    all_frames = load_video_frames(video_meta["path"])
    key_frames = extract_key_frames(all_frames, cfg["frame_interval"], cfg["max_frames"])
    evolved_format = is_evolved_format(rubric_config)

    max_tokens = cfg["max_tokens"]
    if with_explanation and not describe_only:
        max_tokens = max_tokens * 4

    max_retries = cfg.get("max_retries", 2)
    retry_delay = cfg.get("retry_delay", 5.0)
    total_timeout = cfg.get("total_timeout", 400.0)
    error_point_scoring = cfg.get("error_point_scoring", {})

    system_prompt, user_prompt = build_prompt(
        task_description,
        rubric_config,
        with_explanation=with_explanation,
        describe_only=describe_only,
        error_point_scoring=error_point_scoring,
    )

    t0 = time.perf_counter()
    raw_output: Optional[str] = None
    scores: Optional[dict] = None
    errors: Optional[dict] = None
    explanations: Optional[dict] = None
    arm_summary: Optional[str] = None
    fallback_reason: Optional[str] = None
    usage: Optional[dict] = None

    for attempt in range(max_retries + 1):
        raw_output, fallback_reason, usage = await call_vlm_with_usage(
            cfg,
            key_frames,
            system_prompt,
            user_prompt,
            send_as_video=send_as_video,
            max_tokens=max_tokens,
            video_path=(
                None
                if cfg.get("send_keyframes_as_video", False)
                else video_meta["path"]
            ),
        )

        if raw_output is None:
            # No response — check if retryable
            if not any(fallback_reason.startswith(r) for r in _RETRYABLE):
                break
            if attempt < max_retries:
                elapsed = time.perf_counter() - t0
                wait = retry_delay * (attempt + 1)
                if elapsed + wait >= total_timeout:
                    fallback_reason = (
                        f"{fallback_reason} [total_timeout {total_timeout}s exceeded, skip retry]"
                    )
                    break
                print(
                    f"  [{video_meta['short']}] attempt {attempt + 1} failed "
                    f"({fallback_reason[:60]}), retrying in {wait:.0f}s..."
                )
                await asyncio.sleep(wait)
            continue

        if describe_only:
            break

        # Parse the response
        if evolved_format:
            scores, errors, explanations, arm_summary = parse_evolved_response(
                raw_output,
                rubric_config,
                with_explanation=with_explanation,
                error_point_scoring=error_point_scoring,
            )
            if scores is None:
                # Try JSON repair
                schema = _build_evolved_return_format(rubric_config, with_explanation=with_explanation)
                repaired = await call_vlm_repair_json(cfg, schema, raw_output)
                if repaired:
                    scores, errors, explanations, arm_summary = parse_evolved_response(
                        repaired,
                        rubric_config,
                        with_explanation=with_explanation,
                        error_point_scoring=error_point_scoring,
                    )
                    if scores is not None:
                        raw_output = repaired
                        fallback_reason = None
                        break
                fallback_reason = f"evolved_parse_error: {raw_output[:200]!r}"
            else:
                fallback_reason = None
                break
        else:
            scores, explanations, parse_err = parse_classic_response(
                raw_output, rubric_config, with_explanation=with_explanation
            )
            if scores is None:
                fallback_reason = parse_err or "classic_parse_error"
            else:
                fallback_reason = None
                break

        # Parsing failed — check if retryable
        if not any(fallback_reason.startswith(r) for r in _RETRYABLE):
            break
        if attempt < max_retries:
            elapsed = time.perf_counter() - t0
            wait = retry_delay * (attempt + 1)
            if elapsed + wait >= total_timeout:
                fallback_reason = (
                    f"{fallback_reason} [total_timeout {total_timeout}s exceeded, skip retry]"
                )
                break
            print(
                f"  [{video_meta['short']}] attempt {attempt + 1} parse failed "
                f"({fallback_reason[:60]}), retrying in {wait:.0f}s..."
            )
            await asyncio.sleep(wait)
            continue

    api_latency_s = time.perf_counter() - t0

    success_val = 1.0 if video_meta["success"] else 0.0
    rubric_reward = fuse_reward(scores, success_val) if scores is not None else success_val
    description_output = raw_output if (describe_only and fallback_reason is None) else None

    task_key = video_meta.get("task_key") or video_meta.get("task")
    task_id = video_meta.get("task_id")
    if task_id is None:
        task_id = task_key or ""

    return {
        "video": video_meta["fname"],
        "short": video_meta["short"],
        "task_key": task_key,
        "task_id": task_id,
        "task_description": task_description,
        "success": video_meta["success"],
        "model": cfg.get("model_label", cfg["vlm_model"]),
        "vlm_model": cfg["vlm_model"],
        "api_mode": cfg["api_mode"],
        "input_mode": "video" if send_as_video else "image_sequence",
        "rubric_format": "evolved" if evolved_format else "classic",
        "total_frames": len(all_frames),
        "key_frames_n": len(key_frames),
        "key_frames": key_frames,  # PIL images; stripped before JSON serialisation
        "api_latency_s": round(api_latency_s, 3),
        "usage": usage,
        "scores": scores,
        "arm_summary": arm_summary,
        "errors": errors,
        "explanations": explanations,
        "rubric_reward": rubric_reward,
        "fallback": fallback_reason is not None,
        "fallback_reason": fallback_reason,
        "raw_model_output": raw_output,
        "description_output": description_output,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


async def score_task_multi_model(
    model_configs: list[dict],
    video_metas: list[dict],
    rubric_config: dict,
    task_description: str,
    send_as_video: bool = False,
    with_explanation: bool = False,
    describe_only: bool = False,
) -> dict[str, list[dict]]:
    """
    Score all videos for a task with one or more models, concurrently.

    Returns:
        {model_name: [result_dict, ...]}
    """
    async def _score_all(cfg: dict) -> list[dict]:
        return list(
            await asyncio.gather(*[
                score_video(
                    cfg, vm, rubric_config, task_description,
                    send_as_video=send_as_video,
                    with_explanation=with_explanation,
                    describe_only=describe_only,
                )
                for vm in video_metas
            ])
        )

    # Run all models concurrently
    all_results = await asyncio.gather(*[_score_all(cfg) for cfg in model_configs])

    return {
        cfg.get("model_label", cfg["vlm_model"]): results
        for cfg, results in zip(model_configs, all_results)
    }
