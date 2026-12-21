#!/usr/bin/env python3
"""
Evaluate rollout videos from eval-openvla-oft-libero-goal-traj1 using VLM rubrics.

For each task, selects up to 5 videos (default: 3 failures + 2 successes) and scores
them with one or more VLM models using the rubric configs in rubrics_configs/.

Supports GPT-4o, Gemini (native REST with inline video), Qwen VL, and GLM-4V.

Quick parameter guide:
  --models           One or more VLM aliases to run. Multiple models are scored in parallel.
  --tasks            Restrict evaluation to specific task ids/task keys. Default is all discovered tasks.
  --eval-video-dir   Use a prepared per-task video directory from prepare_eval_videos.py.
  --video-dir        Use a flat rollout video directory and auto-sample videos per task.
  --rubrics-dir      Directory containing rubric JSON files.
  --output-dir       Root directory for saving records, reports, and prompts.
  --n-fail           Number of failure videos to sample per task when using --video-dir.
  --n-success        Number of success videos to sample per task when using --video-dir.
  --send-as-video    Send stitched key frames as one mp4 instead of an image sequence.
  --prefer-evolved   Use evolved rubric configs only.
  --error-point-scoring-mode
                     Evolved error-point scoring mode: zero_on_any, fixed_deduct, or even_split.
  --deduct-per-error Fixed deduction used by --error-point-scoring-mode fixed_deduct.
  --explain          Ask the model to also return one-sentence score explanations.
  --describe-only    Skip rubric scoring and ask the model for a free-form video description.

Usage examples:
  # Score all tasks with Gemini Flash (video input)
  python vlm_eval/eval_libero_goal.py --models gemini --send-as-video

  # Score tasks 0,1,2 with Gemini and Qwen simultaneously (image sequence)
  python vlm_eval/eval_libero_goal.py --models gemini qwen --tasks libero_goal_task_0 libero_goal_task_1 libero_goal_task_2

  # Use evolved rubrics, ask for explanations
  python vlm_eval/eval_libero_goal.py --models gemini --prefer-evolved --explain --send-as-video

  # Override API keys via environment variables:
  #   OPENAI_API_KEY, GEMINI_API_KEY, QWEN_API_KEY, GLM_API_KEY

cd /path/to/rubrics4vla
python vlm_eval/eval_libero_goal.py \
  --eval-video-dir /path/to/rubrics4vla/vlm_eval/data_less/eval-rubrics-rl-libero-goal-traj1 \
  --models qwen3.6 gemini3.1pro glm-4.6v \
  --send-as-video \
  --prefer-evolved

"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from typing import Any

# Allow importing vlm_eval from the project root without installation
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if not __package__:
    sys.path[:0] = [_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "src/RLinf")]

from vlm_eval.api_client import _load_batch_file_client_module, _openai_response_to_text
from vlm_eval.config import get_model_config, list_models
from vlm_eval.api_client import body_for_openai_sdk, build_openai_chat_body
from vlm_eval.reporting import save_run_records_table, save_run_summary, save_task_results
from model.rubrics import (
    build_prompt,
    fuse_reward,
    is_evolved_format,
    load_rubric_configs,
    parse_classic_response,
    parse_evolved_response,
)
from vlm_eval.scorer import score_task_multi_model
from utils.video_utils import (
    extract_key_frames,
    load_video_frames,
    load_videos_from_prepared_dir,
    pick_videos_for_all_tasks,
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_ROOT_DIR = _ROOT
_DEFAULT_VIDEO_DIR = os.path.join(
    _ROOT_DIR, "rollouts_rlinf", "eval-openvla-oft-libero-goal-traj1"
)
_DEFAULT_RUBRICS_DIR = os.path.join(_ROOT_DIR, "rubrics_configs")
_DEFAULT_OUTPUT_DIR = os.path.join(_ROOT_DIR, "scripts/vlm_eval", "result")
_DEFAULT_BATCH_FILE_CLIENT = os.path.join(
    _ROOT_DIR, "src/RLinf/rlinf", "algorithms", "rewards", "rubrics", "batch_file_client.py"
)
_DEFAULT_BATCH_CHAT_BASE = "https://batch.dashscope.aliyuncs.com/compatible-mode/v1"


def _extract_usage(response: Any) -> dict | None:
    if response is None:
        return None
    if not isinstance(response, dict):
        response = response.model_dump() if hasattr(response, "model_dump") else response
    usage = response.get("usage") if isinstance(response, dict) else None
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif not isinstance(usage, dict):
        usage = {
            name: getattr(usage, name)
            for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            if hasattr(usage, name)
        }
    if not isinstance(usage, dict):
        return None
    normalized = {}
    for key, value in usage.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            normalized[key] = value
        elif isinstance(value, dict):
            normalized[key] = value
    return normalized or None


def _finalize_score_result(
    cfg: dict,
    context: dict,
    raw_output: str | None,
    fallback_reason: str | None,
    *,
    api_latency_s: float,
    describe_only: bool,
    with_explanation: bool,
) -> dict:
    video_meta = context["video_meta"]
    rubric_config = context["rubric_config"]
    evolved_format = context["evolved_format"]
    scores = None
    errors = None
    explanations = None
    arm_summary = None

    if raw_output is not None and fallback_reason is None and not describe_only:
        if evolved_format:
            scores, errors, explanations, arm_summary = parse_evolved_response(
                raw_output,
                rubric_config,
                with_explanation=with_explanation,
                error_point_scoring=cfg.get("error_point_scoring", {}),
            )
            if scores is None:
                fallback_reason = f"evolved_parse_error: {raw_output[:200]!r}"
        else:
            scores, explanations, parse_err = parse_classic_response(
                raw_output,
                rubric_config,
                with_explanation=with_explanation,
            )
            if scores is None:
                fallback_reason = parse_err or "classic_parse_error"

    success_val = 1.0 if video_meta["success"] else 0.0
    rubric_reward = (
        fuse_reward(scores, success_val)
        if scores is not None
        else success_val
    )
    task_key = video_meta.get("task_key") or video_meta.get("task")
    task_id = video_meta.get("task_id")
    if task_id is None:
        task_id = task_key or ""

    return {
        "video": video_meta["fname"],
        "short": video_meta["short"],
        "task_key": task_key,
        "task_id": task_id,
        "task_description": context["task_description"],
        "success": video_meta["success"],
        "model": cfg.get("model_label", cfg["vlm_model"]),
        "vlm_model": cfg["vlm_model"],
        "api_mode": context.get("call_mode", cfg["api_mode"]),
        "input_mode": "video" if context["send_as_video"] else "image_sequence",
        "rubric_format": "evolved" if evolved_format else "classic",
        "total_frames": context["total_frames"],
        "key_frames_n": context["key_frames_n"],
        "api_latency_s": round(api_latency_s, 3),
        "usage": context.get("usage"),
        "scores": scores,
        "arm_summary": arm_summary,
        "errors": errors,
        "explanations": explanations,
        "rubric_reward": rubric_reward,
        "fallback": fallback_reason is not None,
        "fallback_reason": fallback_reason,
        "raw_model_output": raw_output,
        "description_output": raw_output if (describe_only and fallback_reason is None) else None,
        "system_prompt": context["system_prompt"],
        "user_prompt": context["user_prompt"],
    }


def _prepare_openai_score_request(
    cfg: dict,
    video_meta: dict,
    rubric_config: dict,
    task_description: str,
    *,
    send_as_video: bool,
    with_explanation: bool,
    describe_only: bool,
) -> tuple[dict, dict]:
    all_frames = load_video_frames(video_meta["path"])
    key_frames = extract_key_frames(all_frames, cfg["frame_interval"], cfg["max_frames"])
    max_tokens = cfg["max_tokens"] * 4 if with_explanation and not describe_only else cfg["max_tokens"]
    system_prompt, user_prompt = build_prompt(
        task_description,
        rubric_config,
        with_explanation=with_explanation,
        describe_only=describe_only,
        error_point_scoring=cfg.get("error_point_scoring", {}),
    )
    body = build_openai_chat_body(
        cfg,
        key_frames,
        system_prompt,
        user_prompt,
        send_as_video=send_as_video,
        max_tokens=max_tokens,
        video_path=video_meta["path"],
    )
    context = {
        "video_meta": video_meta,
        "rubric_config": rubric_config,
        "task_description": task_description,
        "evolved_format": is_evolved_format(rubric_config),
        "total_frames": len(all_frames),
        "key_frames_n": len(key_frames),
        "send_as_video": send_as_video,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
    return body, context


async def _score_all_batch_file(
    cfg: dict,
    eval_items: list[dict],
    *,
    send_as_video: bool,
    with_explanation: bool,
    describe_only: bool,
    artifact_dir: str,
    args: argparse.Namespace,
) -> dict[str, list[dict]]:
    if cfg.get("api_mode") != "openai":
        raise ValueError("Batch File mode only supports OpenAI-compatible model configs.")

    from openai import AsyncOpenAI

    batch_mod = _load_batch_file_client_module(args.batch_file_client)
    BatchFileClient = batch_mod.BatchFileClient
    BatchFileRequest = batch_mod.BatchFileRequest

    requests = []
    contexts: dict[str, dict] = {}
    t_prepare = time.perf_counter()
    for idx, item in enumerate(eval_items):
        body, context = _prepare_openai_score_request(
            cfg,
            item["video_meta"],
            item["rubric_config"],
            item["task_description"],
            send_as_video=send_as_video,
            with_explanation=with_explanation,
            describe_only=describe_only,
        )
        custom_id = (
            f"eval-{idx:05d}-{item['task_key']}-"
            f"{cfg.get('model_label', cfg['vlm_model'])}"
        )
        requests.append(BatchFileRequest(custom_id=custom_id, body=body, url=args.batch_file_endpoint))
        context.update(
            {
                "task_key": item["task_key"],
                "legacy_task_id": item["legacy_task_id"],
                "index_in_task": item["index_in_task"],
                "custom_id": custom_id,
                "call_mode": "openai_batch_file",
            }
        )
        contexts[custom_id] = context

    os.makedirs(artifact_dir, exist_ok=True)
    with open(os.path.join(artifact_dir, "prepared_contexts.json"), "w") as f:
        json.dump(
            [
                {
                    "custom_id": custom_id,
                    "task_key": ctx["task_key"],
                    "video": ctx["video_meta"]["fname"],
                    "success": ctx["video_meta"]["success"],
                    "total_frames": ctx["total_frames"],
                    "key_frames_n": ctx["key_frames_n"],
                }
                for custom_id, ctx in contexts.items()
            ],
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Submitting Batch File for model={cfg.get('model_label', cfg['vlm_model'])} "
        f"vlm_model={cfg['vlm_model']} "
        f"requests={len(requests)} prepare={time.perf_counter() - t_prepare:.1f}s"
    )
    client = AsyncOpenAI(base_url=cfg["vlm_api_base"], api_key=cfg["vlm_api_key"])
    batch_client = BatchFileClient(
        client,
        endpoint=args.batch_file_endpoint,
        completion_window=args.batch_file_completion_window,
        poll_interval_seconds=args.batch_file_poll_interval,
        timeout_seconds=args.batch_file_timeout,
    )
    t_submit = time.perf_counter()
    batch_result = await batch_client.submit_and_collect(
        requests,
        artifact_dir=artifact_dir,
    )
    elapsed = time.perf_counter() - t_submit
    print(
        f"Batch File finished model={cfg.get('model_label', cfg['vlm_model'])} "
        f"vlm_model={cfg['vlm_model']} status={batch_result.status} "
        f"outputs={len(batch_result.outputs)} errors={len(batch_result.errors)} elapsed={elapsed:.1f}s"
    )

    results_by_task: dict[str, list[dict]] = {}
    for item in eval_items:
        results_by_task.setdefault(item["task_key"], [None] * item["task_video_count"])

    for custom_id, context in contexts.items():
        response = batch_result.outputs.get(custom_id)
        raw_output = None
        fallback_reason = None
        if response is None:
            fallback_reason = str(
                batch_result.errors.get(custom_id)
                or batch_result.error_reason
                or "missing_batch_output"
            )
        else:
            raw_output, fallback_reason = _openai_response_to_text(response)
            context["usage"] = _extract_usage(response)
        result = _finalize_score_result(
            cfg,
            context,
            raw_output,
            fallback_reason,
            api_latency_s=elapsed,
            describe_only=describe_only,
            with_explanation=with_explanation,
        )
        results_by_task[context["task_key"]][context["index_in_task"]] = result

    return results_by_task


async def _score_one_batch_chat(
    cfg: dict,
    item: dict,
    *,
    send_as_video: bool,
    with_explanation: bool,
    describe_only: bool,
    semaphore: asyncio.Semaphore,
) -> dict:
    from openai import AsyncOpenAI

    body, context = _prepare_openai_score_request(
        cfg,
        item["video_meta"],
        item["rubric_config"],
        item["task_description"],
        send_as_video=send_as_video,
        with_explanation=with_explanation,
        describe_only=describe_only,
    )
    context["call_mode"] = "openai_batch_chat"
    client = AsyncOpenAI(
        base_url=cfg.get("batch_chat_base_url", _DEFAULT_BATCH_CHAT_BASE),
        api_key=cfg["vlm_api_key"],
        timeout=cfg.get("batch_chat_timeout", 3600.0),
        max_retries=cfg.get("batch_chat_max_retries", 0),
    )
    started = time.perf_counter()
    raw_output = None
    fallback_reason = None
    async with semaphore:
        try:
            response = await client.chat.completions.create(
                **body_for_openai_sdk(body)
            )
            response_body = response.model_dump() if hasattr(response, "model_dump") else response
            raw_output, fallback_reason = _openai_response_to_text(response_body)
            context["usage"] = _extract_usage(response_body)
        except Exception as exc:
            fallback_reason = f"batch_chat_error: {exc}"
    return _finalize_score_result(
        cfg,
        context,
        raw_output,
        fallback_reason,
        api_latency_s=time.perf_counter() - started,
        describe_only=describe_only,
        with_explanation=with_explanation,
    )


async def _score_all_batch_chat(
    cfg: dict,
    eval_items: list[dict],
    *,
    send_as_video: bool,
    with_explanation: bool,
    describe_only: bool,
    args: argparse.Namespace,
) -> dict[str, list[dict]]:
    if cfg.get("api_mode") != "openai":
        raise ValueError("Batch Chat mode only supports OpenAI-compatible model configs.")
    cfg = dict(cfg)
    cfg["batch_chat_base_url"] = args.batch_chat_base_url
    cfg["batch_chat_timeout"] = args.batch_chat_timeout
    cfg["batch_chat_max_retries"] = args.batch_chat_max_retries
    semaphore = asyncio.Semaphore(args.batch_chat_concurrency)
    tasks = [
        asyncio.create_task(
            _score_one_batch_chat(
                cfg,
                item,
                send_as_video=send_as_video,
                with_explanation=with_explanation,
                describe_only=describe_only,
                semaphore=semaphore,
            )
        )
        for item in eval_items
    ]
    flat_results = await asyncio.gather(*tasks)
    results_by_task: dict[str, list[dict]] = {}
    for item in eval_items:
        results_by_task.setdefault(item["task_key"], [None] * item["task_video_count"])
    for item, result in zip(eval_items, flat_results):
        results_by_task[item["task_key"]][item["index_in_task"]] = result
    return results_by_task


# ---------------------------------------------------------------------------
# Main async runner
# ---------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, run_ts)
    os.makedirs(run_dir, exist_ok=True)

    # Load model configs
    model_cfgs: list[dict] = []
    for alias in args.models:
        try:
            cfg = get_model_config(alias)
        except ValueError as e:
            print(f"[ERROR] {e}")
            print(f"  Available models: {list_models()}")
            sys.exit(1)

        cfg["model_label"] = alias
        # Warn if video requested but model doesn't support it
        if args.send_as_video and not cfg.get("video_support", False):
            print(
                f"[WARN] Model '{alias}' ({cfg['vlm_model']}) does not support native video input; "
                f"falling back to image sequence for this model."
            )
        if args.send_keyframes_as_video:
            cfg["send_keyframes_as_video"] = True
        if args.max_retries is not None:
            cfg["max_retries"] = args.max_retries
        cfg["error_point_scoring"] = {
            "mode": args.error_point_scoring_mode,
            "deduct_per_error": args.deduct_per_error,
        }
        if args.call_mode in {"batch_file", "batch_chat"} and cfg.get("api_mode") != "openai":
            print(
                f"[ERROR] call_mode={args.call_mode} only supports OpenAI-compatible models; "
                f"model alias '{alias}' has api_mode={cfg.get('api_mode')!r}."
            )
            sys.exit(1)
        model_cfgs.append(cfg)

    # Load rubric configs
    rubric_by_id, _ = load_rubric_configs(args.rubrics_dir, prefer_evolved=args.prefer_evolved)
    if not rubric_by_id:
        print(f"[ERROR] No rubric configs found in: {args.rubrics_dir}")
        sys.exit(1)

    # Select videos per task
    task_ids: list[str] | None = args.tasks if args.tasks else None
    if args.eval_video_dir:
        # Pre-prepared layout: eval_video_dir/task_key/*.mp4
        videos_by_task = load_videos_from_prepared_dir(args.eval_video_dir, task_ids=task_ids)
        if not videos_by_task:
            print(f"[ERROR] No task subdirectories found in: {args.eval_video_dir}")
            sys.exit(1)
    else:
        videos_by_task = pick_videos_for_all_tasks(
            args.video_dir,
            task_ids=task_ids,
            n_fail=args.n_fail,
            n_success=args.n_success,
        )
        if not videos_by_task:
            print(f"[ERROR] No videos found in: {args.video_dir}")
            sys.exit(1)

    # Filter to tasks that have a rubric config
    missing_rubrics = [tid for tid in videos_by_task if tid not in rubric_by_id]
    if missing_rubrics:
        print(f"[WARN] No rubric config for tasks: {missing_rubrics}; skipping.")
        for tid in missing_rubrics:
            del videos_by_task[tid]

    video_src = args.eval_video_dir if args.eval_video_dir else args.video_dir
    summary_lines = [
        "",
        f"Evaluating {len(videos_by_task)} tasks × {len(model_cfgs)} model(s):",
        f"  models:      {[cfg['model_label'] for cfg in model_cfgs]}",
        f"  vlm_models:  {[cfg['vlm_model'] for cfg in model_cfgs]}",
        f"  call_mode:   {args.call_mode}",
        f"  input_mode:  {'video' if args.send_as_video else 'image_sequence'}",
    ]
    if args.send_keyframes_as_video:
        summary_lines.append("  video_payload: keyframes_reencoded")
    if args.call_mode == "direct":
        max_task_videos = max((len(v) for v in videos_by_task.values()), default=0)
        summary_lines.append(
            "  direct_max_concurrent_requests_per_task: "
            f"{len(model_cfgs) * max_task_videos}"
        )
    if args.max_retries is not None:
        summary_lines.append(f"  max_retries_override: {args.max_retries}")
    summary_lines.extend(
        [
            f"  prefer_evolved: {args.prefer_evolved}",
            f"  error_point_scoring: mode={args.error_point_scoring_mode}, deduct_per_error={args.deduct_per_error}",
            f"  with_explanation: {args.explain}",
            f"  video_src:   {video_src}",
        ]
    )
    if not args.eval_video_dir:
        summary_lines.append(f"  n_fail={args.n_fail}, n_success={args.n_success}")
    summary_lines.append(f"  output:      {run_dir}")
    print("\n".join(summary_lines) + "\n")

    t_total = time.perf_counter()
    task_summaries: list[dict] = []

    task_contexts: dict[str, dict] = {}
    eval_items: list[dict] = []
    for task_key, video_metas in sorted(videos_by_task.items()):
        rubric_config = rubric_by_id[task_key]
        task_description = (
            rubric_config.get("task")
            or next((m.get("task_description") for m in video_metas if m.get("task_description")), None)
            or task_key
        )
        legacy_task_id = rubric_config.get("task_id", task_key)
        task_contexts[task_key] = {
            "rubric_config": rubric_config,
            "task_description": task_description,
            "legacy_task_id": legacy_task_id,
            "video_metas": video_metas,
        }
        for index_in_task, video_meta in enumerate(video_metas):
            eval_items.append(
                {
                    "task_key": task_key,
                    "legacy_task_id": legacy_task_id,
                    "task_description": task_description,
                    "rubric_config": rubric_config,
                    "video_meta": video_meta,
                    "index_in_task": index_in_task,
                    "task_video_count": len(video_metas),
                }
            )

        n_f = sum(1 for m in video_metas if not m["success"])
        n_s = sum(1 for m in video_metas if m["success"])
        print(
            f"Task {task_key!r}  ({task_description})"
            f"  — {n_f} fail + {n_s} success = {len(video_metas)} videos"
        )

        if not video_metas:
            print("  [SKIP] No videos selected.")
            continue

        if args.call_mode == "direct":
            # Score with all models concurrently
            results_by_model = await score_task_multi_model(
                model_cfgs,
                video_metas,
                rubric_config,
                task_description,
                send_as_video=args.send_as_video,
                with_explanation=args.explain,
                describe_only=args.describe_only,
            )
        else:
            results_by_model = None

        if results_by_model is not None:
            # Print per-model summary
            for model_name, results in results_by_model.items():
                valid = [r for r in results if r["scores"] is not None]
                fallback_n = sum(1 for r in results if r["fallback"])
                rewards = [r["rubric_reward"] for r in results]
                mean_reward = sum(rewards) / len(rewards) if rewards else float("nan")
                print(
                    f"  [{model_name}] scored={len(valid)}/{len(results)} "
                    f"fallback={fallback_n}  mean_reward={mean_reward:.4f}"
                )

            # Save results
            model_cfgs_by_name = {cfg["model_label"]: cfg for cfg in model_cfgs}
            task_summary = save_task_results(
                task_id=legacy_task_id,
                task_key=task_key,
                task_description=task_description,
                video_metas=video_metas,
                results_by_model=results_by_model,
                model_cfgs=model_cfgs_by_name,
                rubric_config=rubric_config,
                run_dir=run_dir,
                describe_only=args.describe_only,
            )
            task_summaries.append(task_summary)

    if args.call_mode != "direct":
        all_results_by_model_task: dict[str, dict[str, list[dict]]] = {}
        for cfg in model_cfgs:
            if args.call_mode == "batch_file":
                model_artifact_dir = os.path.join(
                    run_dir,
                    "_batch_file",
                    cfg["model_label"].replace("/", "_").replace(":", "_"),
                )
                results_by_task = await _score_all_batch_file(
                    cfg,
                    eval_items,
                    send_as_video=args.send_as_video,
                    with_explanation=args.explain,
                    describe_only=args.describe_only,
                    artifact_dir=model_artifact_dir,
                    args=args,
                )
            else:
                results_by_task = await _score_all_batch_chat(
                    cfg,
                    eval_items,
                    send_as_video=args.send_as_video,
                    with_explanation=args.explain,
                    describe_only=args.describe_only,
                    args=args,
                )
            all_results_by_model_task[cfg["model_label"]] = results_by_task

        model_cfgs_by_name = {cfg["model_label"]: cfg for cfg in model_cfgs}
        for task_key, ctx in sorted(task_contexts.items()):
            video_metas = ctx["video_metas"]
            results_by_model = {
                cfg["model_label"]: all_results_by_model_task[cfg["model_label"]][task_key]
                for cfg in model_cfgs
            }
            for model_name, results in results_by_model.items():
                valid = [r for r in results if r["scores"] is not None]
                fallback_n = sum(1 for r in results if r["fallback"])
                rewards = [r["rubric_reward"] for r in results]
                mean_reward = sum(rewards) / len(rewards) if rewards else float("nan")
                print(
                    f"  [{task_key} / {model_name}] scored={len(valid)}/{len(results)} "
                    f"fallback={fallback_n}  mean_reward={mean_reward:.4f}"
                )
            task_summary = save_task_results(
                task_id=ctx["legacy_task_id"],
                task_key=task_key,
                task_description=ctx["task_description"],
                video_metas=video_metas,
                results_by_model=results_by_model,
                model_cfgs=model_cfgs_by_name,
                rubric_config=ctx["rubric_config"],
                run_dir=run_dir,
                describe_only=args.describe_only,
            )
            task_summaries.append(task_summary)

    total_elapsed = time.perf_counter() - t_total

    # Save run-level summary
    args_info = {
        "models": args.models,
        "tasks": args.tasks,
        "evaluated_task_keys": sorted(videos_by_task.keys()),
        "eval_video_dir": args.eval_video_dir,
        "video_dir": args.video_dir,
        "rubrics_dir": args.rubrics_dir,
        "n_fail": args.n_fail,
        "n_success": args.n_success,
        "send_as_video": args.send_as_video,
        "send_keyframes_as_video": args.send_keyframes_as_video,
        "call_mode": args.call_mode,
        "max_retries": args.max_retries,
        "batch_file": {
            "endpoint": args.batch_file_endpoint,
            "completion_window": args.batch_file_completion_window,
            "poll_interval": args.batch_file_poll_interval,
            "timeout": args.batch_file_timeout,
        },
        "batch_chat": {
            "base_url": args.batch_chat_base_url,
            "concurrency": args.batch_chat_concurrency,
            "timeout": args.batch_chat_timeout,
        },
        "prefer_evolved": args.prefer_evolved,
        "error_point_scoring": {
            "mode": args.error_point_scoring_mode,
            "deduct_per_error": args.deduct_per_error,
        },
        "explain": args.explain,
        "describe_only": args.describe_only,
    }
    save_run_summary(task_summaries, run_dir, run_ts, args_info)
    records_csv, records_json, records_n = save_run_records_table(run_dir)

    print(
        f"\n{'=' * 60}"
        f"\nDone in {total_elapsed:.1f}s"
        f"\nResults saved to: {run_dir}/"
        f"\n  summary.json              — overall stats"
        f"\n  {os.path.basename(records_csv)}           — {records_n} flattened per-video rows"
        f"\n  {os.path.basename(records_json)}          — same rows as structured JSON"
        f"\n  {{task_key}}/               — per-task subdirectory"
        f"\n  {{task_key}}/selected_videos.json"
        f"\n  {{task_key}}/{{model_name}}/records.json"
        f"\n  {{task_key}}/{{model_name}}/report.txt"
        f"\n  {{task_key}}/{{model_name}}/prompt.txt"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score rollout videos from eval-openvla-oft-libero-goal-traj1 with VLM rubrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models", nargs="+", default=["gemini"],
        help=(
            f"One or more model aliases. Available: {list_models()}. "
            "Multiple values run all models simultaneously."
        ),
    )
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        help=(
            "Task IDs/task keys to evaluate (e.g. libero_goal_task_0 robotwin_beat_block_hammer). "
            "If omitted, all tasks found in --video-dir are evaluated."
        ),
    )
    parser.add_argument(
        "--eval-video-dir", default=None,
        help=(
            "Pre-prepared directory with per-task subdirectories "
            "(created by prepare_eval_videos.py). "
            "When set, --video-dir / --n-fail / --n-success are ignored."
        ),
    )
    parser.add_argument(
        "--video-dir", default=_DEFAULT_VIDEO_DIR,
        help="Flat directory of all rollout .mp4 files (used when --eval-video-dir is not set).",
    )
    parser.add_argument(
        "--rubrics-dir", default=_DEFAULT_RUBRICS_DIR,
        help="Directory containing rubric JSON files.",
    )
    parser.add_argument(
        "--output-dir", default=_DEFAULT_OUTPUT_DIR,
        help="Root directory for saving results.",
    )
    parser.add_argument(
        "--n-fail", type=int, default=3,
        help="Target number of failure videos to select per task.",
    )
    parser.add_argument(
        "--n-success", type=int, default=2,
        help="Target number of success videos to select per task.",
    )
    parser.add_argument(
        "--send-as-video", action="store_true",
        help=(
            "Stitch key frames into an mp4 and send as native video input. "
            "Only effective for models with video_support=True (Gemini, Qwen, GLM). "
            "GPT-4o falls back to image sequence automatically."
        ),
    )
    parser.add_argument(
        "--send-keyframes-as-video",
        action="store_true",
        help=(
            "With --send-as-video, send a video re-encoded from extracted key frames "
            "instead of sending the original video file."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Override model max_retries. Use 0 to disable retries.",
    )
    parser.add_argument(
        "--call-mode",
        choices=["direct", "batch_file", "batch_chat"],
        default="direct",
        help=(
            "direct uses normal per-video APIs; batch_file submits one JSONL job per model; "
            "batch_chat uses DashScope OpenAI-compatible Batch Chat endpoint for per-video calls."
        ),
    )
    parser.add_argument("--batch-file-client", default=_DEFAULT_BATCH_FILE_CLIENT)
    parser.add_argument("--batch-file-endpoint", default="/v1/chat/completions")
    parser.add_argument("--batch-file-completion-window", default="24h")
    parser.add_argument("--batch-file-poll-interval", type=float, default=15.0)
    parser.add_argument("--batch-file-timeout", type=float, default=1800.0)
    parser.add_argument("--batch-chat-base-url", default=_DEFAULT_BATCH_CHAT_BASE)
    parser.add_argument("--batch-chat-concurrency", type=int, default=16)
    parser.add_argument("--batch-chat-timeout", type=float, default=3600.0)
    parser.add_argument("--batch-chat-max-retries", type=int, default=0)
    parser.add_argument(
        "--prefer-evolved", action="store_true",
        help="Use evolved rubric JSONs only. If a task has no evolved rubric, it is skipped.",
    )
    parser.add_argument(
        "--error-point-scoring-mode",
        choices=["zero_on_any", "fixed_deduct", "even_split"],
        default="zero_on_any",
        help="Scoring policy for evolved rubric error points.",
    )
    parser.add_argument(
        "--deduct-per-error",
        type=float,
        default=0.5,
        help="Fixed score deduction per triggered error point when mode=fixed_deduct.",
    )
    parser.add_argument(
        "--explain", action="store_true",
        help="Request a one-sentence explanation per dimension alongside scores.",
    )
    parser.add_argument(
        "--describe-only", action="store_true",
        help="Ask the model to freely describe the video instead of scoring with rubrics.",
    )

    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
