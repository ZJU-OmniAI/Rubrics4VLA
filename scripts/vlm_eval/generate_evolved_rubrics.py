"""
Offline preprocessing script for evolving rubrics (Stages 1 & 2).

Supports:
1. Existing log-dir discovery under rubrics/rubrics_log/
2. Flat/prepared eval-video directories like:
   vlm_eval/data/eval-rubrics-rl-libero-goal-traj1/
   step=0--task=libero_goal_task_6_trial_4--success=True--ran=1084.mp4
3. RoboTwin episode artifacts or prepared dirs keyed by task_key

Default output: rubrics_configs/evolving/{task_key}_evolved.json
python vlm_eval/generate_evolved_rubrics.py   --eval_dir /path/to/initial-rollouts   --task_ids 5 6 7 8 9
"""

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from typing import Optional


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

POINT_ID_PREFIX = {
    "environmental_constraints": "ec",
    "motion_specification": "ms",
    "interaction_quality": "iq",
}

TASK_NAME_TO_SUITE = {
    "libero_goal": "libero_goal",
    "libero_10": "libero_10",
    "libero_object": "libero_object",
    "libero_spatial": "libero_spatial",
    "metaworld": "metaworld",
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if not __package__:
    sys.path[:0] = [REPO_ROOT, os.path.join(REPO_ROOT, "scripts"), os.path.join(REPO_ROOT, "src/RLinf")]
DEFAULT_EVOLVING_DIR = os.path.join(REPO_ROOT, "rubrics_configs", "evolving")
METAWORLD_TASK_DESCRIPTION_FILE = os.path.join(
    REPO_ROOT, "src/RLinf/rlinf", "envs", "metaworld", "metaworld_config.json"
)
DEFAULT_BATCH_FILE_CLIENT = os.path.join(
    REPO_ROOT, "src/RLinf/rlinf", "algorithms", "rewards", "rubrics", "batch_file_client.py"
)

from model.rubrics import render_prompt, scene_context
from vlm_eval.api_client import (
    _load_batch_file_client_module,
    _openai_response_to_text,
    body_for_openai_sdk,
)
from utils.video_utils import encode_video_file_b64, load_videos_from_prepared_dir


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to read JSON {path}: {e}")
        return None


def _load_task_description_map(path: Optional[str]) -> dict[str, dict]:
    if not path:
        return {}
    data = _read_json(path)
    return data if isinstance(data, dict) else {}


def _canonicalize_task_key(task_key: str) -> str:
    return task_key.strip().replace("-", "_")


def _optional_task_key(task_key: Optional[str]) -> Optional[str]:
    if task_key is None:
        return None
    value = _canonicalize_task_key(str(task_key))
    return value or None


def _coerce_int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _task_id_from_task_key(task_key: Optional[str]) -> Optional[int]:
    if not task_key:
        return None
    match = re.search(r"_task_(\d+)$", task_key)
    return int(match.group(1)) if match else None


def _task_label(task_key: Optional[str], suite_guess: Optional[str], task_id: Optional[int]) -> str:
    if task_key:
        return task_key
    if suite_guess and task_id is not None:
        return f"{suite_guess}_task_{task_id}"
    if task_id is not None:
        return f"task_{task_id}"
    return "task"


def _infer_suite_from_task_key(task_key: str) -> Optional[str]:
    for prefix, suite in TASK_NAME_TO_SUITE.items():
        if task_key.startswith(prefix + "_task_") or task_key.startswith(prefix + "_"):
            return suite
    return None


def _load_task_description(
    task_key: str,
    task_description_file: Optional[str] = None,
) -> Optional[str]:
    canonical_key = _canonicalize_task_key(task_key)
    task_map = _load_task_description_map(task_description_file)
    if canonical_key in task_map and task_map[canonical_key].get("task"):
        return task_map[canonical_key]["task"]
    # MetaWorld keeps its canonical descriptions in the environment package,
    # keyed by the Gym task name (for example ``assembly-v3``), while Rubrics
    # uses stable ``metaworld_<task>`` keys.
    if canonical_key.startswith("metaworld_"):
        mw_map = _load_task_description_map(METAWORLD_TASK_DESCRIPTION_FILE)
        wanted = canonical_key[len("metaworld_") :].replace("_", "-")
        for env_name, description in mw_map.get("TASK_DESCRIPTIONS", {}).items():
            if env_name.replace("_", "-") == wanted:
                return description
    return None


def discover_videos_from_log_dir(
    log_dir: str,
    task_id: Optional[int] = None,
    task_key: Optional[str] = None,
    max_success: int = 1,
    max_failure: int = 5,
) -> tuple[list[str], list[str], Optional[str], Optional[int], Optional[str]]:
    import glob

    pattern = os.path.join(log_dir, "rubrics", "rubrics_log", "*", "score.json")
    score_files = sorted(glob.glob(pattern))

    if not score_files:
        logger.warning(f"No score.json files found under {log_dir}/rubrics/rubrics_log/")
        return [], [], None, None, None

    success_vids: list[str] = []
    failure_vids: list[str] = []
    task_desc: Optional[str] = None
    detected_task_id: Optional[int] = None
    detected_task_key: Optional[str] = None
    target_task_key = _optional_task_key(task_key)

    for sf in score_files:
        try:
            meta = json.loads(open(sf).read())
        except Exception:
            continue

        ep_task_id = _coerce_int(meta.get("task_id"))
        ep_task_key = _optional_task_key(meta.get("task_key"))
        if target_task_key is not None and ep_task_key != target_task_key:
            if task_id is None or ep_task_id != task_id:
                continue
        if task_id is not None and ep_task_id != task_id:
            continue

        vid = os.path.join(os.path.dirname(sf), "key_frames.mp4")
        if not os.path.isfile(vid):
            continue

        if task_desc is None:
            task_desc = meta.get("task_description")
        if detected_task_id is None:
            detected_task_id = ep_task_id
        if detected_task_key is None:
            detected_task_key = ep_task_key

        if meta.get("success", 0.0) == 1.0:
            success_vids.append(vid)
        else:
            failure_vids.append(vid)

    if len(success_vids) > max_success:
        success_vids = random.sample(success_vids, max_success)
    if len(failure_vids) > max_failure:
        failure_vids = random.sample(failure_vids, max_failure)

    logger.info(
        f"Discovered from log_dir: {len(success_vids)} success, {len(failure_vids)} failure "
        f"(task_key={detected_task_key}, task_id={detected_task_id}, task='{task_desc}')"
    )
    return success_vids, failure_vids, task_desc, detected_task_id, detected_task_key


def encode_video(video_path: str) -> Optional[str]:
    try:
        return encode_video_file_b64(video_path)
    except Exception as e:
        logger.warning(f"Failed to read video {video_path}: {e}")
        return None


def _build_openai_chat_body(
    model: str,
    system_prompt: str,
    user_text: str,
    video_paths: list[str],
    *,
    temperature: float,
    max_tokens: int,
    extra_body: Optional[dict] = None,
) -> dict:
    content = []
    for video_path in video_paths:
        video_b64 = encode_video(video_path)
        if not video_b64:
            continue
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
            }
        )
    content.append({"type": "text", "text": user_text})
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra_body:
        body.update(extra_body)
    return body


def _redact_reasoning_content_from_jsonl(text: str) -> str:
    redacted_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            redacted_lines.append(raw_line)
            continue
        body = item.get("response", {}).get("body", {})
        for choice in body.get("choices") or []:
            message = choice.get("message")
            if isinstance(message, dict) and "reasoning_content" in message:
                message["reasoning_content"] = "[redacted]"
        redacted_lines.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(redacted_lines) + ("\n" if redacted_lines else "")


def _parse_extra_body_json(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--extra_body_json must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("--extra_body_json must decode to a JSON object")
    return value


async def _call_openai(
    client,
    model: str,
    system_prompt: str,
    user_text: str,
    video_paths: list[str],
    temperature: float = 0.1,
    max_tokens: int = 2048,
    extra_body: Optional[dict] = None,
) -> Optional[str]:
    body = _build_openai_chat_body(
        model,
        system_prompt,
        user_text,
        video_paths,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )
    try:
        response = await client.chat.completions.create(**body_for_openai_sdk(body))
        return (response.choices[0].message.content or "").strip() or None
    except Exception as e:
        logger.error(f"API call failed: {e}")
        return None


async def _call_gemini(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    video_paths: list[str],
    temperature: float = 0.1,
    max_tokens: int = 2048,
) -> Optional[str]:
    try:
        import httpx
    except ImportError:
        logger.error("httpx not installed: pip install httpx")
        return None

    parts = []
    for video_path in video_paths:
        video_b64 = encode_video(video_path)
        if not video_b64:
            continue
        parts.append({"inline_data": {"mime_type": "video/mp4", "data": video_b64}})
    parts.append({"text": user_text})

    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": parts}],
        "generation_config": {"temperature": temperature, "max_output_tokens": max_tokens},
    }
    url = f"{api_base.rstrip('/')}/v1beta/models/{model}:generateContent"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        return raw or None
    except Exception as e:
        logger.error(f"Gemini API call failed: {e}")
        return None


class BatchFileCallRunner:
    """Queue OpenAI-compatible calls and execute them via Batch File jobs."""

    def __init__(self, args, artifact_root: str):
        from openai import AsyncOpenAI

        batch_mod = _load_batch_file_client_module(args.batch_file_client)
        self.BatchFileClient = batch_mod.BatchFileClient
        self.BatchFileRequest = batch_mod.BatchFileRequest
        self.requests_to_jsonl = batch_mod.requests_to_jsonl
        self.client = AsyncOpenAI(base_url=args.api_base, api_key=args.api_key)
        self.args = args
        self.artifact_root = artifact_root
        self.pending: list[dict] = []
        self.lock = asyncio.Lock()
        self.submit_lock = asyncio.Lock()
        self.flush_task: Optional[asyncio.Task] = None
        self.submit_tasks: list[asyncio.Task] = []
        self.request_idx = 0
        self.batch_idx = 0
        self.batch_logs: list[dict] = []

    async def call(
        self,
        system_prompt: str,
        user_text: str,
        video_paths: list[str],
        *,
        stage: Optional[str] = None,
    ) -> Optional[str]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        async with self.lock:
            request_idx = self.request_idx
            self.request_idx += 1
            custom_id = self._custom_id(stage, request_idx)
            body = _build_openai_chat_body(
                self.args.model,
                system_prompt,
                user_text,
                video_paths,
                temperature=self.args.temperature,
                max_tokens=self.args.max_tokens,
                extra_body=self.args.extra_body,
            )
            self.pending.append(
                {
                    "custom_id": custom_id,
                    "body": body,
                    "future": future,
                    "stage": stage,
                    "video_paths": list(video_paths),
                    "created_at": time.time(),
                }
            )
            if len(self.pending) >= self.args.batch_file_batch_size:
                await self._flush_locked()
            elif self.flush_task is None or self.flush_task.done():
                self.flush_task = asyncio.create_task(self._delayed_flush())
        return await future

    async def flush(self) -> None:
        async with self.lock:
            await self._flush_locked()
            submit_tasks = list(self.submit_tasks)
        if submit_tasks:
            await asyncio.gather(*submit_tasks)

    def _custom_id(self, stage: Optional[str], request_idx: int) -> str:
        clean_stage = re.sub(r"[^a-zA-Z0-9_.-]+", "_", stage or "call")
        return f"evolve-{request_idx:05d}-{clean_stage[:64]}"

    async def _delayed_flush(self) -> None:
        await asyncio.sleep(max(0.0, self.args.batch_file_flush_interval))
        async with self.lock:
            await self._flush_locked()

    async def _flush_locked(self) -> None:
        if not self.pending:
            return
        items = self.pending
        self.pending = []
        batch_idx = self.batch_idx
        self.batch_idx += 1
        task = asyncio.create_task(self._submit_items(batch_idx, items))
        self.submit_tasks.append(task)

    async def _submit_items(self, batch_idx: int, items: list[dict]) -> None:
        requests = [
            self.BatchFileRequest(
                custom_id=item["custom_id"],
                body=item["body"],
                url=self.args.batch_file_endpoint,
            )
            for item in items
        ]
        artifact_dir = os.path.join(self.artifact_root, f"batch_{batch_idx:04d}")
        os.makedirs(artifact_dir, exist_ok=True)
        batch_client = self.BatchFileClient(
            self.client,
            endpoint=self.args.batch_file_endpoint,
            completion_window=self.args.batch_file_completion_window,
            poll_interval_seconds=self.args.batch_file_poll_interval,
            timeout_seconds=self.args.batch_file_timeout,
        )
        async with self.submit_lock:
            started = time.time()
            logger.info(
                "Submitting Batch File job %s with %d requests", batch_idx, len(requests)
            )
            try:
                await self._submit_items_locked(
                    batch_idx,
                    items,
                    requests,
                    artifact_dir,
                    batch_client,
                    started,
                )
            except Exception as exc:
                logger.exception("Batch File job %s failed before results", batch_idx)
                for item in items:
                    if not item["future"].done():
                        item["future"].set_result(None)
                self.batch_logs.append(
                    {
                        "batch_index": batch_idx,
                        "artifact_dir": artifact_dir,
                        "status": "exception",
                        "request_count": len(requests),
                        "output_count": 0,
                        "error_count": len(requests),
                        "elapsed_seconds": time.time() - started,
                        "error_reason": str(exc),
                        "custom_ids": [item["custom_id"] for item in items],
                    }
                )

    async def _submit_items_locked(
        self,
        batch_idx: int,
        items: list[dict],
        requests: list,
        artifact_dir: str,
        batch_client,
        started: float,
    ) -> None:
        result = await batch_client.submit_and_collect(
            requests,
            artifact_dir=artifact_dir,
        )
        if self.args.batch_file_redact_reasoning and result.output_jsonl:
            redacted = _redact_reasoning_content_from_jsonl(result.output_jsonl)
            with open(os.path.join(artifact_dir, "output.jsonl"), "w") as f:
                f.write(redacted)
        item_by_id = {item["custom_id"]: item for item in items}
        for custom_id, item in item_by_id.items():
            if item["future"].done():
                continue
            output = result.outputs.get(custom_id)
            if output is None:
                err = result.errors.get(custom_id) or result.error_reason
                logger.error("Batch File request failed %s: %s", custom_id, err)
                item["future"].set_result(None)
                continue
            raw, error_reason = _openai_response_to_text(output)
            if error_reason:
                logger.error(
                    "Batch File response parse failed %s: %s",
                    custom_id,
                    error_reason,
                )
            item["future"].set_result(raw)
        elapsed = time.time() - started
        self.batch_logs.append(
            {
                "batch_index": batch_idx,
                "artifact_dir": artifact_dir,
                "status": result.status,
                "batch_id": result.batch_id,
                "request_count": len(requests),
                "output_count": len(result.outputs),
                "error_count": len(result.errors),
                "elapsed_seconds": elapsed,
                "job_seconds": result.job_seconds,
                "error_reason": result.error_reason,
                "custom_ids": [item["custom_id"] for item in items],
            }
        )
        logger.info(
            "Batch File job %s finished: status=%s outputs=%d errors=%d elapsed=%.1fs",
            batch_idx,
            result.status,
            len(result.outputs),
            len(result.errors),
            elapsed,
        )


def _parse_json(raw: str) -> Optional[dict]:
    stripped = re.sub(r"^```[a-zA-Z]*\s*", "", raw.strip())
    stripped = re.sub(r"\s*```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(stripped[stripped.index("{"):stripped.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        pass
    try:
        return json.loads(stripped[stripped.index("["):stripped.rindex("]") + 1])
    except (ValueError, json.JSONDecodeError):
        pass
    return None


def _append_trace(
    trace_store: Optional[list],
    stage: str,
    system_prompt: str,
    user_text: str,
    video_paths: list[str],
    raw: Optional[str],
    parsed,
    extra: Optional[dict] = None,
) -> None:
    if trace_store is None:
        return
    entry = {
        "stage": stage,
        "video_paths": list(video_paths),
        "system_prompt": system_prompt,
        "user_text": user_text,
        "raw_response": raw,
        "parsed_response": parsed,
    }
    if extra:
        entry.update(extra)
    trace_store.append(entry)


async def _call_stage(
    call_fn,
    stage: str,
    system_prompt: str,
    user_text: str,
    video_paths: list[str],
) -> Optional[str]:
    try:
        return await call_fn(system_prompt, user_text, video_paths, stage=stage)
    except TypeError:
        return await call_fn(system_prompt, user_text, video_paths)


def _normalize_error_points(points_by_dim: dict, limit: int = 5) -> dict:
    """Bound and deduplicate model-supplied descriptions before assigning IDs."""
    output = {}
    for dim in POINT_ID_PREFIX:
        seen = set()
        values = points_by_dim.get(dim, [])
        clean = []
        for point in values if isinstance(values, list) else []:
            description = point.get("description") if isinstance(point, dict) else None
            if not isinstance(description, str) or not description.strip():
                continue
            description = description.strip()
            key = " ".join(description.casefold().split())
            if key not in seen:
                clean.append({"description": description})
                seen.add(key)
        output[dim] = clean[:limit]
    return output


def _normalize_progress_anchors(parsed: dict) -> Optional[dict]:
    """Validate three to five stages and assign their evenly spaced anchor values."""
    anchors = parsed.get("anchors")
    if not isinstance(anchors, dict) or not 3 <= len(anchors) <= 5:
        return None
    try:
        ordered = sorted(anchors.items(), key=lambda item: float(item[0]))
        values = [float(key) for key, _ in ordered]
    except (TypeError, ValueError):
        return None
    if any(not 0 <= value <= 1 for value in values) or len(set(values)) != len(values):
        return None
    if values[0] != 0 or values[-1] != 1:
        return None
    if any(not isinstance(desc, str) or not desc.strip() for _, desc in ordered):
        return None
    return {**parsed, "anchors": {
        str(round(i / (len(ordered) - 1), 2)): desc.strip()
        for i, (_, desc) in enumerate(ordered)
    }}


def _assign_point_ids(points_by_dim: dict[str, list[dict]]) -> dict[str, list[dict]]:
    assigned: dict[str, list[dict]] = {}
    for dim, points in points_by_dim.items():
        prefix = POINT_ID_PREFIX.get(dim)
        assigned_points: list[dict] = []
        for idx, point in enumerate(points or [], start=1):
            assigned_points.append(
                {
                    "id": f"{prefix}_{idx}" if prefix else point.get("id", str(idx)),
                    "description": point.get("description", ""),
                }
            )
        assigned[dim] = assigned_points
    return assigned


def _format_object_summary(canonical_description: dict) -> str:
    objects = canonical_description.get("objects", [])
    if not objects:
        return "[]"
    return json.dumps(objects, indent=2, ensure_ascii=False)


def _attach_object_visual_descriptions(objects: list, alias_map: dict[str, str]) -> list:
    enriched = []
    for obj in objects:
        item = dict(obj)
        alias = alias_map.get(obj.get("name", ""))
        if alias:
            item["visual_description"] = alias
        enriched.append(item)
    return enriched


async def stage1_parse_single_video(video_path: str, task_description: str, call_fn, trace_store: Optional[list] = None) -> Optional[dict]:
    system_prompt, user_text = render_prompt(
        "structure", TASK_DESCRIPTION=task_description,
    )
    raw = await _call_stage(call_fn, "stage1_parse_single_video", system_prompt, user_text, [video_path])
    if raw is None:
        _append_trace(trace_store, "stage1_parse_single_video", system_prompt, user_text, [video_path], raw, None)
        return None
    parsed = _parse_json(raw)
    _append_trace(trace_store, "stage1_parse_single_video", system_prompt, user_text, [video_path], raw, parsed)
    if parsed is None:
        logger.warning(f"Stage1 parse failed: {raw[:200]!r}")
    return parsed


async def stage1_merge_descriptions(descriptions: list, task_description: str, call_fn, trace_store: Optional[list] = None) -> Optional[dict]:
    system_prompt = (
        "You are merging multiple structural descriptions of the same robot task into one canonical description.\n\n"
        "Merging strategy:\n"
        "- objects: take the union, deduplicate by name, keep only objects explicitly named in the Task line; "
        "classify each as \"manipulable\" or \"static\"\n"
        "- subtasks: merge near-identical stages into one; keep a stage only if it appears in the majority of descriptions; "
        "preserve temporal order\n\n"
        "Output one JSON object only. No prose, no markdown fences."
    )
    desc_text = json.dumps(descriptions, indent=2)
    user_text = (
        f"Task: {task_description}\n\n"
        f"Descriptions from {len(descriptions)} successful executions:\n"
        f"{desc_text}\n\n"
        "Rules:\n"
        "- Do not include background, distractor, or catch-all objects\n"
        "- Subtask descriptions should be general enough to cover observed variations, not video-specific\n\n"
        "Required JSON: {\"objects\": [{\"name\": \"...\", \"type\": \"...\"}], "
        "\"subtasks\": [{\"name\": \"...\", \"description\": \"...\", \"end_state\": \"...\"}]}"
    )
    raw = await _call_stage(call_fn, "stage1_merge_descriptions", system_prompt, user_text, [])
    if raw is None:
        _append_trace(trace_store, "stage1_merge_descriptions", system_prompt, user_text, [], raw, None, extra={"description_count": len(descriptions)})
        return None
    parsed = _parse_json(raw)
    _append_trace(trace_store, "stage1_merge_descriptions", system_prompt, user_text, [], raw, parsed, extra={"description_count": len(descriptions)})
    if parsed is None:
        logger.warning(f"Stage1 merge parse failed: {raw[:200]!r}")
    return parsed


async def stage2_subgoal_progress(subtasks: list, task_description: str, call_fn, trace_store: Optional[list] = None) -> Optional[dict]:
    subtask_names = [s["name"] for s in subtasks]
    system_prompt, user_text = render_prompt(
        "progress", TASK_DESCRIPTION=task_description,
        SUBTASK_NAMES=subtasks,
    )
    raw = await _call_stage(call_fn, "stage2_subgoal_progress", system_prompt, user_text, [])
    if raw is None:
        _append_trace(trace_store, "stage2_subgoal_progress", system_prompt, user_text, [], raw, None, extra={"subtasks": subtask_names})
        return None
    parsed = _parse_json(raw)
    _append_trace(trace_store, "stage2_subgoal_progress", system_prompt, user_text, [], raw, parsed, extra={"subtasks": subtask_names})
    if isinstance(parsed, dict) and "anchors" in parsed:
        return _normalize_progress_anchors(parsed)
    logger.warning(f"Stage2 subgoal_progress parse failed: {raw[:200]!r}")
    return None


async def stage2_error_points_single_video(failure_video_path: str, task_description: str, canonical_description: dict, call_fn, trace_store: Optional[list] = None) -> Optional[dict]:
    system_prompt, user_text = render_prompt(
        "failure", TASK_DESCRIPTION=task_description,
        SCENE_OBJECTS=scene_context(canonical_description.get("objects", [])),
    )
    raw = await _call_stage(call_fn, "stage2_error_points_single_video", system_prompt, user_text, [failure_video_path])
    if raw is None:
        _append_trace(trace_store, "stage2_error_points_single_video", system_prompt, user_text, [failure_video_path], raw, None)
        return None
    parsed = _parse_json(raw)
    _append_trace(trace_store, "stage2_error_points_single_video", system_prompt, user_text, [failure_video_path], raw, parsed)
    if isinstance(parsed, dict) and "environmental_constraints" in parsed:
        return _normalize_error_points(parsed, limit=2)
    logger.warning(f"Stage2 single-video error-point parse failed: {raw[:200]!r}")
    return None


async def stage2_merge_error_points(
    per_video_errors: list,
    task_description: str,
    canonical_description: dict,
    call_fn,
    trace_store: Optional[list] = None,
) -> Optional[dict]:
    system_prompt, user_text = render_prompt(
        "merge", TASK_DESCRIPTION=task_description,
        SCENE_OBJECTS=scene_context(canonical_description.get("objects", [])),
        FAILURE_VIDEO_COUNT=len(per_video_errors), CANDIDATES_JSON=per_video_errors,
    )
    raw = await _call_stage(call_fn, "stage2_merge_error_points", system_prompt, user_text, [])
    if raw is None:
        _append_trace(trace_store, "stage2_merge_error_points", system_prompt, user_text, [], raw, None, extra={"candidate_count": len(per_video_errors)})
        return None
    parsed = _parse_json(raw)
    _append_trace(trace_store, "stage2_merge_error_points", system_prompt, user_text, [], raw, parsed, extra={"candidate_count": len(per_video_errors)})
    if isinstance(parsed, dict) and "environmental_constraints" in parsed:
        return _normalize_error_points(parsed, limit=5)
    logger.warning(f"Stage2 merge error-point parse failed: {raw[:200]!r}")
    return None


async def stage3_object_visual_aliases(success_video_paths: list[str], canonical_description: dict, task_description: str, call_fn, trace_store: Optional[list] = None) -> Optional[dict]:
    system_prompt, user_text = render_prompt(
        "visual", TASK_DESCRIPTION=task_description,
        SCENE_OBJECTS=scene_context(canonical_description.get("objects", [])),
    )
    raw = await _call_stage(call_fn, "stage3_object_visual_aliases", system_prompt, user_text, success_video_paths)
    if raw is None:
        _append_trace(trace_store, "stage3_object_visual_aliases", system_prompt, user_text, success_video_paths, raw, None)
        return None
    parsed = _parse_json(raw)
    _append_trace(trace_store, "stage3_object_visual_aliases", system_prompt, user_text, success_video_paths, raw, parsed, extra={"object_count": len(canonical_description.get("objects", []))})
    if isinstance(parsed, dict):
        return parsed
    logger.warning(f"Stage3 object visual aliases parse failed: {raw[:200]!r}")
    return None


async def _parse_success_video(vpath: str, task: str, call_fn, trace_store: Optional[list] = None) -> tuple[str, Optional[dict]]:
    if not os.path.isfile(vpath):
        logger.warning(f"  Missing video {vpath}, skipping")
        return vpath, None
    logger.info(f"  Parsing: {vpath}")
    desc = await stage1_parse_single_video(vpath, task, call_fn, trace_store=trace_store)
    if desc:
        logger.info(f"  -> subtasks: {[s['name'] for s in desc.get('subtasks', [])]}")
    else:
        logger.warning(f"  Failed to parse {vpath}")
    return vpath, desc


async def _analyze_failure_video(vpath: str, task: str, canonical: dict, call_fn, trace_store: Optional[list] = None) -> tuple[str, Optional[dict]]:
    if not os.path.isfile(vpath):
        logger.warning(f"  Missing failure video {vpath}, skipping")
        return vpath, None
    logger.info(f"  Analyzing failed video: {vpath}")
    video_errors = await stage2_error_points_single_video(vpath, task, canonical, call_fn, trace_store=trace_store)
    if video_errors is None:
        logger.warning(f"  Failed to generate error-point candidates for {vpath}")
        return vpath, None
    for dim, pts in video_errors.items():
        logger.info(f"    {dim}: {len(pts)} candidate points")
    return vpath, video_errors


def assemble_evolved_config(
    task: str,
    task_id: Optional[int],
    objects: list,
    subgoal_progress: dict,
    error_points: dict,
    task_key: Optional[str] = None,
) -> dict:
    config = {
        "task": task,
        "objects": objects,
        "dimensions": {
            "subgoal_progress": subgoal_progress,
            "environmental_constraints": {"points": error_points.get("environmental_constraints", [])},
            "motion_specification": {"points": error_points.get("motion_specification", [])},
            "interaction_quality": {"points": error_points.get("interaction_quality", [])},
        },
    }
    if task_key:
        config["task_key"] = task_key
    if task_id is not None:
        config["task_id"] = task_id
    return config


async def _write_generation_logs(
    trace_store: list,
    trace_path: str,
    batch_runner: Optional[BatchFileCallRunner] = None,
) -> None:
    if batch_runner is not None:
        await batch_runner.flush()
        batch_summary_path = os.path.join(
            batch_runner.artifact_root,
            "batch_summary.json",
        )
        with open(batch_summary_path, "w") as f:
            json.dump(batch_runner.batch_logs, f, indent=2)
    os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
    with open(trace_path, "w") as f:
        json.dump(trace_store, f, indent=2)


async def run_single_task(
    args,
    success_videos: list[str],
    failure_videos: list[str],
    task: str,
    task_id: Optional[int],
    suite_guess: Optional[str],
    output_path: str,
    task_key: Optional[str] = None,
) -> None:
    if args.max_success_videos < 1 or args.max_failure_videos < 2:
        raise ValueError("Initialization requires at least one success and two failure videos.")
    success_videos = list(dict.fromkeys(success_videos))
    failure_videos = list(dict.fromkeys(failure_videos))
    if not success_videos or len(failure_videos) < 2:
        raise ValueError(f"{task_key or task}: collect one success and at least two failures first.")
    if len(success_videos) > args.max_success_videos:
        success_videos = random.sample(success_videos, args.max_success_videos)
    failure_videos = failure_videos[:args.max_failure_videos]
    for path in success_videos + failure_videos:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    trace_store: list = []
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    label = _task_label(task_key, suite_guess, task_id)
    trace_path = args.trace_output or os.path.splitext(output_path)[0] + "_trace.json"
    batch_runner = None

    if args.api_mode == "gemini_rest":
        async def call_fn(sys_p, usr_p, video_paths):
            return await _call_gemini(
                args.api_base,
                args.api_key,
                args.model,
                sys_p,
                usr_p,
                video_paths,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
    elif args.api_mode == "openai_batch_file":
        artifact_root = args.batch_file_output_dir or os.path.join(
            os.path.dirname(os.path.abspath(output_path)),
            f"{label}_batch_file",
        )
        os.makedirs(artifact_root, exist_ok=True)
        batch_runner = BatchFileCallRunner(args, artifact_root)

        async def call_fn(sys_p, usr_p, video_paths, stage=None):
            return await batch_runner.call(sys_p, usr_p, video_paths, stage=stage)
    else:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=args.api_base, api_key=args.api_key)

        async def call_fn(sys_p, usr_p, video_paths):
            return await _call_openai(
                client,
                args.model,
                sys_p,
                usr_p,
                video_paths,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body=args.extra_body,
            )

    logger.info(f"=== Task {label}: Stage 1 ===")
    logger.info(f"Using {len(success_videos)} success videos")
    success_results = await asyncio.gather(
        *[_parse_success_video(vpath, task, call_fn, trace_store=trace_store)
          for vpath in success_videos]
    )

    single_descriptions = [desc for _, desc in success_results if desc]
    if not single_descriptions:
        logger.error("Stage 1 produced no descriptions.")
        await _write_generation_logs(trace_store, trace_path, batch_runner)
        return

    if len(single_descriptions) == 1:
        canonical = single_descriptions[0]
    else:
        canonical = await stage1_merge_descriptions(single_descriptions, task, call_fn, trace_store=trace_store)
        if canonical is None:
            canonical = single_descriptions[0]

    subtasks = canonical.get("subtasks", [])

    logger.info(f"=== Task {label}: Stage 2a ===")
    subgoal_progress = await stage2_subgoal_progress(subtasks, task, call_fn, trace_store=trace_store)
    if subgoal_progress is None:
        logger.error("Stage 2a failed.")
        await _write_generation_logs(trace_store, trace_path, batch_runner)
        return

    logger.info(f"=== Task {label}: Stage 2b ===")
    failure_results = await asyncio.gather(
        *[_analyze_failure_video(vpath, task, canonical, call_fn, trace_store=trace_store) for vpath in failure_videos[:args.max_failure_videos]]
    )
    per_video_errors = [{"video_path": vpath, "error_points": video_errors} for vpath, video_errors in failure_results if video_errors is not None]
    error_points = await stage2_merge_error_points(
        per_video_errors,
        task,
        canonical,
        call_fn,
        trace_store=trace_store,
    )
    if error_points is None:
        logger.error("Stage 2b failed.")
        await _write_generation_logs(trace_store, trace_path, batch_runner)
        return
    error_points = _assign_point_ids(error_points)

    logger.info(f"=== Task {label}: Stage 3 ===")
    object_visual_aliases = await stage3_object_visual_aliases(success_videos, canonical, task, call_fn, trace_store=trace_store)
    if object_visual_aliases:
        objects_with_visuals = _attach_object_visual_descriptions(canonical.get("objects", []), object_visual_aliases)
    else:
        objects_with_visuals = canonical.get("objects", [])
        object_visual_aliases = {}

    evolved_config = assemble_evolved_config(
        task,
        task_id,
        objects_with_visuals,
        subgoal_progress,
        error_points,
        task_key=task_key,
    )
    with open(output_path, "w") as f:
        json.dump(evolved_config, f, indent=2)

    await _write_generation_logs(trace_store, trace_path, batch_runner)

    logger.info(f"Done: {output_path}")
    logger.info(f"Trace log: {trace_path}")


def _default_output_path(
    suite_guess: Optional[str],
    task_id: Optional[int],
    task_key: Optional[str] = None,
) -> str:
    label = _task_label(task_key, suite_guess, task_id)
    directory = DEFAULT_EVOLVING_DIR
    if label.startswith("metaworld_"):
        directory = os.path.join(directory, "metaworld")
    return os.path.join(directory, f"{label}_evolved.json")


def _group_eval_dir_videos(eval_dir: str) -> dict[str, dict]:
    grouped: dict[str, dict] = {}
    for task_key, metas in load_videos_from_prepared_dir(eval_dir).items():
        canonical_key = _optional_task_key(task_key)
        if canonical_key is None:
            continue
        group = grouped.setdefault(
            canonical_key,
            {
                "success": [],
                "failure": [],
                "task_description": None,
                "task_id": None,
                "suite": _infer_suite_from_task_key(canonical_key),
            },
        )
        for meta in metas:
            video_path = meta.get("path")
            if not video_path:
                continue
            bucket = "success" if meta.get("success") else "failure"
            group[bucket].append(video_path)
            if group["task_description"] is None and meta.get("task_description"):
                group["task_description"] = meta.get("task_description")
            if group["task_id"] is None:
                meta_task_id = _coerce_int(meta.get("task_id"))
                group["task_id"] = (
                    meta_task_id
                    if meta_task_id is not None
                    else _task_id_from_task_key(canonical_key)
                )
    return grouped


async def run(args):
    if args.eval_dir:
        grouped = _group_eval_dir_videos(args.eval_dir)
        selected_task_keys = set()
        if args.task_key:
            selected_task_keys.add(_canonicalize_task_key(args.task_key))
        if args.task_keys:
            selected_task_keys.update(_canonicalize_task_key(key) for key in args.task_keys)
        selected_task_ids = None
        if args.task_ids:
            selected_task_ids = set(args.task_ids)
        elif args.task_id is not None:
            selected_task_ids = {args.task_id}
        if selected_task_keys:
            grouped = {k: v for k, v in grouped.items() if k in selected_task_keys}
        if selected_task_ids is not None:
            grouped = {k: v for k, v in grouped.items() if v.get("task_id") in selected_task_ids}
        if not grouped:
            logger.error("No matching eval videos found.")
            sys.exit(1)

        for task_key, videos in sorted(grouped.items()):
            task_id = videos.get("task_id")
            suite_guess = videos.get("suite") or _infer_suite_from_task_key(task_key)
            task = (
                args.task
                or videos.get("task_description")
                or _load_task_description(task_key, args.task_description_file)
            )
            if task is None:
                logger.warning(f"Skipping {task_key}: task description not found.")
                continue
            single_selected = len(grouped) == 1
            output_path = (
                args.output
                if single_selected and args.output
                else _default_output_path(suite_guess, task_id, task_key=task_key)
            )
            await run_single_task(
                args,
                videos["success"],
                videos["failure"],
                task,
                task_id,
                suite_guess,
                output_path,
                task_key=task_key,
            )
        return

    success_videos = list(args.success_videos or [])
    failure_videos = list(args.failure_videos or [])
    task = args.task
    task_id = args.task_id
    task_key = _optional_task_key(args.task_key)
    suite_guess = _infer_suite_from_task_key(task_key) if task_key else "libero"

    if args.log_dir:
        disc_succ, disc_fail, disc_task, disc_tid, disc_task_key = discover_videos_from_log_dir(
            args.log_dir,
            task_id=task_id,
            task_key=task_key,
            max_success=args.max_success_videos,
            max_failure=args.max_failure_videos,
        )
        if not success_videos:
            success_videos = disc_succ
        if not failure_videos:
            failure_videos = disc_fail
        if task is None and disc_task:
            task = disc_task
        if task_id is None and disc_tid is not None:
            task_id = disc_tid
        if task_key is None and disc_task_key is not None:
            task_key = disc_task_key
        dir_name = os.path.basename(args.log_dir.rstrip("/"))
        for p in dir_name.split("-"):
            if p.startswith("libero"):
                suite_guess = "_".join(p.split("_")[:2])
                break

    if task is None and task_key:
        task = _load_task_description(task_key, args.task_description_file)
    if task is None:
        logger.error("Task description not provided. Use --task, --log_dir, or --eval_dir.")
        sys.exit(1)
    if task_id is None and task_key is None:
        logger.error("task_id/task_key not set.")
        sys.exit(1)

    output_path = args.output or _default_output_path(suite_guess, task_id, task_key=task_key)
    await run_single_task(
        args,
        success_videos,
        failure_videos,
        task,
        task_id,
        suite_guess,
        output_path,
        task_key=task_key,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate evolved rubric config from log videos or flat eval-video directories."
    )
    parser.add_argument("--log_dir", default=None)
    parser.add_argument(
        "--eval_dir",
        default=None,
        help="Flat/prepared eval video directory, e.g. vlm_eval/data/eval-rubrics-rl-libero-goal-traj1",
    )
    parser.add_argument("--success_videos", nargs="+", default=[])
    parser.add_argument("--failure_videos", nargs="*", default=[])
    parser.add_argument("--task", default=None)
    parser.add_argument("--task_id", type=int, default=None)
    parser.add_argument("--task_key", default=None, help="Stable task key, e.g. robotwin_beat_block_hammer.")
    parser.add_argument("--task_keys", nargs="+", default=None, help="Optional task keys to process with --eval_dir.")
    parser.add_argument("--task_ids", nargs="+", type=int, default=None, help="Optional list of task IDs to process, e.g. --task_ids 5 6 7")
    parser.add_argument("--output", default=None)
    parser.add_argument("--task_description_file", default=None, help="Canonical task-description mapping; MetaWorld keys fall back to src/RLinf/rlinf/envs/metaworld/metaworld_config.json.")
    parser.add_argument("--api_base", default=os.environ.get("VLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--api_key", default=os.environ.get("VLM_API_KEY", ""))
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--api_mode", default="openai", choices=["openai", "gemini_rest", "openai_batch_file"])
    parser.add_argument("--extra_body_json", default=None, help="Extra JSON object merged into OpenAI-compatible request bodies, e.g. '{\"enable_thinking\": false}'.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_success_videos", type=int, default=1)
    parser.add_argument("--max_failure_videos", type=int, default=5)
    parser.add_argument("--trace_output", default=None, help="Path for raw/parsed stage trace log. Defaults to {output_stem}_trace.json.")
    parser.add_argument("--batch_file_client", default=DEFAULT_BATCH_FILE_CLIENT)
    parser.add_argument("--batch_file_endpoint", default="/v1/chat/completions")
    parser.add_argument("--batch_file_completion_window", default="24h")
    parser.add_argument("--batch_file_poll_interval", type=float, default=15.0)
    parser.add_argument("--batch_file_timeout", type=float, default=1800.0)
    parser.add_argument("--batch_file_batch_size", type=int, default=16)
    parser.add_argument("--batch_file_flush_interval", type=float, default=0.2)
    parser.add_argument("--batch_file_output_dir", default=None, help="Directory for Batch File input/output/meta artifacts.")
    parser.add_argument(
        "--batch_file_redact_reasoning",
        action="store_true",
        help="Redact provider reasoning_content in Batch File output.jsonl artifacts.",
    )

    parser.add_argument("--seed", type=int, default=42, help="Seed for initial video selection.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    random.seed(args.seed)
    if not args.api_key:
        parser.error("Set VLM_API_KEY or pass --api_key before calling the judge.")
    args.extra_body = _parse_extra_body_json(args.extra_body_json)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
