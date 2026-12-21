"""
Report generation and structured result storage.

Output layout:
  {output_dir}/{run_ts}/
    summary.json                     — per-task, per-model aggregate stats
    all_records.csv                  — one row per model/task/video score
    all_records.json                 — same rows in structured JSON form
    {task_key}/
      selected_videos.json           — which videos were selected
      {model_name}/
        records.json                 — full per-video results (no PIL frames)
        report.txt                   — human-readable table
        prompt.txt                   — exact prompt sent to the VLM
"""

import csv
import glob
import json
import os
from datetime import datetime

import numpy as np

from model.rubrics import SCORE_KEYS, format_error_ids, is_evolved_format, score_keys_for_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mean(vals: list) -> float:
    return float(np.mean(vals)) if vals else float("nan")


def _strip_frames(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("key_frames",)}


def _score_keys_from_results(results: list[dict]) -> list[str]:
    for r in results:
        scores = r.get("scores")
        if not scores:
            continue
        keys = list(scores.keys())
        if any(k in scores for k in SCORE_KEYS):
            return [k for k in SCORE_KEYS if k in scores] + [
                k for k in keys if k not in SCORE_KEYS
            ]
        return keys
    return SCORE_KEYS


def _json_cell(value) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _usage_value(usage: dict | None, key: str) -> int:
    if not isinstance(usage, dict):
        return 0
    value = usage.get(key)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _sum_usage(results: list[dict], key: str) -> int:
    return sum(_usage_value(r.get("usage"), key) for r in results)


def _collect_record_rows(run_dir: str) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    score_keys: list[str] = []
    seen_score_keys: set[str] = set()

    pattern = os.path.join(run_dir, "*", "*", "records.json")
    for records_path in sorted(glob.glob(pattern)):
        model_dir = os.path.dirname(records_path)
        task_dir = os.path.dirname(model_dir)
        task_id_from_dir = os.path.basename(task_dir)
        model_dir_name = os.path.basename(model_dir)
        try:
            with open(records_path) as f:
                records = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        for idx, record in enumerate(records):
            record_task_id = record.get("task_id")
            if record_task_id is None or record_task_id == "":
                record_task_id = task_id_from_dir
            record_task_key = record.get("task_key") or task_id_from_dir
            scores = record.get("scores") or {}
            if any(k in scores for k in SCORE_KEYS):
                for key in SCORE_KEYS:
                    if key in scores and key not in seen_score_keys:
                        score_keys.append(key)
                        seen_score_keys.add(key)
            for key in scores:
                if key not in seen_score_keys:
                    score_keys.append(key)
                    seen_score_keys.add(key)

            row = {
                "task_key": record_task_key,
                "task_id": record_task_id,
                "task_description": record.get("task_description", ""),
                "model": record.get("model") or model_dir_name,
                "video": record.get("video", ""),
                "short": record.get("short", ""),
                "success": record.get("success"),
                "rubric_format": record.get("rubric_format", ""),
                "input_mode": record.get("input_mode", ""),
                "total_frames": record.get("total_frames"),
                "key_frames_n": record.get("key_frames_n"),
                "api_latency_s": record.get("api_latency_s"),
                "prompt_tokens": _usage_value(record.get("usage"), "prompt_tokens"),
                "completion_tokens": _usage_value(
                    record.get("usage"), "completion_tokens"
                ),
                "total_tokens": _usage_value(record.get("usage"), "total_tokens"),
                "rubric_reward": record.get("rubric_reward"),
                "fallback": record.get("fallback"),
                "fallback_reason": record.get("fallback_reason", ""),
                "arm_summary": record.get("arm_summary", ""),
                "errors": record.get("errors"),
                "explanations": record.get("explanations"),
                "usage": record.get("usage"),
                "record_index": idx,
                "records_path": os.path.relpath(records_path, run_dir),
            }
            row.update({f"score_{key}": scores.get(key) for key in scores})
            rows.append(row)

    return rows, score_keys


def save_run_records_table(run_dir: str) -> tuple[str, str, int]:
    """Write run-level flattened records as CSV and JSON."""
    rows, score_keys = _collect_record_rows(run_dir)
    csv_path = os.path.join(run_dir, "all_records.csv")
    json_path = os.path.join(run_dir, "all_records.json")

    base_fields = [
        "task_key",
        "task_id",
        "task_description",
        "model",
        "video",
        "short",
        "success",
        "rubric_format",
        "input_mode",
        "total_frames",
        "key_frames_n",
        "api_latency_s",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "rubric_reward",
        "fallback",
        "fallback_reason",
        "arm_summary",
    ]
    score_fields = [f"score_{key}" for key in score_keys]
    tail_fields = ["errors", "explanations", "usage", "record_index", "records_path"]
    fields = base_fields + score_fields + tail_fields

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["errors"] = _json_cell(out.get("errors"))
            out["explanations"] = _json_cell(out.get("explanations"))
            out["usage"] = _json_cell(out.get("usage"))
            writer.writerow(out)

    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    return csv_path, json_path, len(rows)


# ---------------------------------------------------------------------------
# Per-model report text
# ---------------------------------------------------------------------------

def build_report_lines(
    results: list[dict],
    cfg: dict,
    task_description: str,
    describe_only: bool = False,
) -> list[str]:
    rubric_format = results[0].get("rubric_format", "classic") if results else "unknown"
    model_name = cfg.get("model_label", cfg["vlm_model"])
    input_mode = results[0].get("input_mode", "image_sequence") if results else "unknown"

    lines = [
        "=== VLM Rubrics Evaluation Report ===",
        f"  model:          {model_name}",
        *(
            [f"  vlm_model:      {cfg['vlm_model']}"]
            if model_name != cfg["vlm_model"]
            else []
        ),
        f"  api_base:       {cfg['vlm_api_base']}",
        f"  task:           {task_description}",
        f"  rubric_format:  {rubric_format}",
        f"  mode:           {'describe video' if describe_only else 'score video'}",
        f"  input_mode:     {input_mode}",
        f"  frame_interval: {cfg['frame_interval']}  max_frames: {cfg['max_frames']}",
        f"  videos:         {len(results)}",
        f"  run_at:         {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    if describe_only:
        hdr = f"{'episode':<14} {'frm':>5} {'kf':>3} {'lat(s)':>7}  result"
        lines += [hdr, "-" * len(hdr)]
        for r in results:
            result = f"ERR ({r['fallback_reason']})" if r["fallback"] else "ok"
            lines.append(
                f"{r['short']:<14} {r['total_frames']:>5} "
                f"{r['key_frames_n']:>3} {r['api_latency_s']:>7.2f}  {result}"
            )
        fallback_n = sum(1 for r in results if r["fallback"])
        latencies = [r["api_latency_s"] for r in results]
        prompt_tokens = _sum_usage(results, "prompt_tokens")
        completion_tokens = _sum_usage(results, "completion_tokens")
        total_tokens = _sum_usage(results, "total_tokens")
        lines += [
            "-" * len(hdr),
            "",
            "Summary:",
            f"  total evaluated:  {len(results)}",
            f"  failed requests:  {fallback_n}/{len(results)}",
            f"  api latency:      mean={_mean(latencies):.2f}s  "
            f"min={min(latencies):.2f}s  max={max(latencies):.2f}s",
            f"  tokens:           prompt={prompt_tokens}  "
            f"completion={completion_tokens}  total={total_tokens}",
            "",
            "=" * 60,
            "Direct Outputs",
            "=" * 60,
        ]
        for r in results:
            lines.append(f"\n[{r['short']}]")
            if r["fallback"]:
                lines.append(f"ERROR: {r['fallback_reason']}")
            else:
                lines.append(r.get("description_output") or r.get("raw_model_output") or "")
        return lines

    col = 8
    name_w = 14
    abbrs = {
        "subgoal_progress": "progress",
        "environmental_constraints": "env",
        "motion_specification": "motion",
        "interaction_quality": "interact",
    }
    score_keys = _score_keys_from_results(results)
    hdr = f"{'episode':<{name_w}} {'frm':>5} {'kf':>3} {'lat(s)':>7}"
    for k in score_keys:
        hdr += f"  {abbrs.get(k, k):>{col}}"
    hdr += f"  {'reward':>7}  fallback"
    lines += [hdr, "-" * len(hdr)]

    for r in results:
        sc = r["scores"]
        dim_str = (
            "".join(f"  {sc.get(k, float('nan')):>{col}.3f}" for k in score_keys)
            if sc is not None
            else "  " + f"{'N/A':{col}}" * len(score_keys)
        )
        fallback_str = f"YES ({r['fallback_reason']})" if r["fallback"] else "no"
        lines.append(
            f"{r['short']:<{name_w}} {r['total_frames']:>5} "
            f"{r['key_frames_n']:>3} {r['api_latency_s']:>7.2f}"
            f"{dim_str}  {r['rubric_reward']:>7.4f}  {fallback_str}"
        )

    lines.append("-" * len(hdr))

    success_r = [r for r in results if r["success"]]
    fail_r = [r for r in results if not r["success"]]
    valid_r = [r for r in results if r["scores"] is not None]
    fallback_n = sum(1 for r in results if r["fallback"])
    latencies = [r["api_latency_s"] for r in results]
    prompt_tokens = _sum_usage(results, "prompt_tokens")
    completion_tokens = _sum_usage(results, "completion_tokens")
    total_tokens = _sum_usage(results, "total_tokens")

    lines += [
        "",
        "Summary:",
        f"  total evaluated:  {len(results)}",
        f"  fallback rate:    {fallback_n}/{len(results)}",
        f"  api latency:      mean={_mean(latencies):.2f}s  "
        f"min={min(latencies):.2f}s  max={max(latencies):.2f}s",
        f"  tokens:           prompt={prompt_tokens}  "
        f"completion={completion_tokens}  total={total_tokens}",
        f"  mean reward (success n={len(success_r)}):  "
        f"{_mean([r['rubric_reward'] for r in success_r]):.4f}",
        f"  mean reward (fail    n={len(fail_r)}):  "
        f"{_mean([r['rubric_reward'] for r in fail_r]):.4f}",
    ]

    if valid_r:
        lines += ["", "Dimension averages (non-fallback):"]
        for k in score_keys:
            vals = [r["scores"][k] for r in valid_r if r["scores"] and k in r["scores"]]
            if vals:
                lines.append(f"  {k:<30}  {_mean(vals):.3f}  (n={len(vals)})")

    expl_r = [r for r in results if r.get("explanations")]
    if expl_r:
        lines += ["", "=" * 60, "Explanations", "=" * 60]
        for r in expl_r:
            lines.append(f"\n[{r['short']}]  success={r['success']}  reward={r['rubric_reward']:.4f}")
            if r.get("rubric_format") == "evolved":
                score = (
                    r["scores"].get("subgoal_progress", float("nan")) if r["scores"] else float("nan")
                )
                expl = r["explanations"].get("subgoal_progress", "—")
                lines.append(f"  subgoal_progress ({score:.3f}): {expl}")
            else:
                for k in score_keys:
                    score = (
                        r["scores"].get(k, float("nan")) if r["scores"] else float("nan")
                    )
                    expl = r["explanations"].get(k, "—")
                    lines.append(f"  {k} ({score:.3f}): {expl}")

    summary_r = [r for r in results if r.get("arm_summary")]
    if summary_r:
        lines += ["", "=" * 60, "Arm Summaries", "=" * 60]
        for r in summary_r:
            lines.append(f"\n[{r['short']}]  success={r['success']}  reward={r['rubric_reward']:.4f}")
            lines.append(f"  {r['arm_summary']}")

    error_r = [r for r in results if r.get("errors")]
    if error_r:
        lines += ["", "=" * 60, "Error Items", "=" * 60]
        for r in error_r:
            lines.append(f"\n[{r['short']}]  success={r['success']}  reward={r['rubric_reward']:.4f}")
            for dim in ("environmental_constraints", "motion_specification", "interaction_quality"):
                lines.append(f"  {dim}: {format_error_ids(r['errors'], dim)}")

    return lines


# ---------------------------------------------------------------------------
# Structured saving
# ---------------------------------------------------------------------------

def _model_dir_name(model_name: str) -> str:
    """Sanitise model name for use as directory component."""
    return model_name.replace("/", "_").replace(":", "_").replace(" ", "_")


def save_task_results(
    task_id: str,
    task_description: str,
    video_metas: list[dict],
    results_by_model: dict[str, list[dict]],
    model_cfgs: dict[str, dict],
    rubric_config: dict,
    run_dir: str,
    task_key: str | None = None,
    describe_only: bool = False,
) -> dict:
    """
    Write per-model records, report, and prompt for one task.

    Returns a summary dict (task_key, task_id, task_description, per-model stats).
    """
    task_key = task_key or rubric_config.get("task_key") or task_id
    task_dir = os.path.join(run_dir, task_key)
    os.makedirs(task_dir, exist_ok=True)

    # Save selected video list
    with open(os.path.join(task_dir, "selected_videos.json"), "w") as f:
        json.dump(
            [{k: v for k, v in m.items() if k != "path"} for m in video_metas],
            f, indent=2, ensure_ascii=False,
        )

    task_summary: dict = {
        "task_key": task_key,
        "task_id": task_id,
        "task_description": task_description,
        "n_videos": len(video_metas),
        "n_success": sum(1 for m in video_metas if m["success"]),
        "n_fail": sum(1 for m in video_metas if not m["success"]),
        "models": {},
    }

    for model_name, results in results_by_model.items():
        cfg = model_cfgs.get(model_name, {})
        model_dir = os.path.join(task_dir, _model_dir_name(model_name))
        os.makedirs(model_dir, exist_ok=True)

        # records.json (no PIL frames)
        records = []
        for r in results:
            record = _strip_frames(r)
            record.setdefault("task_key", task_key)
            record.setdefault("task_id", task_id)
            record["task_description"] = task_description
            records.append(record)
        with open(os.path.join(model_dir, "records.json"), "w") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        # report.txt
        report_lines = build_report_lines(results, cfg, task_description, describe_only=describe_only)
        report_text = "\n".join(report_lines)
        with open(os.path.join(model_dir, "report.txt"), "w") as f:
            f.write(report_text + "\n")

        # prompt.txt
        if results:
            with open(os.path.join(model_dir, "prompt.txt"), "w") as f:
                f.write("=== SYSTEM PROMPT ===\n")
                f.write(results[0].get("system_prompt", ""))
                f.write("\n\n=== USER PROMPT ===\n")
                f.write(results[0].get("user_prompt", ""))
                f.write("\n")

        # Model-level stats for summary
        valid = [r for r in results if r["scores"] is not None]
        fallback_n = sum(1 for r in results if r["fallback"])
        latencies = [r["api_latency_s"] for r in results]
        model_stats: dict = {
            "n_scored": len(valid),
            "n_fallback": fallback_n,
            "mean_latency_s": round(_mean(latencies), 3),
            "prompt_tokens": _sum_usage(results, "prompt_tokens"),
            "completion_tokens": _sum_usage(results, "completion_tokens"),
            "total_tokens": _sum_usage(results, "total_tokens"),
            "mean_reward": round(_mean([r["rubric_reward"] for r in results]), 4),
            "mean_reward_success": round(
                _mean([r["rubric_reward"] for r in results if r["success"]]), 4
            ),
            "mean_reward_fail": round(
                _mean([r["rubric_reward"] for r in results if not r["success"]]), 4
            ),
        }
        dim_keys = (
            score_keys_for_config(rubric_config)
            if is_evolved_format(rubric_config)
            else list(rubric_config.get("dimensions", {}).keys())
        )
        if valid:
            model_stats["dim_averages"] = {
                k: round(
                    _mean([r["scores"][k] for r in valid if r["scores"] and k in r["scores"]]), 3
                )
                for k in dim_keys
            }
        task_summary["models"][model_name] = model_stats

    return task_summary


def save_run_summary(
    task_summaries: list[dict],
    run_dir: str,
    run_ts: str,
    args_info: dict,
) -> None:
    """Write the top-level summary.json for the entire run."""
    summary = {
        "run_ts": run_ts,
        "args": args_info,
        "tasks": task_summaries,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
