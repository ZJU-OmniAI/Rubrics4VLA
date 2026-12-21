#!/usr/bin/env python3
"""
conda run -n vlm_eval python vlm_eval/manual_score_videos.py \
  --eval-video-dir /path/to/rubrics4vla/vlm_eval/data_less/eval-rubrics-rl-libero-goal-traj1 \
  --prefer-evolved \
  --host 127.0.0.1 \
  --port 7860

Local browser UI for human rubric scoring of evaluation videos.
"""

import argparse
import csv
import json
import mimetypes
import os
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if not __package__:
    sys.path[:0] = [_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "src/RLinf")]

from model.rubrics import (
    EVOLVED_PROGRESS_DIM,
    SCORE_KEYS,
    compute_quality_scores_from_errors,
    fuse_reward,
    is_evolved_format,
    load_rubric_configs,
    normalize_anchor_score,
    normalize_error_point_scoring,
    ordered_dimension_items,
    progress_anchor_items,
    score_keys_for_config,
)
from utils.video_utils import load_videos_from_prepared_dir

_VLM_EVAL_DIR = os.path.abspath(os.path.dirname(__file__))
_DEFAULT_EVAL_VIDEO_DIR = os.path.join(
    _VLM_EVAL_DIR, "data_less", "eval-rubrics-rl-libero-goal-traj1"
)
_DEFAULT_RUBRICS_DIR = os.path.join(_ROOT, "rubrics_configs")
_DEFAULT_OUTPUT_ROOT = os.path.join(_VLM_EVAL_DIR, "result")
def _load_videos(eval_video_dir: str, task_ids: set[str] | None) -> dict[str, list[dict]]:
    return load_videos_from_prepared_dir(
        eval_video_dir,
        task_ids=sorted(task_ids) if task_ids is not None else None,
    )


def _json_cell(value) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _read_rows(json_path: str) -> list[dict]:
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _write_rows(output_dir: str, rows: list[dict]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "all_records.json")
    csv_path = os.path.join(output_dir, "all_records.csv")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    score_keys = []
    seen = set()
    standard_score_fields = [f"score_{key}" for key in SCORE_KEYS]
    for row in rows:
        for key in standard_score_fields:
            if key in row and key not in seen:
                score_keys.append(key)
                seen.add(key)
        for key in row:
            if key.startswith("score_") and key not in seen:
                score_keys.append(key)
                seen.add(key)

    fields = [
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
        "rubric_reward",
        "fallback",
        "fallback_reason",
        *score_keys,
        "errors",
        "explanations",
        "annotator",
        "updated_at",
        "record_index",
        "records_path",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["errors"] = _json_cell(out.get("errors"))
            out["explanations"] = _json_cell(out.get("explanations"))
            writer.writerow(out)


def _row_key(row: dict) -> tuple[str, str, str]:
    return (
        str(row.get("task_key") or row.get("task_id", "")),
        row.get("model", ""),
        row.get("video", ""),
    )


def _validate_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


class ManualScoringApp:
    def __init__(
        self,
        eval_video_dir: str,
        rubrics_dir: str,
        output_dir: str,
        prefer_evolved: bool,
        task_ids: set[str] | None,
        annotator: str,
        error_point_scoring: dict | None = None,
    ):
        self.eval_video_dir = os.path.abspath(eval_video_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.prefer_evolved = prefer_evolved
        self.annotator = annotator
        self.error_point_scoring = normalize_error_point_scoring(error_point_scoring)
        self.rubrics_by_id, _ = load_rubric_configs(
            rubrics_dir, prefer_evolved=prefer_evolved
        )
        self.videos_by_task = _load_videos(self.eval_video_dir, task_ids)
        missing = [tid for tid in self.videos_by_task if tid not in self.rubrics_by_id]
        for tid in missing:
            del self.videos_by_task[tid]
        self.video_by_key = {
            (task_id, video["fname"]): video
            for task_id, videos in self.videos_by_task.items()
            for video in videos
        }
        self.rows_path = os.path.join(self.output_dir, "all_records.json")
        self.rows = _read_rows(self.rows_path)

    def rubric_payload(self, task_key: str) -> dict:
        rubric = self.rubrics_by_id[task_key]
        return {
            "task": rubric.get("task", task_key),
            "task_key": task_key,
            "task_id": task_key,
            "legacy_task_id": rubric.get("task_id"),
            "rubric_format": "evolved" if is_evolved_format(rubric) else "classic",
            "objects": rubric.get("objects", []),
            "dimensions": dict(ordered_dimension_items(rubric)),
            "error_point_scoring": self.error_point_scoring,
            "progress_anchors": [
                {"value": value, "label": raw, "description": desc}
                for raw, value, desc in progress_anchor_items(rubric)
            ],
            "score_keys": score_keys_for_config(rubric),
        }

    def state(self) -> dict:
        tasks = []
        for task_key, videos in sorted(self.videos_by_task.items()):
            rubric = self.rubrics_by_id[task_key]
            tasks.append({
                "task_key": task_key,
                "task_id": task_key,
                "legacy_task_id": rubric.get("task_id"),
                "task_description": rubric.get("task", task_key),
                "rubric_format": "evolved" if is_evolved_format(rubric) else "classic",
                "videos": [
                    {
                        "fname": video["fname"],
                        "task_key": video.get("task_key") or task_key,
                        "task_id": video.get("task_id"),
                        "short": video["short"],
                        "trial": video["trial"],
                        "success": video["success"],
                        "video_url": (
                            f"/video?task={quote(task_key)}&name={quote(video['fname'])}"
                        ),
                    }
                    for video in videos
                ],
            })
        return {
            "tasks": tasks,
            "rubrics": {task["task_key"]: self.rubric_payload(task["task_key"]) for task in tasks},
            "records": {
                f"{row.get('task_key') or row.get('task_id')}::{row.get('video')}": row
                for row in self.rows
                if row.get("model") == "human"
            },
            "output_dir": self.output_dir,
            "error_point_scoring": self.error_point_scoring,
        }

    def save(self, payload: dict) -> dict:
        task_key = str(payload.get("task_key") or payload.get("task_id") or "")
        video_name = str(payload.get("video", ""))
        if (task_key, video_name) not in self.video_by_key:
            raise ValueError("unknown video")
        if task_key not in self.rubrics_by_id:
            raise ValueError("unknown task")

        video = self.video_by_key[(task_key, video_name)]
        rubric = self.rubrics_by_id[task_key]
        legacy_task_id = rubric.get("task_id")
        if legacy_task_id is None:
            legacy_task_id = task_key
        rubric_format = "evolved" if is_evolved_format(rubric) else "classic"
        errors = payload.get("errors") if isinstance(payload.get("errors"), dict) else {}

        scores = {}
        if rubric_format == "evolved":
            progress_score = normalize_anchor_score(
                (payload.get("scores") or {}).get(EVOLVED_PROGRESS_DIM),
                rubric,
            )
            if progress_score is None:
                raise ValueError("subgoal_progress must be one of the rubric anchor values")
            scores[EVOLVED_PROGRESS_DIM] = progress_score
            cleaned_errors = {}
            for dim_name, dim_cfg in ordered_dimension_items(rubric):
                if dim_name == EVOLVED_PROGRESS_DIM or not dim_cfg.get("points"):
                    continue
                allowed = {pt.get("id") for pt in dim_cfg.get("points", [])}
                raw_ids = errors.get(dim_name, [])
                if not isinstance(raw_ids, list):
                    raw_ids = []
                cleaned_errors[dim_name] = [
                    pid for pid in raw_ids if isinstance(pid, str) and pid in allowed
                ]
            errors = cleaned_errors
            scores.update(
                compute_quality_scores_from_errors(
                    rubric,
                    errors,
                    scoring_config=self.error_point_scoring,
                )
            )
        else:
            errors = None
            for key in score_keys_for_config(rubric):
                scores[key] = _validate_float((payload.get("scores") or {}).get(key))

        success = bool(payload.get("success", video["success"]))
        row = {
            "task_key": task_key,
            "task_id": legacy_task_id,
            "task_description": rubric.get("task", task_key),
            "model": "human",
            "video": video_name,
            "short": video["short"],
            "success": success,
            "rubric_format": rubric_format,
            "input_mode": "video",
            "total_frames": "",
            "key_frames_n": "",
            "api_latency_s": "",
            "rubric_reward": round(fuse_reward(scores, 1.0 if success else 0.0), 4),
            "fallback": False,
            "fallback_reason": "",
            "errors": errors,
            "explanations": None,
            "annotator": self.annotator,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "record_index": 0,
            "records_path": "all_records.json",
        }
        row.update({f"score_{key}": value for key, value in scores.items()})

        keyed = {_row_key(existing): existing for existing in self.rows}
        keyed[_row_key(row)] = row
        self.rows = sorted(keyed.values(), key=lambda r: (
            str(r.get("task_key") or r.get("task_id", "")),
            r.get("model", ""),
            r.get("video", ""),
        ))
        for idx, existing in enumerate(self.rows):
            existing["record_index"] = idx
        _write_rows(self.output_dir, self.rows)
        return row


HTML = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Manual VLM Rubric Scoring</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f7f4;
      --ink: #1f2933;
      --muted: #65717f;
      --line: #d7d9d2;
      --panel: #ffffff;
      --accent: #176b87;
      --accent-2: #b54708;
      --ok: #137333;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    header {
      height: 48px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      border-bottom: 1px solid var(--line);
      background: #fbfbf8;
    }
    h1 { font-size: 16px; margin: 0; font-weight: 700; }
    .path { color: var(--muted); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 60vw; }
    main {
      height: calc(100vh - 48px);
      display: grid;
      grid-template-columns: 280px minmax(360px, 1fr) 430px;
      min-height: 0;
    }
    aside, section {
      min-height: 0;
      overflow: auto;
      border-right: 1px solid var(--line);
      background: var(--panel);
    }
    .workspace { background: #eef0eb; padding: 14px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
    .toolbar, .savebar {
      display: flex;
      gap: 8px;
      align-items: center;
      min-height: 40px;
    }
    select, input[type="text"], textarea {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      background: #fff;
      color: var(--ink);
      font: inherit;
    }
    textarea { min-height: 76px; resize: vertical; line-height: 1.35; }
    button {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--ink);
      padding: 8px 10px;
      font: inherit;
      cursor: pointer;
      min-height: 36px;
    }
    button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    button:hover { border-color: var(--accent); }
    .video-wrap {
      flex: 1;
      min-height: 0;
      display: grid;
      place-items: center;
      background: #111;
      border-radius: 6px;
      overflow: hidden;
    }
    video { width: 100%; height: 100%; object-fit: contain; background: #111; }
    .side-title { padding: 14px 14px 8px; font-weight: 700; font-size: 13px; color: var(--muted); text-transform: uppercase; }
    .task, .video-item {
      padding: 10px 14px;
      border-top: 1px solid var(--line);
      cursor: pointer;
    }
    .task.active, .video-item.active { background: #e8f2f5; border-left: 4px solid var(--accent); padding-left: 10px; }
    .task-name, .video-name { font-weight: 650; font-size: 14px; }
    .sub { margin-top: 3px; color: var(--muted); font-size: 12px; }
    .rubric { padding: 14px; border-right: 0; }
    .block { border-top: 1px solid var(--line); padding: 14px 0; }
    .block:first-child { border-top: 0; padding-top: 0; }
    .dim-head { display: flex; justify-content: space-between; gap: 10px; font-weight: 700; font-size: 14px; }
    .desc { color: var(--muted); font-size: 13px; line-height: 1.4; margin-top: 4px; }
    .anchors { margin-top: 8px; font-size: 12px; line-height: 1.35; color: #3f4a56; }
    .slider-row { display: grid; grid-template-columns: 1fr 54px; gap: 10px; align-items: center; margin-top: 10px; }
    input[type="range"] { width: 100%; accent-color: var(--accent); }
    .num { text-align: right; font-variant-numeric: tabular-nums; color: var(--accent); font-weight: 700; }
    .anchor-options { display: grid; gap: 8px; margin-top: 10px; }
    .anchor-option {
      display: grid;
      grid-template-columns: 20px 52px 1fr;
      gap: 8px;
      align-items: start;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      background: #fff;
      font-size: 13px;
      line-height: 1.35;
    }
    .anchor-option.selected { border-color: var(--accent); background: #e8f2f5; }
    .anchor-value { color: var(--accent); font-weight: 700; font-variant-numeric: tabular-nums; }
    .check {
      display: grid;
      grid-template-columns: 20px 1fr;
      gap: 8px;
      align-items: start;
      margin-top: 10px;
      font-size: 13px;
      line-height: 1.35;
    }
    .status { color: var(--ok); font-size: 13px; min-height: 18px; }
    .saved { color: var(--ok); }
    @media (max-width: 1000px) {
      main { grid-template-columns: 220px 1fr; }
      .rubric { grid-column: 1 / -1; border-top: 1px solid var(--line); }
    }
  </style>
</head>
<body>
  <header>
    <h1>Manual Rubric Scoring</h1>
    <div class="path" id="outputPath"></div>
  </header>
  <main>
    <aside>
      <div class="side-title">Tasks</div>
      <div id="tasks"></div>
      <div class="side-title">Videos</div>
      <div id="videos"></div>
    </aside>
    <section class="workspace">
      <div class="toolbar">
        <button id="prevBtn">Prev</button>
        <button id="nextBtn">Next</button>
        <select id="jumpSelect"></select>
      </div>
      <div class="video-wrap"><video id="video" controls></video></div>
      <div class="savebar">
        <button class="primary" id="saveBtn">Save</button>
        <button id="saveNextBtn">Save Next</button>
        <div class="status" id="status"></div>
      </div>
    </section>
    <section class="rubric">
      <div id="rubric"></div>
    </section>
  </main>
  <script>
    let state = null;
    let taskIndex = 0;
    let videoIndex = 0;
    let form = {};

    const $ = (id) => document.getElementById(id);
    const keyOf = (task, video) => `${task.task_key || task.task_id}::${video.fname}`;
    const currentTask = () => state.tasks[taskIndex];
    const currentVideo = () => currentTask().videos[videoIndex];
    const currentRubric = () => state.rubrics[currentTask().task_key || currentTask().task_id];

    function scoreValue(name) {
      return Number((form.scores || {})[name] ?? 0);
    }

    function scoreErrorDimension(rubric, name) {
      const scoring = rubric.error_point_scoring || state.error_point_scoring || {mode: "zero_on_any", deduct_per_error: 0.5};
      const mode = scoring.mode || "zero_on_any";
      const dim = (rubric.dimensions || {})[name] || {};
      const allowed = new Set((dim.points || []).map(pt => pt.id));
      const selected = new Set(((form.errors || {})[name] || []).filter(id => allowed.has(id)));
      const n = selected.size;
      if (n <= 0) return 1;
      if (mode === "fixed_deduct") {
        const deduct = Number(scoring.deduct_per_error ?? 0.5);
        return Math.max(0, 1 - n * deduct);
      }
      if (mode === "even_split") {
        const total = (dim.points || []).length;
        return total <= 0 ? 1 : Math.max(0, 1 - n / total);
      }
      return 0;
    }

    function setStatus(text, cls = "") {
      $("status").textContent = text;
      $("status").className = `status ${cls}`;
    }

    function loadExisting() {
      const task = currentTask();
      const video = currentVideo();
      const existing = state.records[keyOf(task, video)];
      if (existing) {
        const scores = {};
        for (const [k, v] of Object.entries(existing)) {
          if (k.startsWith("score_") && v !== null && v !== "") {
            scores[k.slice(6)] = Number(v);
          }
        }
        form = {
          scores,
          errors: existing.errors || {},
          success: Boolean(existing.success),
        };
      } else {
        const rubric = currentRubric();
        const scores = {};
        const firstProgressAnchor = (rubric.progress_anchors || [])[0];
        for (const key of rubric.score_keys) {
          scores[key] = key === "subgoal_progress" ? Number(firstProgressAnchor?.value ?? 0) : 1;
        }
        form = { scores, errors: {}, success: video.success };
      }
    }

    function renderTasks() {
      $("tasks").innerHTML = state.tasks.map((task, idx) => `
          <div class="task ${idx === taskIndex ? "active" : ""}" data-task="${idx}">
          <div class="task-name">${task.task_key || task.task_id}</div>
          <div class="sub">${task.rubric_format} · ${task.videos.length} videos</div>
        </div>
      `).join("");
      document.querySelectorAll(".task").forEach(el => {
        el.onclick = () => {
          taskIndex = Number(el.dataset.task);
          videoIndex = 0;
          refresh();
        };
      });
    }

    function renderVideos() {
      const task = currentTask();
      $("videos").innerHTML = task.videos.map((video, idx) => {
        const saved = state.records[keyOf(task, video)] ? "saved" : "";
        return `
          <div class="video-item ${idx === videoIndex ? "active" : ""}" data-video="${idx}">
            <div class="video-name">${video.short}</div>
            <div class="sub ${saved}">${video.success ? "success" : "fail"} ${saved ? "· saved" : ""}</div>
          </div>
        `;
      }).join("");
      document.querySelectorAll(".video-item").forEach(el => {
        el.onclick = () => {
          videoIndex = Number(el.dataset.video);
          refresh();
        };
      });
      $("jumpSelect").innerHTML = task.videos.map((video, idx) =>
        `<option value="${idx}" ${idx === videoIndex ? "selected" : ""}>${task.task_key || task.task_id} · ${video.short}</option>`
      ).join("");
    }

    function anchorsHtml(dim) {
      const anchors = dim.anchors || {};
      const keys = Object.keys(anchors).sort((a, b) => Number(a) - Number(b));
      if (!keys.length) return "";
      return `<div class="anchors">${keys.map(k => `<div>${k}: ${anchors[k]}</div>`).join("")}</div>`;
    }

    function renderSlider(name, dim) {
      const value = scoreValue(name);
      return `
        <div class="block">
          <div class="dim-head"><span>${name}</span><span class="num" id="num-${name}">${value.toFixed(2)}</span></div>
          <div class="desc">${dim.description || ""}</div>
          ${anchorsHtml(dim)}
          <div class="slider-row">
            <input type="range" min="0" max="1" step="0.01" value="${value}" data-score="${name}">
            <input type="text" value="${value.toFixed(2)}" data-score-input="${name}">
          </div>
        </div>
      `;
    }

    function renderProgressAnchors(name, dim) {
      const rubric = currentRubric();
      const anchors = rubric.progress_anchors || [];
      const current = scoreValue(name);
      return `
        <div class="block">
          <div class="dim-head"><span>${name}</span><span class="num">${current.toFixed(2)}</span></div>
          <div class="desc">${dim.description || ""}</div>
          <div class="anchor-options">
            ${anchors.map(anchor => {
              const value = Number(anchor.value);
              const checked = Math.abs(value - current) < 1e-9 ? "checked" : "";
              const selected = checked ? "selected" : "";
              return `
                <label class="anchor-option ${selected}">
                  <input type="radio" name="subgoalProgressAnchor" data-progress-anchor="${value}" ${checked}>
                  <span class="anchor-value">${anchor.label}</span>
                  <span>${anchor.description}</span>
                </label>
              `;
            }).join("")}
          </div>
        </div>
      `;
    }

    function renderErrorDim(name, dim) {
      const selected = new Set((form.errors || {})[name] || []);
      return `
        <div class="block">
          <div class="dim-head"><span>${name}</span><span class="num">${scoreValue(name).toFixed(2)}</span></div>
          ${(dim.points || []).map(pt => `
            <label class="check">
              <input type="checkbox" data-error-dim="${name}" value="${pt.id}" ${selected.has(pt.id) ? "checked" : ""}>
              <span><strong>${pt.id}</strong>: ${pt.description}</span>
            </label>
          `).join("")}
        </div>
      `;
    }

    function renderRubric() {
      const task = currentTask();
      const video = currentVideo();
      const rubric = currentRubric();
      const dims = rubric.dimensions || {};
      let html = `
        <div class="block">
          <div class="dim-head"><span>${task.task_description}</span><span>${rubric.rubric_format}</span></div>
          <div class="desc">${video.fname}</div>
          <label class="check"><input type="checkbox" id="successBox" ${form.success ? "checked" : ""}><span>success</span></label>
        </div>
      `;
      if (rubric.rubric_format === "evolved") {
        html += renderProgressAnchors("subgoal_progress", dims.subgoal_progress || {});
        for (const [name, dim] of Object.entries(dims)) {
          if (name !== "subgoal_progress" && dim.points) html += renderErrorDim(name, dim);
        }
      } else {
        for (const [name, dim] of Object.entries(dims)) html += renderSlider(name, dim);
      }
      $("rubric").innerHTML = html;
      bindRubricControls();
    }

    function recomputeErrorScores() {
      const rubric = currentRubric();
      if (rubric.rubric_format !== "evolved") return;
      for (const [name, dim] of Object.entries(rubric.dimensions || {})) {
        if (name === "subgoal_progress" || !dim.points) continue;
        form.scores[name] = scoreErrorDimension(rubric, name);
      }
    }

    function bindRubricControls() {
      document.querySelectorAll("[data-score]").forEach(el => {
        el.oninput = () => {
          const name = el.dataset.score;
          form.scores[name] = Number(el.value);
          const input = document.querySelector(`[data-score-input="${name}"]`);
          if (input) input.value = Number(el.value).toFixed(2);
          const num = $(`num-${name}`);
          if (num) num.textContent = Number(el.value).toFixed(2);
        };
      });
      document.querySelectorAll("[data-score-input]").forEach(el => {
        el.onchange = () => {
          const name = el.dataset.scoreInput;
          const value = Math.max(0, Math.min(1, Number(el.value) || 0));
          form.scores[name] = value;
          refreshRubricOnly();
        };
      });
      document.querySelectorAll("[data-error-dim]").forEach(el => {
        el.onchange = () => {
          const dim = el.dataset.errorDim;
          form.errors[dim] = Array.from(document.querySelectorAll(`[data-error-dim="${dim}"]:checked`)).map(x => x.value);
          recomputeErrorScores();
          renderRubric();
        };
      });
      document.querySelectorAll("[data-progress-anchor]").forEach(el => {
        el.onchange = () => {
          if (el.checked) {
            form.scores.subgoal_progress = Number(el.dataset.progressAnchor);
            renderRubric();
          }
        };
      });
      const successBox = $("successBox");
      if (successBox) successBox.onchange = () => { form.success = successBox.checked; };
    }

    function refreshRubricOnly() {
      recomputeErrorScores();
      renderRubric();
    }

    function refresh() {
      loadExisting();
      recomputeErrorScores();
      renderTasks();
      renderVideos();
      renderRubric();
      $("video").src = currentVideo().video_url;
      setStatus("");
    }

    async function save() {
      const task = currentTask();
      const video = currentVideo();
      const payload = {
        task_key: task.task_key || task.task_id,
        task_id: task.task_id,
        video: video.fname,
        success: form.success,
        scores: form.scores,
        errors: form.errors,
      };
      const response = await fetch("/api/save", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        setStatus(await response.text());
        return false;
      }
      const row = await response.json();
      state.records[keyOf(task, video)] = row;
      setStatus("saved", "saved");
      renderVideos();
      return true;
    }

    function move(delta) {
      const task = currentTask();
      let nextVideo = videoIndex + delta;
      let nextTask = taskIndex;
      if (nextVideo >= task.videos.length) {
        nextTask = Math.min(state.tasks.length - 1, taskIndex + 1);
        nextVideo = nextTask === taskIndex ? videoIndex : 0;
      } else if (nextVideo < 0) {
        nextTask = Math.max(0, taskIndex - 1);
        nextVideo = nextTask === taskIndex ? videoIndex : state.tasks[nextTask].videos.length - 1;
      }
      taskIndex = nextTask;
      videoIndex = nextVideo;
      refresh();
    }

    async function init() {
      state = await (await fetch("/api/state")).json();
      $("outputPath").textContent = state.output_dir;
      if (!state.tasks.length) {
        $("tasks").innerHTML = "<div class='task'>No videos with matching rubrics.</div>";
        return;
      }
      $("prevBtn").onclick = () => move(-1);
      $("nextBtn").onclick = () => move(1);
      $("jumpSelect").onchange = () => { videoIndex = Number($("jumpSelect").value); refresh(); };
      $("saveBtn").onclick = () => save();
      $("saveNextBtn").onclick = async () => { if (await save()) move(1); };
      refresh();
    }
    init();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    app: ManualScoringApp

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, status: int = 200) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/state":
            self._send_json(self.app.state())
            return
        if parsed.path == "/video":
            self._serve_video(parse_qs(parsed.query))
            return
        self._send_text("not found", 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            self._send_text("not found", 404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            row = self.app.save(payload)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_text(str(exc), 400)
            return
        self._send_json(row)

    def _serve_video(self, query: dict) -> None:
        task = unquote((query.get("task") or [""])[0])
        name = unquote((query.get("name") or [""])[0])
        meta = self.app.video_by_key.get((task, name))
        if meta is None:
            self._send_text("unknown video", 404)
            return
        path = meta["path"]
        size = os.path.getsize(path)
        start = 0
        end = size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            status = 206
            part = range_header.split("=", 1)[1].split(",", 1)[0]
            left, _, right = part.partition("-")
            if left:
                start = int(left)
            if right:
                end = min(size - 1, int(right))
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch a local browser UI for manual video rubric scoring.",
    )
    parser.add_argument("--eval-video-dir", default=_DEFAULT_EVAL_VIDEO_DIR)
    parser.add_argument("--rubrics-dir", default=_DEFAULT_RUBRICS_DIR)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional task IDs/task keys to show.")
    parser.add_argument("--prefer-evolved", action="store_true")
    parser.add_argument("--annotator", default=os.environ.get("USER", "human"))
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(
            _DEFAULT_OUTPUT_ROOT,
            "manual_" + datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    app = ManualScoringApp(
        eval_video_dir=args.eval_video_dir,
        rubrics_dir=args.rubrics_dir,
        output_dir=output_dir,
        prefer_evolved=args.prefer_evolved,
        task_ids=set(args.tasks) if args.tasks else None,
        annotator=args.annotator,
        error_point_scoring={
            "mode": args.error_point_scoring_mode,
            "deduct_per_error": args.deduct_per_error,
        },
    )
    os.makedirs(app.output_dir, exist_ok=True)
    Handler.app = app
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Manual scoring UI: http://{args.host}:{args.port}")
    print(f"Output: {app.output_dir}")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
