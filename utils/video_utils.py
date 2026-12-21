"""
Video I/O, frame extraction, base64 encoding, and per-task video selection.
"""

import base64
import io
import json
import os
import re
from collections import defaultdict

import imageio
import numpy as np
from PIL import Image

# Filename pattern for rollout videos:
#   step=0--task=libero_goal_task_0_trial_13--success=False--ran=2046.mp4
_FNAME_RE = re.compile(
    r"step=(?P<step>\d+)--task=(?P<task>[^-]+)_trial_(?P<trial>\d+)"
    r"--success=(?P<success>True|False)--ran=(?P<ran>\d+)\.mp4"
)


def _canonical_task_key(task_key) -> str | None:
    if task_key is None:
        return None
    value = str(task_key).strip()
    return value.replace("-", "_") if value else None


def _coerce_success(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) >= 0.5
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "success"}
    return False


def _make_short(index: int, success: bool, prefix: str = "ep") -> str:
    return f"{prefix}_{index:<3d} [{'T' if success else 'F'}]"


# ---------------------------------------------------------------------------
# Image / video encoding
# ---------------------------------------------------------------------------

def encode_image_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def frames_to_video_b64(frames: list[Image.Image], fps: int = 4) -> str:
    """Stitch PIL images into an in-memory fragmented mp4 and return base64 string."""
    buf = io.BytesIO()
    writer = imageio.get_writer(
        buf, format="mp4", fps=fps, codec="libx264",
        output_params=["-movflags", "frag_keyframe+empty_moov"],
    )
    for frame in frames:
        writer.append_data(np.array(frame))
    writer.close()
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def encode_video_file_b64(video_path: str) -> str:
    """Read an existing video file and return base64 string."""
    with open(video_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def load_video_frames(video_path: str) -> list[Image.Image]:
    reader = imageio.get_reader(video_path, "ffmpeg")
    frames = []
    try:
        for frame in reader:
            frames.append(Image.fromarray(frame))
    finally:
        reader.close()
    return frames


def extract_key_frames(
    all_frames: list[Image.Image],
    frame_interval: int,
    max_frames: int,
) -> list[Image.Image]:
    n = len(all_frames)
    if n == 0:
        return []
    if n <= 2:
        return all_frames[:]
    indices = list(range(0, n - 1, frame_interval))
    if (n - 1) not in indices:
        indices.append(n - 1)
    if len(indices) > max_frames:
        step = (len(indices) - 1) / (max_frames - 1)
        indices = [indices[round(i * step)] for i in range(max_frames)]
    return [all_frames[i] for i in indices]


def trim_key_frames(frames: list[Image.Image], limit: int | None) -> list[Image.Image]:
    if limit is None:
        return frames[:]
    if len(frames) <= limit:
        return frames[:]
    if limit <= 1:
        return [frames[-1]]
    step = (len(frames) - 1) / (limit - 1)
    idxs = [round(i * step) for i in range(limit)]
    return [frames[i] for i in idxs]


# ---------------------------------------------------------------------------
# Video filename parsing
# ---------------------------------------------------------------------------

def parse_video_filename(fname: str, video_dir: str) -> dict | None:
    """Parse a rollout video filename into a metadata dict."""
    m = _FNAME_RE.match(os.path.basename(fname))
    if not m:
        return None
    success = m.group("success") == "True"
    trial = int(m.group("trial"))
    task = m.group("task")
    task_key = _canonical_task_key(task)
    short = f"trial_{trial:<3d} [{'T' if success else 'F'}]"
    return {
        "step": int(m.group("step")),
        "task": task_key,
        "task_key": task_key,
        "task_id": None,
        "trial": trial,
        "success": success,
        "short": short,
        "fname": os.path.basename(fname),
        "path": os.path.join(video_dir, os.path.basename(fname)),
    }


def _artifact_video_path(ep_dir: str) -> str | None:
    for name in ("full_trajectory.mp4", "key_frames.mp4"):
        path = os.path.join(ep_dir, name)
        if os.path.isfile(path):
            return path
    return None


def _episode_record_to_meta(record: dict, ep_dir: str, index: int) -> dict | None:
    task_key = _canonical_task_key(
        record.get("task_key") or record.get("task") or record.get("task_id")
    )
    if not task_key:
        return None
    video_path = record.get("video_path")
    if video_path:
        video_path = os.path.abspath(
            video_path if os.path.isabs(video_path) else os.path.join(ep_dir, video_path)
        )
    else:
        video_path = _artifact_video_path(ep_dir)
    if not video_path or not os.path.isfile(video_path):
        return None

    success = _coerce_success(record.get("success"))
    ep_name = os.path.basename(ep_dir.rstrip(os.sep)) or f"episode_{index:03d}"
    fname = f"{ep_name}__{os.path.basename(video_path)}"
    return {
        "step": record.get("global_step"),
        "task": task_key,
        "task_key": task_key,
        "task_id": record.get("task_id"),
        "task_description": record.get("task_description"),
        "trial": index,
        "success": success,
        "short": _make_short(index, success),
        "fname": fname,
        "source_fname": os.path.basename(video_path),
        "path": os.path.abspath(video_path),
        "episode_dir": os.path.abspath(ep_dir),
    }


def _load_episode_artifact_videos(root_dir: str) -> list[dict]:
    metas = []
    for dirpath, _, filenames in os.walk(root_dir):
        if "episode.json" not in filenames:
            continue
        record_path = os.path.join(dirpath, "episode.json")
        try:
            with open(record_path) as f:
                record = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        meta = _episode_record_to_meta(record, dirpath, len(metas))
        if meta is not None:
            metas.append(meta)
    return metas


def collect_video_metadata(video_dir: str) -> list[dict]:
    """Collect video metadata from flat rollout files and episode artifact dirs."""
    metas: list[dict] = []
    try:
        entries = sorted(os.listdir(video_dir))
    except FileNotFoundError:
        return metas

    for fname in entries:
        path = os.path.join(video_dir, fname)
        if not os.path.isfile(path):
            continue
        meta = parse_video_filename(fname, video_dir)
        if meta is not None:
            metas.append(meta)

    artifact_metas = _load_episode_artifact_videos(video_dir)
    seen_paths = {os.path.abspath(m["path"]) for m in metas}
    for meta in artifact_metas:
        if os.path.abspath(meta["path"]) not in seen_paths:
            metas.append(meta)
    return metas


# ---------------------------------------------------------------------------
# Per-task video selection
# ---------------------------------------------------------------------------

def _fill_to_total(
    failures: list[dict],
    successes: list[dict],
    n_fail: int,
    n_success: int,
) -> list[dict]:
    """
    Select up to n_fail failures + n_success successes.
    If one category is short, compensate from the other so total reaches
    n_fail + n_success whenever possible.
    """
    sel_f = failures[:n_fail]
    sel_s = successes[:n_success]
    f_deficit = n_fail - len(sel_f)
    s_deficit = n_success - len(sel_s)
    if f_deficit > 0:
        sel_s = successes[:n_success + f_deficit]
    if s_deficit > 0:
        sel_f = failures[:n_fail + s_deficit]
    return sel_f + sel_s


def pick_videos_for_task(
    video_dir: str,
    task_id: str,
    n_fail: int = 3,
    n_success: int = 2,
) -> list[dict]:
    """
    Select up to n_fail+n_success videos for a given task_id.
    Fills from the other category when one side is under-represented.
    """
    all_meta = collect_video_metadata(video_dir)
    task_key = _canonical_task_key(task_id)
    task_meta = [m for m in all_meta if m is not None and m["task"] == task_key]
    failures = sorted([m for m in task_meta if not m["success"]], key=lambda m: m["trial"])
    successes = sorted([m for m in task_meta if m["success"]], key=lambda m: m["trial"])
    return _fill_to_total(failures, successes, n_fail, n_success)


def pick_videos_for_all_tasks(
    video_dir: str,
    task_ids: list[str] | None = None,
    n_fail: int = 3,
    n_success: int = 2,
) -> dict[str, list[dict]]:
    """
    For each task (or all tasks found in video_dir), select up to n_fail+n_success videos.

    Returns:
        {task_id: [video_meta, ...]}
    """
    all_meta = collect_video_metadata(video_dir)
    by_task: dict[str, list] = defaultdict(list)
    for m in all_meta:
        if m is not None:
            by_task[m["task"]].append(m)

    if task_ids is not None:
        target_tasks = [
            task_key for task_key in (_canonical_task_key(task_id) for task_id in task_ids)
            if task_key is not None
        ]
    else:
        target_tasks = sorted(by_task.keys())

    result: dict[str, list[dict]] = {}
    for task_id in target_tasks:
        metas = by_task.get(task_id, [])
        failures = sorted([m for m in metas if not m["success"]], key=lambda m: m["trial"])
        successes = sorted([m for m in metas if m["success"]], key=lambda m: m["trial"])
        result[task_id] = _fill_to_total(failures, successes, n_fail, n_success)

    return result


# ---------------------------------------------------------------------------
# Reading from a pre-prepared eval directory
# ---------------------------------------------------------------------------

def load_videos_from_prepared_dir(
    eval_video_dir: str,
    task_ids: list[str] | None = None,
) -> dict[str, list[dict]]:
    """
    Read videos from a pre-prepared directory laid out as:

        eval_video_dir/
            libero_goal_task_0/
                step=0--task=...mp4
                ...
            libero_goal_task_1/
                ...

    Returns:
        {task_id: [video_meta, ...]}  (same format as pick_videos_for_all_tasks)
    """
    wanted = (
        {
            task_key
            for task_key in (_canonical_task_key(task_id) for task_id in task_ids)
            if task_key is not None
        }
        if task_ids is not None
        else None
    )
    result: dict[str, list[dict]] = {}
    try:
        entries = sorted(os.listdir(eval_video_dir))
    except FileNotFoundError:
        return result

    selection_path = os.path.join(eval_video_dir, "selection_info.json")
    if os.path.isfile(selection_path):
        try:
            with open(selection_path) as f:
                selection = json.load(f)
        except (OSError, json.JSONDecodeError):
            selection = None
        if isinstance(selection, dict):
            for task_entry in selection.get("tasks", []):
                task_key = _canonical_task_key(
                    task_entry.get("task_key") or task_entry.get("task_id")
                )
                if not task_key or (wanted is not None and task_key not in wanted):
                    continue
                task_dir_name = task_entry.get("dir_name") or task_entry.get("task_dir") or task_key
                task_dir = os.path.join(eval_video_dir, task_dir_name)
                metas = []
                for idx, video in enumerate(task_entry.get("videos", [])):
                    fname = video.get("fname")
                    if not fname:
                        continue
                    relpath = video.get("relpath")
                    path = (
                        os.path.join(eval_video_dir, relpath)
                        if relpath
                        else os.path.join(task_dir, fname)
                    )
                    if not os.path.isfile(path):
                        continue
                    success = _coerce_success(video.get("success"))
                    metas.append(
                        {
                            "step": video.get("step"),
                            "task": task_key,
                            "task_key": task_key,
                            "task_id": (
                                video.get("task_id")
                                if video.get("task_id") is not None
                                else task_entry.get("task_id")
                            ),
                            "task_description": video.get(
                                "task_description",
                                task_entry.get("task_description"),
                            ),
                            "trial": int(video.get("trial", idx)),
                            "success": success,
                            "short": video.get("short") or _make_short(idx, success),
                            "fname": fname,
                            "path": os.path.abspath(path),
                        }
                    )
                if metas:
                    result[task_key] = sorted(metas, key=lambda m: m["trial"])
            if result:
                return result

    for entry in entries:
        task_dir = os.path.join(eval_video_dir, entry)
        if not os.path.isdir(task_dir):
            continue
        task_id = _canonical_task_key(entry)
        if not task_id or (wanted is not None and task_id not in wanted):
            continue
        metas = []
        for fname in sorted(os.listdir(task_dir)):
            m = parse_video_filename(fname, task_dir)
            if m is not None:
                metas.append(m)
        if metas:
            result[task_id] = metas

    if result:
        return result

    artifact_metas = collect_video_metadata(eval_video_dir)
    for meta in artifact_metas:
        task_key = meta.get("task")
        if wanted is not None and task_key not in wanted:
            continue
        result.setdefault(task_key, []).append(meta)

    return result


# ---------------------------------------------------------------------------
# Key-frame saving
# ---------------------------------------------------------------------------

def save_key_frames(
    results: list[dict],
    out_root: str,
    send_as_video: bool,
    video_fps: int = 4,
) -> None:
    os.makedirs(out_root, exist_ok=True)
    for r in results:
        key_frames = r.get("key_frames") or []
        if not key_frames:
            continue
        dir_name = r["short"].replace(" ", "_").replace("[", "").replace("]", "")
        if send_as_video:
            video_path = os.path.join(out_root, f"{dir_name}.mp4")
            writer = imageio.get_writer(
                video_path, format="mp4", fps=video_fps, codec="libx264",
                output_params=["-movflags", "frag_keyframe+empty_moov"],
            )
            for frame in key_frames:
                writer.append_data(np.array(frame))
            writer.close()
        else:
            ep_dir = os.path.join(out_root, dir_name)
            os.makedirs(ep_dir, exist_ok=True)
            for i, img in enumerate(key_frames):
                img.save(os.path.join(ep_dir, f"frame_{i:03d}.jpg"), quality=90)


def retained_frame_indices(n: int, fraction: float) -> list[int]:
    """Appendix B.4 uniform sampling with both endpoints and no fixed cap."""
    import math

    if not 0 < fraction <= 1:
        raise ValueError("frame_fraction must be in (0, 1]")
    if n <= 2:
        return list(range(n))
    count = max(2, math.ceil(n * fraction))
    return [round(i * (n - 1) / (count - 1)) for i in range(count)]
