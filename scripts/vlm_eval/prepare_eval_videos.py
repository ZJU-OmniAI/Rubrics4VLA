#!/usr/bin/env python3
"""
Pre-select evaluation videos and organise them into per-task subdirectories.

Creates a directory layout like:

    eval_video_dir/
        libero_goal_task_0/          ← 3 fail + 2 success (best-effort)
            step=0--task=...mp4 (symlink or copy)
            ...
        libero_goal_task_1/
            ...
        robotwin_beat_block_hammer/  ← RoboTwin uses task_key instead of numeric task_id
            step_000000_env0_ep0__full_trajectory.mp4
            ...
        selection_info.json          ← what was selected and why

Run once before evaluation:
    python vlm_eval/prepare_eval_videos.py --src-dir /path/to/episodes --dst-dir /path/to/selected

Then evaluate with the prepared directory:
    python vlm_eval/eval_libero_goal.py --eval-video-dir /path/to/selected
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if not __package__:
    sys.path[:0] = [_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "src/RLinf")]

from utils.video_utils import pick_videos_for_all_tasks



def prepare(
    src_dir: str,
    dst_dir: str,
    task_ids: list[str] | None,
    n_fail: int,
    n_success: int,
    use_copy: bool,
) -> None:
    videos_by_task = pick_videos_for_all_tasks(
        src_dir, task_ids=task_ids, n_fail=n_fail, n_success=n_success
    )
    if not videos_by_task:
        print(f"[ERROR] No videos found in: {src_dir}")
        sys.exit(1)

    os.makedirs(dst_dir, exist_ok=True)
    selection_info: list[dict] = []

    for task_key, metas in sorted(videos_by_task.items()):
        task_dir = os.path.join(dst_dir, task_key)
        os.makedirs(task_dir, exist_ok=True)

        n_f = sum(1 for m in metas if not m["success"])
        n_s = sum(1 for m in metas if m["success"])
        print(f"  {task_key}: {n_f} fail + {n_s} success → {task_dir}")

        task_entry: dict = {
            "task_key": task_key,
            "task_id": next((m.get("task_id") for m in metas if m.get("task_id") is not None), task_key),
            "task_description": next((m.get("task_description") for m in metas if m.get("task_description")), None),
            "dir_name": task_key,
            "n_fail": n_f,
            "n_success": n_s,
            "videos": [],
        }

        used_names: set[str] = set()
        for m in metas:
            src_path = m["path"]
            dst_name = m["fname"]
            if dst_name in used_names:
                base, ext = os.path.splitext(dst_name)
                suffix = 1
                while f"{base}_{suffix}{ext}" in used_names:
                    suffix += 1
                dst_name = f"{base}_{suffix}{ext}"
            used_names.add(dst_name)
            dst_path = os.path.join(task_dir, dst_name)

            if os.path.lexists(dst_path):
                os.remove(dst_path)

            if use_copy:
                shutil.copy2(src_path, dst_path)
            else:
                os.symlink(os.path.abspath(src_path), dst_path)

            task_entry["videos"].append({
                "fname": dst_name,
                "relpath": os.path.join(task_key, dst_name),
                "source_path": os.path.abspath(src_path),
                "task_key": m.get("task_key") or task_key,
                "task_id": m.get("task_id") if m.get("task_id") is not None else task_entry["task_id"],
                "task_description": m.get("task_description", task_entry.get("task_description")),
                "success": m["success"],
                "trial": m["trial"],
                "step": m.get("step"),
                "short": m.get("short"),
            })

        selection_info.append(task_entry)

    info_path = os.path.join(dst_dir, "selection_info.json")
    with open(info_path, "w") as f:
        json.dump(
            {
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "src_dir": src_dir,
                "n_fail_target": n_fail,
                "n_success_target": n_success,
                "tasks": selection_info,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    total = sum(len(v["videos"]) for v in selection_info)
    mode = "copied" if use_copy else "symlinked"
    print(f"\n{mode} {total} videos across {len(selection_info)} tasks → {dst_dir}/")
    print("selection_info.json written.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-select eval videos into per-task subdirectories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--src-dir", required=True,
                        help="Source directory containing all rollout .mp4 files.")
    parser.add_argument("--dst-dir", required=True,
                        help="Destination directory where per-task subfolders are created.")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Limit to specific task IDs/task keys. Default: all tasks.")
    parser.add_argument("--n-fail", type=int, default=3,
                        help="Target number of failure videos per task.")
    parser.add_argument("--n-success", type=int, default=2,
                        help="Target number of success videos per task.")
    parser.add_argument("--copy", action="store_true",
                        help="Copy files instead of creating symlinks.")
    args = parser.parse_args()

    prepare(
        src_dir=args.src_dir,
        dst_dir=args.dst_dir,
        task_ids=args.tasks,
        n_fail=args.n_fail,
        n_success=args.n_success,
        use_copy=args.copy,
    )


if __name__ == "__main__":
    main()
