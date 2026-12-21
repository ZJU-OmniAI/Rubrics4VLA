"""Report per-task successful, measured low-collision SFT rollout coverage."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(sources):
    tasks = defaultdict(list)
    incomplete = []
    seen = set()
    for source in sources:
        for path in sorted(source.rglob("trial_*.json")):
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            try:
                record = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                incomplete.append(str(path))
                continue
            complete = (
                record.get("collision_detector_enabled", False)
                and record.get("sft_alignment") == "pre_action_observation_t_action_t"
                and path.with_suffix(".npz").is_file()
                and path.with_suffix(".mp4").is_file()
            )
            tasks[int(record["task_id"])].append(
                {
                    "source": str(path.resolve()),
                    "task_name": record["task_name"],
                    "success": bool(record.get("success_once")),
                    "collision_count": record.get("collision_count"),
                    "steps": record["steps"],
                    "sft_complete": complete,
                }
            )
    report = []
    for task_id in range(50):
        records = tasks[task_id]
        successes = [
            record
            for record in records
            if record["success"]
            and record["sft_complete"]
            and isinstance(record["collision_count"], (int, float))
        ]
        best = sorted(successes, key=lambda r: (r["collision_count"], r["steps"]))
        report.append(
            {
                "task_id": task_id,
                "task_name": records[0]["task_name"] if records else None,
                "episodes": len(records),
                "sft_complete": sum(r["sft_complete"] for r in records),
                "successes": len(successes),
                "zero_collision_successes": sum(
                    r["collision_count"] == 0 for r in successes
                ),
                "minimum_success_collision_count": best[0]["collision_count"]
                if best
                else None,
                "best_candidates": best[:5],
            }
        )
    return {
        "sources": [str(s) for s in sources],
        "episodes": sum(t["episodes"] for t in report),
        "successes": sum(t["successes"] for t in report),
        "zero_collision_successes": sum(t["zero_collision_successes"] for t in report),
        "tasks_with_success": sum(t["successes"] > 0 for t in report),
        "tasks_with_zero_collision_success": sum(
            t["zero_collision_successes"] > 0 for t in report
        ),
        "episode_count_histogram": dict(Counter(t["episodes"] for t in report)),
        "missing_success_task_ids": [
            t["task_id"] for t in report if not t["successes"]
        ],
        "missing_zero_collision_task_ids": [
            t["task_id"] for t in report if not t["zero_collision_successes"]
        ],
        "incomplete_metadata": incomplete,
        "tasks": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.source)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
