"""Select distinct successful episodes fairly across tasks, preferring fewer contacts."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from toolkits.prepare_metaworld_sft import select_records


def balanced_selection(records, count):
    """Max-min fair task quotas; break quota ties by the next episode's contacts."""
    if count < 1 or count > len(records):
        raise ValueError(f"Requested {count} episodes from {len(records)} candidates")
    groups = defaultdict(list)
    for path, record in records:
        groups[record["task_id"]].append((path, record))
    ranked = []
    for task_id, candidates in groups.items():
        candidates.sort(
            key=lambda item: (
                item[1]["collision_count"],
                item[1]["steps"],
                str(item[0]),
            )
        )
        for rank, (path, record) in enumerate(candidates):
            ranked.append(
                (
                    rank,
                    record["collision_count"],
                    record["steps"],
                    task_id,
                    str(path),
                    path,
                    record,
                )
            )
    chosen = sorted(ranked)[:count]
    return sorted(
        ((item[-2], item[-1]) for item in chosen),
        key=lambda item: (item[1]["task_id"], str(item[0])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    records, rejected = select_records(args.source, float("inf"))
    eligible = []
    for path, record in records:
        if (
            not path.with_suffix(".npz").is_file()
            or not path.with_suffix(".mp4").is_file()
        ):
            raise ValueError(f"Incomplete episode: {path}")
        eligible.append((path, record))
    chosen = balanced_selection(eligible, args.count)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for path, record in chosen:
        video = (
            args.output
            / "videos"
            / record["task_key"]
            / f"{path.parent.parent.name}_{path.stem}.mp4"
        )
        video.parent.mkdir(parents=True, exist_ok=True)
        video.symlink_to(path.with_suffix(".mp4").resolve())
        manifest.append(
            {
                "source": str(path.resolve()),
                "task_id": record["task_id"],
                "task_key": record["task_key"],
                "task_name": record["task_name"],
                "frames": record["steps"],
                "collision_count": record["collision_count"],
                "selected_video": str(video.resolve()),
            }
        )
    counts = Counter(record["task_id"] for _, record in chosen)
    available = Counter(record["task_id"] for _, record in eligible)
    names = {record["task_id"]: record["task_name"] for _, record in eligible}
    report = {
        "selection": "success_once; max-min fair quotas by environment task ID; within task minimize measured collision_count, then steps",
        "source": str(args.source.resolve()),
        "target_episodes": args.count,
        "eligible_successes": len(eligible),
        "episodes": manifest,
        "selected_frames": sum(e["frames"] for e in manifest),
        "selected_zero_collision": sum(e["collision_count"] == 0 for e in manifest),
        "task_counts": dict(counts),
        "tasks_without_success": [i for i in range(50) if not available[i]],
        "rejected": rejected,
    }
    (args.output / "selection_manifest.json").write_text(json.dumps(report, indent=2))
    with (args.output / "per_task_selection.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task_id",
                "task_name",
                "available_successes",
                "selected",
                "selected_zero_collision",
            ]
        )
        for task_id in range(50):
            writer.writerow(
                [
                    task_id,
                    names.get(task_id, "no successful episodes"),
                    available[task_id],
                    counts[task_id],
                    sum(
                        e["task_id"] == task_id and e["collision_count"] == 0
                        for e in manifest
                    ),
                ]
            )
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
