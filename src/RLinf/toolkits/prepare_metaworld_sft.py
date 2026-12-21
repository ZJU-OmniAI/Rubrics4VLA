"""Export verified successful low-collision rollouts to a local LeRobot dataset."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def select_records(source: Path, max_collisions: int):
    """Reject unknown collision coverage and missing aligned observations."""
    selected, rejected = [], Counter()
    for path in sorted(source.rglob("trial_*.json")):
        record = json.loads(path.read_text())
        if not record.get("success_once"):
            rejected["failure"] += 1
        elif not record.get("collision_detector_enabled"):
            rejected["unknown_collision_coverage"] += 1
        elif record.get("collision_count", float("inf")) > max_collisions:
            rejected["too_many_collisions"] += 1
        elif record.get("sft_alignment") != "pre_action_observation_t_action_t":
            rejected["missing_aligned_observations"] += 1
        else:
            selected.append((path, record))
    return selected, dict(rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/metaworld_low_collision")
    parser.add_argument("--max-collisions", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    args = parser.parse_args()
    if args.root.exists():
        raise FileExistsError(args.root)
    if args.selection_manifest:
        selection = json.loads(args.selection_manifest.read_text())
        selected = []
        for episode in selection["episodes"]:
            path = Path(episode["source"])
            record = json.loads(path.read_text())
            if not (
                record.get("success_once")
                and record.get("collision_detector_enabled")
                and record.get("sft_alignment") == "pre_action_observation_t_action_t"
                and record["collision_count"] == episode["collision_count"]
            ):
                raise ValueError(f"Invalid selected training episode: {path}")
            selected.append((path, record))
        if len({path.resolve() for path, _ in selected}) != len(selected):
            raise ValueError("Selection contains duplicate episodes")
        rejected = selection.get("rejected", {})
    else:
        selection = None
        selected, rejected = select_records(args.source, args.max_collisions)
    if not selected:
        raise RuntimeError(f"No eligible demonstrations: {rejected}")
    import torch
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    torch.set_num_threads(4)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.root,
        fps=25,
        robot_type="metaworld",
        use_videos=False,
        image_writer_threads=args.image_writer_threads,
        features={
            "observation.image": {
                "dtype": "image",
                "shape": (480, 480, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (4,),
                "names": ["x", "y", "z", "gripper"],
            },
            "action": {
                "dtype": "float32",
                "shape": (4,),
                "names": ["x", "y", "z", "gripper"],
            },
        },
    )
    manifest = []
    for path, record in selected:
        data_path = path.with_suffix(".npz")
        with np.load(data_path, allow_pickle=False) as data:
            images, states, actions = data["images"], data["states"], data["actions"]
            n = len(actions)
            assert n == record["steps"] == len(images) == len(states)
            assert states.shape == actions.shape == (n, 4)
            assert images.shape == (n, 480, 480, 3) and images.dtype == np.uint8
            assert np.isfinite(states).all() and np.isfinite(actions).all()
            for i in range(n):
                dataset.add_frame(
                    {
                        "observation.image": images[i],
                        "observation.state": states[i],
                        "action": actions[i],
                        "task": record["task_description"],
                    }
                )
            dataset.save_episode()
        manifest.append(
            {
                "source": str(path.resolve()),
                "task_key": record["task_key"],
                "frames": n,
                "collision_count": record["collision_count"],
            }
        )
        print(
            f"Exported {len(manifest)}/{len(selected)}: {record['task_key']}",
            flush=True,
        )
    report = {
        "selection": selection["selection"]
        if selection
        else "success_once and measured forbidden collisions <= threshold",
        "max_collisions": None if selection else args.max_collisions,
        "episodes": manifest,
        "rejected": rejected,
        "task_counts": dict(Counter(r["task_key"] for r in manifest)),
    }
    (args.root / "selection_manifest.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
