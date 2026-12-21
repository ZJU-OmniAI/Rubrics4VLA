# Copyright 2026 The Rubrics4VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Freeze Appendix H task references from initial-policy episode records."""

import argparse
import json
import math
import statistics
from pathlib import Path

import yaml


def reference_steps(records, fallback_steps):
    """Use successful-episode medians, with a declared fallback for other tasks."""
    if not math.isfinite(fallback_steps) or fallback_steps <= 0:
        raise ValueError("fallback_steps must be positive and finite")
    lengths = {task_id: [] for task_id in range(10)}
    for record in records:
        if float(record.get("success", 0)) <= 0.5:
            continue
        task_id = int(record["task_id"])
        if task_id not in lengths:
            raise ValueError(f"Not a LIBERO-Goal task ID: {task_id}")
        length = float(record["episode_length"])
        if not math.isfinite(length) or length <= 0 or not length.is_integer():
            raise ValueError(f"Invalid successful reference length: {length}")
        lengths[task_id].append(length)
    return {
        str(task_id): float(statistics.median(values))
        if values
        else float(fallback_steps)
        for task_id, values in lengths.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "episodes", type=Path, nargs="+", help="Initial-policy episodes.jsonl files"
    )
    parser.add_argument("--fallback-steps", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in sorted(set(args.episodes)):
        with path.open() as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    references = reference_steps(records, args.fallback_steps)
    template = (
        Path(__file__).resolve().parents[1]
        / "examples/embodiment/config/privileged_reward/libero_goal.yaml"
    )
    payload = yaml.safe_load(template.read_text())
    payload.update(
        mode="step",
        reference_steps=args.fallback_steps,
        task_reference_steps=references,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(f"Saved fixed LIBERO-Goal references to {args.output}")


if __name__ == "__main__":
    main()
