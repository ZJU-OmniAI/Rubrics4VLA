"""Summarize fixed diagnostics from one evaluation run per suite/task."""

import argparse
import json
import math
from pathlib import Path

METRICS = ("SR", "Dist.", "Coll.", "Steps", "Jit.")


def finite(value):
    """Return a finite numeric value or None for unavailable observations."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def summarize(records):
    """Report both outcome subsets with per-metric coverage counts."""
    result = {}
    for subset, rows in [
        ("all", records),
        ("successful", [r for r in records if r.get("success", 0) > 0.5]),
    ]:
        values = {key: [] for key in METRICS}
        for row in rows:
            behavior = row.get("behavior_metrics", {})
            metrics = {
                "SR": row.get("success"),
                "Dist.": behavior.get("object_target_progress_mean"),
                "Coll.": row.get("collision_count"),
                "Steps": row.get("episode_length"),
                "Jit.": behavior.get("interaction_jitter_amplification"),
            }
            for key, value in metrics.items():
                value = finite(value)
                if value is not None:
                    values[key].append(value)
        result[subset] = {
            "episodes": len(rows),
            "metrics": {
                key: sum(v) / len(v) if v else None for key, v in values.items()
            },
            "coverage": {key: len(v) for key, v in values.items()},
        }
    return result


def aggregate(groups):
    """Use an unweighted macro mean, never silently omitting a missing group."""
    if not groups:
        raise ValueError("At least one suite/task group is required")
    per_group = {name: summarize(records) for name, records in groups.items()}
    macro = {}
    for subset in ("all", "successful"):
        macro[subset] = {}
        for metric in METRICS:
            values = [group[subset]["metrics"][metric] for group in per_group.values()]
            macro[subset][metric] = (
                sum(values) / len(values)
                if all(v is not None for v in values)
                else None
            )
    return {
        "groups": per_group,
        "macro_average": macro,
        "note": "SR is a fraction. Coverage is per metric; unavailable values are not zeros.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", action="append", required=True, metavar="NAME=EPISODES_JSONL"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = {}
    seen = set()
    for spec in args.group:
        name, path = spec.split("=", 1)
        path = Path(path).resolve()
        if path in seen:
            parser.error(f"Duplicate input file: {path}")
        seen.add(path)
        records = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        groups.setdefault(name, []).extend(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(aggregate(groups), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
