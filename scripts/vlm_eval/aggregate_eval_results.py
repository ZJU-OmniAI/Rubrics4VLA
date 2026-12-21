#!/usr/bin/env python3
"""Create run-level all_records.{csv,json} from saved VLM eval records."""

import argparse
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if not __package__:
    sys.path[:0] = [_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "src/RLinf")]

from vlm_eval.reporting import save_run_records_table


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate one vlm_eval run directory into all_records.csv/json.",
    )
    parser.add_argument(
        "run_dir",
        help="Run directory such as /path/to/rubrics4vla/eval_results/20260507_155747.",
    )
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    csv_path, json_path, n_rows = save_run_records_table(run_dir)
    print(f"Wrote {n_rows} rows")
    print(f"  {csv_path}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
