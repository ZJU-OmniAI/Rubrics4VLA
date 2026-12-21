"""Monitor the queued MT50 capture until every task has twenty complete episodes."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from toolkits.audit_metaworld_sft_coverage import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-pids", type=int, nargs=2, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "rollouts/metaworld_rl_sft_mt50_expansion"
    logs = root / "sft_results/metaworld_low_collision/expansion_logs"
    processes = [psutil.Process(pid) for pid in args.queue_pids]
    for process in processes:
        assert "continue_metaworld_capture.py" in " ".join(process.cmdline())
    previous_count, last_progress = -1, time.monotonic()
    while True:
        report = audit([source])
        (logs / "coverage.json").write_text(json.dumps(report, indent=2))
        if report["episodes"] != previous_count:
            previous_count, last_progress = report["episodes"], time.monotonic()
        alive = [
            process.is_running() and process.status() != psutil.STATUS_ZOMBIE
            for process in processes
        ]
        queues = {
            str(gpu): json.loads((logs / f"queue_gpu{gpu}.json").read_text())["state"]
            for gpu in (2, 5)
        }
        complete = all(
            task["episodes"] == task["sft_complete"] == 20 for task in report["tasks"]
        ) and all(value == "complete" for value in queues.values())
        failed = any(
            not running and queues[str(gpu)] != "complete"
            for gpu, running in zip((2, 5), alive, strict=True)
        )
        status = {
            "time": datetime.now(timezone.utc).isoformat(),
            "state": "complete" if complete else "failed" if failed else "running",
            "episodes": report["episodes"],
            "target": 1000,
            "successes": report["successes"],
            "zero_collision_successes": report["zero_collision_successes"],
            "tasks_with_success": report["tasks_with_success"],
            "tasks_with_zero_collision_success": report[
                "tasks_with_zero_collision_success"
            ],
            "queue_alive": alive,
            "queues": queues,
            "seconds_without_new_episode": round(time.monotonic() - last_progress),
        }
        (logs / "monitor_status.json").write_text(json.dumps(status, indent=2))
        with (logs / "monitor_history.jsonl").open("a") as history:
            history.write(json.dumps(status) + "\n")
        print(json.dumps(status), flush=True)
        if complete:
            return
        if failed:
            raise SystemExit("Capture queue stopped before completing all tasks")
        time.sleep(45)


if __name__ == "__main__":
    main()
