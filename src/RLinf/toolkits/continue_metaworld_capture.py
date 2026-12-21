"""Queue ten more trials after a verified running MetaWorld capture finishes."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    capture = root / "rollouts/metaworld_rl_sft_mt50_expansion"
    logs = root / "sft_results/metaworld_low_collision/expansion_logs"
    first = capture / f"round01_gpu{args.gpu}"
    second = capture / f"round02_gpu{args.gpu}"
    status = logs / f"queue_gpu{args.gpu}.json"

    def update(state, **kwargs):
        status.write_text(
            json.dumps({"state": state, "gpu": args.gpu, **kwargs}, indent=2)
        )
        print(state, kwargs, flush=True)

    process = psutil.Process(args.wait_pid)
    command = " ".join(process.cmdline())
    if "collect_metaworld_pi05.py" not in command or first.name not in command:
        raise RuntimeError("Wait PID does not match the expected first capture")
    update("waiting_for_round01", pid=args.wait_pid)
    process.wait()
    counts = Counter()
    for path in first.glob("metaworld_*/trial_*.json"):
        record = json.loads(path.read_text())
        if not path.with_suffix(".npz").is_file():
            raise RuntimeError(f"Missing training data: {path}")
        counts[int(record["task_id"])] += 1
    if counts != Counter(dict.fromkeys(args.task_ids, 10)):
        update("round01_incomplete", counts=dict(counts))
        raise RuntimeError("First capture did not finish all 10 trials per task")

    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "PYTHONPATH": str(root),
    }
    command = [
        sys.executable,
        str(root / "toolkits/collect_metaworld_pi05.py"),
        "--model-path",
        str(root / "model/RLinf-Pi05-MetaWorld-RL-FlowSDE"),
        "--output",
        str(second),
        "--task-ids",
        *map(str, args.task_ids),
        "--trials",
        "10",
        "--start-trial",
        "12",
        "--batch-size",
        "10",
        "--mode",
        "eval",
        "--seed",
        str(342 + args.gpu),
        "--egl-device-id",
        str(args.gpu),
        "--save-sft",
    ]
    update("running_round02", command=command)
    with (logs / f"round02_gpu{args.gpu}.log").open("w") as output:
        result = subprocess.run(
            command, cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT
        )
    if result.returncode:
        update("round02_failed", returncode=result.returncode)
        raise SystemExit(result.returncode)
    for path in second.glob("metaworld_*/trial_*.json"):
        record = json.loads(path.read_text())
        assert path.with_suffix(".npz").is_file(), path
        counts[int(record["task_id"])] += 1
    assert counts == Counter(dict.fromkeys(args.task_ids, 20)), counts
    update("complete", episodes=sum(counts.values()), counts=dict(counts))


if __name__ == "__main__":
    main()
