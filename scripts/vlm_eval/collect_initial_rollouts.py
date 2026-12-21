# Copyright 2026 The Rubrics4VLA Authors.
# SPDX-License-Identifier: Apache-2.0
"""Collect per-episode initial-policy videos using the existing RLinf evaluator."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/RLinf/examples/embodiment/config"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        choices=sorted(p.stem for p in CONFIG_DIR.glob("*rubrics*.yaml")),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    parser.add_argument(
        "--platform", default=None, choices=["LIBERO", "ALOHA", "BRIDGE"]
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command without launching workers.",
    )
    return parser


def build_command(args):
    """Use one evaluator, enabling individual videos and disabling rubric rewards."""
    if not args.model_path:
        raise ValueError(
            "Set MODEL_PATH or supply --model-path for the initial SFT policy."
        )
    if args.epochs < 1 or (args.num_envs is not None and args.num_envs < 1):
        raise ValueError("--epochs and --num-envs must be positive.")
    env = dict(os.environ)
    env.update(
        REPO_PATH=str(ROOT),
        EMBODIED_PATH=str(ROOT / "src/RLinf/examples/embodiment"),
        MODEL_PATH=str(args.model_path),
        ROBOT_PLATFORM=args.platform
        or ("ALOHA" if args.config.startswith("robotwin_") else "LIBERO"),
    )
    env.setdefault(
        "VLM_API_KEY", ""
    )  # Config resolution only; the evaluator calls no judge.
    env.setdefault("ROBOTWIN_PATH", str(ROOT / "src/RoboTwin"))
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(ROOT),
            str(ROOT / "src/RLinf"),
            str(ROOT / "scripts"),
            str(ROOT / "src/libero"),
            env["ROBOTWIN_PATH"],
            env.get("PYTHONPATH", ""),
        ]
    )
    # JSON strings also quote spaces and punctuation in Hydra override values.
    import json

    command = [
        sys.executable,
        str(ROOT / "src/RLinf/examples/embodiment/eval_embodied_agent.py"),
        "--config-name",
        args.config,
        "runner.logger.log_path=" + json.dumps(str(args.output_dir.resolve())),
        "algorithm.use_rubrics_reward=false",
        f"++algorithm.eval_rollout_epoch={args.epochs}",
        "++episode_video_log.enabled=true",
        "++episode_video_log.save_eval_full_trajectory=true",
        "++episode_video_log.save_full_trajectory=true",
        "++episode_video_log.save_key_frames=true",
        "++episode_video_log.log_dir=episode_videos",
        "++env.eval.video_cfg.save_video=false",
        "++env.eval.video_cfg.rubrics_capture.enabled=true",
    ]
    if args.num_envs is not None:
        command.append(f"env.eval.total_num_envs={args.num_envs}")
    return command, env


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        command, env = build_command(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
