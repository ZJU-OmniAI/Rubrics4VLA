# Copyright 2026 The Rubrics4VLA Authors.
# SPDX-License-Identifier: Apache-2.0
"""Run initial rollout collection, video selection, and rubric generation."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src/RLinf")]

from vlm_eval import collect_initial_rollouts as collect
from vlm_eval import generate_evolved_rubrics as generate
from vlm_eval.prepare_eval_videos import prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect initial-policy episodes, select videos, and generate "
            "Rubrics4VLA initial rubric(s) in one command."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        choices=sorted(p.stem for p in collect.CONFIG_DIR.glob("*rubrics*.yaml")),
        help="Rubrics4VLA evaluator configuration used for the initial SFT rollout.",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH"),
        help="Path to the task-matched SFT policy checkpoint (or set MODEL_PATH).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for rollout videos, selected videos, and metadata.",
    )
    parser.add_argument(
        "--task-key",
        default=None,
        help="Process one prepared task key; omit to generate rubrics for all tasks.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON when one task is selected; otherwise each task gets its default path.",
    )
    parser.add_argument("--platform", choices=["LIBERO", "ALOHA", "BRIDGE"], default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--n-success", type=int, default=1)
    parser.add_argument("--n-fail", type=int, default=5)
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink selected videos instead of copying them into the output directory.",
    )
    parser.add_argument("--api-base", default=os.environ.get("VLM_API_BASE"))
    parser.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", ""))
    parser.add_argument("--vlm-model", default="qwen3.7-plus")
    parser.add_argument(
        "--api-mode", default="openai", choices=["openai", "gemini_rest", "openai_batch_file"]
    )
    parser.add_argument("--extra-body-json", default=None)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--task-description-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the rollout command and planned paths without starting workers or calling the VLM.",
    )
    return parser


def _resolved_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    output_dir = args.output_dir.expanduser().resolve()
    source_dir = output_dir / "episode_videos" / "episode_video_log" / "eval"
    selected_dir = output_dir / "selected"
    return output_dir, source_dir, selected_dir


def _collect_args(args: argparse.Namespace, output_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        config=args.config,
        output_dir=output_dir,
        model_path=args.model_path,
        platform=args.platform,
        epochs=args.epochs,
        num_envs=args.num_envs,
    )


def _generation_args(args: argparse.Namespace, selected_dir: Path) -> argparse.Namespace:
    generated = generate.build_parser().parse_args([])
    generated.eval_dir = str(selected_dir)
    generated.task_key = args.task_key
    generated.output = str(Path(args.output).expanduser().resolve()) if args.output else None
    generated.api_base = args.api_base or generated.api_base
    generated.api_key = args.api_key
    generated.model = args.vlm_model
    generated.api_mode = args.api_mode
    generated.extra_body_json = args.extra_body_json
    generated.extra_body = generate._parse_extra_body_json(args.extra_body_json)
    generated.temperature = args.temperature
    generated.max_tokens = args.max_tokens
    generated.task_description_file = args.task_description_file
    generated.seed = args.seed
    return generated


def run(args: argparse.Namespace) -> None:
    if not args.model_path:
        raise ValueError("Set MODEL_PATH or supply --model-path for the initial SFT policy.")
    if args.epochs < 1 or (args.num_envs is not None and args.num_envs < 1):
        raise ValueError("--epochs and --num-envs must be positive.")
    if args.n_success < 1 or args.n_fail < 1:
        raise ValueError("--n-success and --n-fail must be positive.")
    if not args.api_key and not args.dry_run:
        raise ValueError("Set VLM_API_KEY or supply --api-key before generating rubrics.")

    output_dir, source_dir, selected_dir = _resolved_paths(args)
    collect_args = _collect_args(args, output_dir)
    command, env = collect.build_command(collect_args)

    print("[1/3] Initial rollout command:", flush=True)
    print(shlex.join(command), flush=True)
    print(f"[1/3] Rollout output: {output_dir}", flush=True)
    if args.dry_run:
        print(f"[2/3] Would select videos from: {source_dir}", flush=True)
        print(f"[3/3] Would generate rubric(s) from: {selected_dir}", flush=True)
        return

    subprocess.run(command, env=env, cwd=ROOT, check=True)
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"The evaluator finished without creating the expected episode directory: {source_dir}"
        )

    print("[2/3] Selecting videos:", flush=True)
    prepare(
        src_dir=str(source_dir),
        dst_dir=str(selected_dir),
        task_ids=[args.task_key] if args.task_key else None,
        n_fail=args.n_fail,
        n_success=args.n_success,
        use_copy=not args.symlink,
    )

    print("[3/3] Generating rubric(s):", flush=True)
    random.seed(args.seed)
    asyncio.run(generate.run(_generation_args(args, selected_dir)))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
