"""CLI shared by preparation, fine-tuning and policy evaluation."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from utils.benchmarks import LIBERO, ROBOTWIN, resolve_config


def parser_for_stages():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="stage", required=True)
    for stage, description in (
        ("prepare", "Record rollouts and generate local rubrics"),
        ("finetune", "Train with PPO or GRPO"),
        ("inference", "Evaluate the policy in the simulator"),
    ):
        sub = subcommands.add_parser(
            stage, help=description, description=description,
            epilog="Append -- followed by generator options (prepare) or Hydra overrides.",
        )
        sub.add_argument("benchmark", choices=["libero", "metaworld", "robotwin"])
        sub.add_argument("--suite", choices=LIBERO, help="LIBERO suite (default: goal)")
        sub.add_argument("--task", choices=ROBOTWIN, help="Required for RoboTwin")
        sub.add_argument("--model-path", default=os.getenv("MODEL_PATH"))
        sub.add_argument("--dry-run", action="store_true", help="Print the command only")
        if stage == "prepare":
            sub.add_argument("--output-dir", help="Directory for initial rollouts")
            sub.add_argument("--epochs", type=int, default=2)
        elif stage == "finetune":
            sub.add_argument("--resume", default="", help="Training checkpoint directory")
    return parser


def main(argv=None):
    parser = parser_for_stages()
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:cut])
    extra = argv[cut + 1:]
    stage = args.stage
    try:
        config, platform = resolve_config(args.benchmark, args.suite, args.task)
    except ValueError as exc:
        parser.error(str(exc))
    if not (ROOT / "src/RLinf/examples/embodiment/config" / f"{config}.yaml").is_file():
        parser.error(f"Missing {config}.yaml. Run from the source checkout.")
    if not args.model_path and not args.dry_run:
        parser.error("Set MODEL_PATH or pass --model-path for the policy being run")

    env = os.environ.copy()
    if args.model_path:
        env["MODEL_PATH"] = args.model_path
    if stage == "prepare":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        if any(x.split("=")[0] == "--api-key" for x in extra):
            parser.error("Set VLM_API_KEY in the environment")
        command = [
            sys.executable, "scripts/vlm_eval/run_initial_rubric_generation.py",
            "--config", config, "--platform", platform,
            "--output-dir", args.output_dir or f"results/initial/{config}",
            "--epochs", str(args.epochs),
        ]
    elif stage == "finetune":
        command = [
            "bash", "src/RLinf/examples/embodiment/run_embodiment.sh", config, platform, args.resume
        ]
        if "algorithm.use_rubrics_reward=false" in extra:
            env.setdefault("VLM_API_KEY", "")
    else:
        env.setdefault("VLM_API_KEY", "")
        command = ["bash", "src/RLinf/examples/embodiment/eval_embodiment.sh", config, platform]
        if not any(x.startswith("algorithm.use_rubrics_reward=") for x in extra):
            command.append("algorithm.use_rubrics_reward=false")
    command.extend(extra)
    if args.dry_run:
        print(shlex.join(command))
        return 0
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
