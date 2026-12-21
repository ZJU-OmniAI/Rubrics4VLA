"""Run paper regression suites in isolated processes (legacy tests stub imports)."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = [
    "tests/test_launchers.py",
    "tests/test_release_source_inventory.py",
    "tests/test_paper_alignment.py",
    "tests/test_rubrics_evolving.py",
    "tests/test_episode_video_logger.py",
    "tests/unit_tests/test_rubrics.py",
    "tests/unit_tests/test_vlm_eval_rubrics.py",
    "tests/unit_tests/test_generate_evolved_rubrics_batch_file.py",
    "tests/unit_tests/test_initial_rubric_workflow.py",
    "tests/unit_tests/test_rubrics_integration.py",
    "tests/unit_tests/test_rubrics_api_key_utils.py",
    "tests/unit_tests/test_vlm_eval_batch_modes.py",
]
ADAPTERS = [
    "tests/unit_tests/test_privileged_rewards.py",
    "tests/unit_tests/test_episode_boundary_fixes.py",
    "tests/unit_tests/test_behavior_diagnostics.py",
    "tests/unit_tests/test_libero_collision.py",
    "tests/unit_tests/test_libero_artifact_capture.py",
    "tests/unit_tests/test_metric_utils_behavior_diagnostics.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-env-adapters",
        action="store_true",
        help="Requires environment import dependencies; does not launch a simulator.",
    )
    parser.add_argument("--junit-dir", type=Path)
    args = parser.parse_args()
    if args.junit_dir:
        args.junit_dir = args.junit_dir.resolve()
        args.junit_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    with tempfile.TemporaryDirectory(prefix="rubrics-libero-test-") as config:
        env = dict(os.environ, LIBERO_CONFIG_PATH=config)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(ROOT),
                str(ROOT / "src/RLinf"),
                str(ROOT / "scripts"),
                str(ROOT / "src/libero"),
                env.get("PYTHONPATH", ""),
            ]
        )
        # This runner always uses mocked/offline tests, even in a credentialed shell.
        env.pop("RUN_VLM_INTEGRATION", None)
        for path in CORE + (ADAPTERS if args.with_env_adapters else []):
            suite = ROOT / "src/RLinf" / path
            command = [sys.executable, "-m", "pytest", "-q", str(suite)]
            if args.junit_dir:
                command.append(
                    "--junitxml=" + str(args.junit_dir / (Path(path).stem + ".xml"))
                )
            if subprocess.run(command, cwd=ROOT, env=env).returncode:
                failed.append(path)
    if failed:
        raise SystemExit("Failed suites: " + ", ".join(failed))
    print("All requested contract suites passed (see pytest output for skips).")


if __name__ == "__main__":
    main()
