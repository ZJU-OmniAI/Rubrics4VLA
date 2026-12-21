"""Release export must not reintroduce local files after extracting a ZIP."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "release_inventory", ROOT / "scripts/release/provenance.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_source_only_inventory_excludes_credentials_and_runtime_artifacts(tmp_path):
    excluded = [
        ".env",
        ".env.local",
        "credentials.json",
        "id_ed25519",
        "server.pem",
        "logs/run.json",
        "results/a.json",
        "plan/private.md",
        "x/__pycache__/a.pyc",
        "rubrics_configs/evolving/snapshots/task.json",
        "dist/old.zip",
        "rubrics_configs/evolving/task.json",
        "elsewhere/task_evolved.json",
        "example_rubric.json",
        "weights.safetensors",
    ]
    included = [
        ".env.example",
        "LICENSE",
        "src/main.py",
        "libero/assets/mesh.obj",
        "RoboTwin/config.yml",
    ]
    for name in included + excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    assert module.source_files(tmp_path) == sorted(included)


def test_tracked_local_artifacts_are_excluded_too(tmp_path):
    (tmp_path / ".git").mkdir()
    for name in [".env", "secret.key", "main.py"]:
        (tmp_path / name).write_text("fixture")
    with patch.object(
        module.subprocess, "check_output", return_value=b".env\0secret.key\0main.py\0"
    ):
        assert module.source_files(tmp_path) == ["main.py"]
