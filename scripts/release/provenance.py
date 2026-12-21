"""Generate a file-level release manifest from pinned upstream blob evidence."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "scripts/release/provenance/files.json"


def is_release_path(name):
    """Apply the same local-artifact exclusions to Git and source-only checkouts."""
    path = Path(name)
    if path.name.startswith(".env") and path.name != ".env.example":
        return False
    if path.name in {
        ".DS_Store",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "credentials.json",
    }:
        return False
    if path.suffix.lower() in {".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx"}:
        return False
    if any(
        part
        in {
            ".git",
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            "dist",
            ".venv",
            "node_modules",
            ".cursor",
        }
        for part in path.parts
    ):
        return False
    if path.parts and path.parts[0] in {
        "plan",
        "logs",
        "results",
        "outputs",
        "eval_results",
        "test_logs",
    }:
        return False
    if "rubrics_configs" in path.parts or "checkpoints" in path.parts:
        return False
    if path.name.endswith(("_evolved.json", "_trace.json", "example_rubric.json")):
        return False
    if path.suffix.lower() in {".safetensors", ".ckpt", ".pth", ".pt", ".distcp", ".bin", ".onnx", ".gguf"}:
        return False
    return True


def source_files(root=ROOT):
    """Inventory tracked files and nonignored additions, or a source-only export."""
    if (root / ".git").exists():
        names = (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "ls-files",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                    "-z",
                ]
            )
            .decode()
            .split("\0")
        )
        return sorted(
            {
                name
                for name in names
                if name and is_release_path(name) and (root / name).is_file()
            }
        )
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and is_release_path(p.relative_to(root).as_posix())
    )


def upstream_path(name):
    """Compare bundled simulators against the paths in the pinned source trees."""
    if name.startswith("src/RLinf/"):
        return name.removeprefix("src/RLinf/")
    if name.startswith(("src/libero/", "src/RoboTwin/")):
        return name.removeprefix("src/")
    return name


def generate(root=ROOT):
    upstream = json.loads((root / "scripts/release/provenance/upstream_blobs.json").read_text())
    files = []
    present = set(source_files(root))
    for name in sorted(present - {MANIFEST}):
        data = (root / name).read_bytes()
        blob = hashlib.sha1(
            b"blob " + str(len(data)).encode() + b"\0" + data
        ).hexdigest()
        source = upstream_path(name)
        original = upstream.get(source)
        origin = original["origin"] if original else "Rubrics4VLA project addition"
        relation = (
            "unchanged"
            if original and original["blob"] == blob
            else "modified"
            if original
            else "project-added"
        )
        if not original and source.startswith(("libero/", "RoboTwin/")):
            origin = source.split("/", 1)[0] + " bundle addition; see third-party notices"
        if source.startswith("docs/upstream/"):
            origin = "RLinf archived documentation"
        files.append(
            {
                "path": name,
                "origin": origin,
                "relation": relation,
                "sha256": hashlib.sha256(data).hexdigest(),
                **({"upstream_blob": original["blob"]} if original else {}),
            }
        )
    return {
        "schema_version": 1,
        "excluded_self": MANIFEST,
        "classification_note": "Project-added describes a diff, not exclusive authorship.",
        "files": files,
        "absent_upstream_paths": sorted(set(upstream) - {upstream_path(p) for p in present}),
    }


def main():
    output = ROOT / MANIFEST
    manifest = generate()
    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(manifest['files'])} file records to {output}")


if __name__ == "__main__":
    main()
