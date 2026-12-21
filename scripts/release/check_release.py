"""Check source snapshot integrity and common credential literals; no network."""

import argparse
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from provenance import MANIFEST, ROOT, generate, source_files


def check(root):
    errors = []
    required = [
        "LICENSE",
        "NOTICE",
        "UPSTREAM.md",
        "CITATION.cff",
        "src/libero/LICENSE",
        "src/RoboTwin/LICENSE",
        "scripts/release/provenance/upstream.lock.json",
        MANIFEST,
    ]
    for path in required:
        if not (root / path).is_file():
            errors.append(f"Missing release metadata: {path}")
    if (root / "UPSTREAM.md").is_file() and "## Third-party notices" not in (
        root / "UPSTREAM.md"
    ).read_text():
        errors.append("Missing third-party notices in UPSTREAM.md")
    if (root / MANIFEST).is_file():
        expected = json.loads((root / MANIFEST).read_text())
        if expected != generate(root):
            errors.append(
                "Provenance manifest is stale; run scripts/release/provenance.py"
            )
    patterns = [
        re.compile(r"\bsk-[^\s\"'<>]{20,}"),
        re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}"),
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    ]
    for name in source_files(root):
        path = root / name
        if path.is_symlink():
            errors.append(f"Review source symlink before export: {name}")
            continue
        if name.endswith(
            (
                ".png",
                ".jpg",
                ".jpeg",
                ".gif",
                ".pdf",
                ".mp4",
                ".npy",
                ".npz",
                ".bddl",
                ".obj",
                ".stl",
            )
        ):
            continue
        try:
            text = path.read_text()
        except UnicodeError:
            continue
        for pattern in patterns:
            for match in pattern.finditer(text):
                errors.append(
                    f"Credential-like literal at {name}:{text.count(chr(10), 0, match.start()) + 1}"
                )
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    errors = check(args.root)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(
        "Source checks passed: manifest, required notices, and credential-pattern scan."
    )
    print("This does not scan Git history or validate external dataset/model licenses.")


if __name__ == "__main__":
    main()
