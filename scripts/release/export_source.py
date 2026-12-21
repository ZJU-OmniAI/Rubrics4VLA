"""Export the checked worktree without Git history or known local artifacts."""

import argparse
import hashlib
import zipfile
from pathlib import Path

import sys

sys.dont_write_bytecode = True

from check_release import check
from provenance import ROOT, source_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist/rubrics4vla-source.zip"
    )
    args = parser.parse_args()
    errors = check(ROOT)
    if errors:
        raise SystemExit("\n".join(errors))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit(
            f"Output already exists: {args.output}; choose a new output path"
        )
    names = source_files(ROOT)
    with zipfile.ZipFile(
        args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name in names:
            if name.startswith(".git/") or name.startswith("dist/"):
                continue
            archive.write(ROOT / name, "rubrics4vla/" + name)
    print(args.output)
    print("SHA256:", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
