"""Repair previously collected MetaWorld videos without double-flipping them."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path


def file_digest(path: Path) -> str:
    """Return a stable digest used to recognize an untouched backup."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Rotate each legacy MP4 once, preserving its original under backup root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backup-root", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    backup_root = args.backup_root.resolve()
    videos = sorted(root.rglob("*.mp4"))
    fixed = skipped = 0
    for source in videos:
        if source.name.endswith(".orientation.tmp.mp4"):
            continue
        backup = backup_root / source.relative_to(root)
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists() and file_digest(source) != file_digest(backup):
            print(f"already fixed: {source}")
            skipped += 1
            continue
        if not backup.exists():
            shutil.copy2(source, backup)

        temporary = source.with_name(source.stem + ".orientation.tmp.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vf",
                "hflip,vflip",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(temporary),
            ],
            check=True,
        )
        temporary.replace(source)
        print(f"fixed: {source}")
        fixed += 1
    print(f"done: fixed={fixed}, already_fixed={skipped}, total={fixed + skipped}")


if __name__ == "__main__":
    main()
