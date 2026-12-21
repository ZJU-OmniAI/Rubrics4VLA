"""Download exactly ten episodes per MT50 task from the compatible public v2.1 dataset."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "lerobot/metaworld_mt50"
REVISION = "71028d190ff5d9dee452928fba89cc2a0754fe30"
ROOT = Path(os.environ.get("METAWORLD_DATA_DIR", "sft_data/public_metaworld_mt50_v21_500"))
LOGS = Path(os.environ.get("METAWORLD_DOWNLOAD_LOG_DIR", "logs/metaworld500_download"))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.dataset_info(REPO, revision=REVISION, files_metadata=True)
    sizes = {file.rfilename: file.size for file in info.siblings}
    # The public dataset stores 50 consecutive demonstrations per task.
    # Spread the ten selected demonstrations across the entire block.
    episodes = [task * 50 + offset for task in range(50) for offset in range(0, 50, 5)]
    files = [
        f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        for episode in episodes
    ]
    assert len(files) == 500 and all(file in sizes for file in files)
    metadata = [
        name for name in sizes if name.startswith("meta/") or name == "README.md"
    ]
    manifest = {
        "repo_id": REPO,
        "revision": REVISION,
        "episode_indices": episodes,
        "trajectory_files": files,
        "expected_trajectory_bytes": sum(sizes[name] for name in files),
        "format": "LeRobot v2.1 partial snapshot; original episode indices retained",
        "loading_note": "Pass episode_indices as episodes= to LeRobotDataset; do not auto-download the full repo.",
    }
    (ROOT / "subset_manifest.json").write_text(json.dumps(manifest, indent=2))

    def download(name):
        path = Path(
            hf_hub_download(
                REPO, name, repo_type="dataset", revision=REVISION, local_dir=ROOT
            )
        )
        assert path.stat().st_size == sizes[name], name
        return name

    for name in metadata:
        download(name)
    print(
        f"Downloading 500 episodes, {manifest['expected_trajectory_bytes'] / 1e9:.3f} GB",
        flush=True,
    )
    completed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(download, name) for name in files]
        for job in as_completed(jobs):
            job.result()
            completed += 1
            status = {
                "state": "downloading",
                "completed": completed,
                "target": 500,
                "root": str(ROOT),
            }
            (LOGS / "status.json").write_text(json.dumps(status, indent=2))
            if completed % 10 == 0:
                print(f"Downloaded {completed}/500", flush=True)
    task_counts = Counter()
    frames = 0
    for name in files:
        table = pq.read_table(ROOT / name, columns=["task_id", "episode_index"])
        task_ids = set(table.column("task_id").to_pylist())
        assert len(task_ids) == 1, name
        task_counts[next(iter(task_ids))] += 1
        frames += len(table)
    assert len(task_counts) == 50 and set(task_counts.values()) == {10}, task_counts
    assert len(list((ROOT / "data").rglob("*.parquet"))) == 500
    status = {
        "state": "complete",
        "episodes": 500,
        "environment_tasks": 50,
        "episodes_per_task": 10,
        "frames": frames,
        "trajectory_bytes": manifest["expected_trajectory_bytes"],
        "task_counts": dict(sorted(task_counts.items())),
        "root": str(ROOT),
        "revision": REVISION,
    }
    (ROOT / "subset_verification.json").write_text(json.dumps(status, indent=2))
    (LOGS / "status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
