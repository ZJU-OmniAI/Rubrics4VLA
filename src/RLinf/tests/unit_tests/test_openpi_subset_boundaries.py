"""Regression for non-contiguous original episode IDs in public subsets."""

import json
from types import SimpleNamespace

import pyarrow as pa
import pytest
import torch
from filelock import FileLock

from rlinf.data.openpi_mixture import SubsetLeRobotDataset


def test_noncontiguous_episode_action_chunks():
    dataset = object.__new__(SubsetLeRobotDataset)
    dataset.episodes = [0, 5, 2495]
    dataset.episode_data_index = {
        "from": torch.tensor([0, 3, 7]),
        "to": torch.tensor([3, 7, 9]),
    }
    dataset.delta_indices = {"action": [0, 1, 2, 3, 4]}
    indices, padding = dataset._get_query_indices(6, 5)
    assert indices["action"] == [6] * 5
    assert padding["action_is_pad"].tolist() == [False, True, True, True, True]
    indices, _ = dataset._get_query_indices(7, 2495)
    assert indices["action"] == [7, 8, 8, 8, 8]


def test_prepared_cache_never_acquires_file_lock(tmp_path, monkeypatch):
    def reject_lock(*args, **kwargs):
        raise PermissionError("NAS flock denied")

    monkeypatch.setattr(FileLock, "acquire", reject_lock)
    table = pa.table({"episode_index": [0, 0, 5], "action": [[1.0], [2.0], [3.0]]})
    with pa.OSFile(str(tmp_path / "parquet-train.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    (tmp_path / "dataset_info.json").write_text(
        json.dumps(
            {
                "download_checksums": {
                    str(tmp_path / "0.parquet"): {},
                    str(tmp_path / "5.parquet"): {},
                },
                "splits": {"train": {"num_examples": 3}},
            }
        )
    )
    dataset = object.__new__(SubsetLeRobotDataset)
    dataset.prepared_cache = tmp_path
    dataset.root = tmp_path
    dataset.episodes = [0, 5]
    dataset.meta = SimpleNamespace(
        episodes={0: {"length": 2}, 5: {"length": 1}},
        get_data_file_path=lambda episode: f"{episode}.parquet",
    )
    loaded = dataset.load_hf_dataset()
    assert len(loaded) == 3
    assert loaded[2]["action"].tolist() == [3.0]
    dataset.episodes = [5, 0]
    with pytest.raises(ValueError, match="episode order/length"):
        dataset.load_hf_dataset()
