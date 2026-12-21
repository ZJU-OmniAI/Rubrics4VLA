"""Load local LeRobot sources without merging files or downloading missing episodes."""

import json
from pathlib import Path

import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import ConcatDataset, DistributedSampler


class SubsetLeRobotDataset(LeRobotDataset):
    """Translate original episode IDs to subset positions for action padding."""

    def __init__(self, *args, prepared_cache=None, **kwargs):
        self.prepared_cache = Path(prepared_cache) if prepared_cache else None
        super().__init__(*args, **kwargs)

    def load_hf_dataset(self):
        """Read completed Arrow shards without a mutable NAS cache builder."""
        if self.prepared_cache is None:
            return super().load_hf_dataset()
        from datasets import Dataset, concatenate_datasets
        from lerobot.common.datasets.utils import hf_transform_to_torch

        info = json.loads((self.prepared_cache / "dataset_info.json").read_text())
        indices = (
            self.episodes if self.episodes is not None else list(self.meta.episodes)
        )
        expected_files = {
            str(self.root / self.meta.get_data_file_path(episode))
            for episode in indices
        }
        if set(info["download_checksums"]) != expected_files:
            raise ValueError("Prepared cache does not match the selected source files")
        split = info["splits"]["train"]
        lengths = split.get("shard_lengths") or [split["num_examples"]]
        shards = []
        for i, length in enumerate(lengths):
            name = (
                f"parquet-train-{i:05d}-of-{len(lengths):05d}.arrow"
                if len(lengths) > 1
                else "parquet-train.arrow"
            )
            shard = Dataset.from_file(str(self.prepared_cache / name))
            if len(shard) != length:
                raise ValueError(f"Incomplete Arrow shard: {name}")
            shards.append(shard)
        dataset = concatenate_datasets(shards)
        expected_ids = np.repeat(
            indices, [self.meta.episodes[episode]["length"] for episode in indices]
        )
        actual_ids = dataset.data.column("episode_index").to_numpy()
        if not np.array_equal(actual_ids, expected_ids):
            raise ValueError(
                "Prepared cache episode order/length does not match source"
            )
        dataset.set_transform(hf_transform_to_torch)
        return dataset

    def _get_query_indices(self, idx: int, ep_idx: int):
        if self.episodes is not None:
            if not hasattr(self, "_episode_positions"):
                self._episode_positions = {
                    episode: position for position, episode in enumerate(self.episodes)
                }
            ep_idx = self._episode_positions[ep_idx]
        return super()._get_query_indices(idx, ep_idx)


def build_mixed_dataset(config, sources):
    """Apply each source's task mapping before concatenating frame windows."""
    import openpi.training.data_loader as loader
    import openpi.transforms as transforms
    from lerobot.common.datasets.lerobot_dataset import (
        LeRobotDatasetMetadata,
    )

    data_config = config.data.create(config.assets_dirs, config.model)
    datasets = []
    for source in sources:
        root = Path(source["root"])
        manifest = source.get("episode_manifest")
        subset = json.loads(Path(manifest).read_text()) if manifest else None
        episodes = subset["episode_indices"] if subset else None
        revision = subset["revision"] if subset else None
        if not (root / "meta/info.json").is_file():
            raise FileNotFoundError(root / "meta/info.json")
        meta = LeRobotDatasetMetadata(source["repo_id"], root=root, revision=revision)
        indices = episodes if episodes is not None else list(meta.episodes)
        if len(indices) != source["expected_episodes"] or len(set(indices)) != len(
            indices
        ):
            raise ValueError(f"Unexpected episode selection: {root}")
        for episode in indices:
            path = root / meta.get_data_file_path(episode)
            if not path.is_file():
                raise FileNotFoundError(path)
        dataset = SubsetLeRobotDataset(
            source["repo_id"],
            root=root,
            prepared_cache=source.get("prepared_cache"),
            episodes=episodes,
            revision=revision,
            download_videos=False,
            delta_timestamps={
                key: [t / meta.fps for t in range(config.model.action_horizon)]
                for key in data_config.action_sequence_keys
            },
        )
        if dataset.num_episodes != source["expected_episodes"]:
            raise ValueError(f"Loaded unexpected episode count: {root}")
        dataset = loader.TransformedDataset(
            dataset, [transforms.PromptFromLeRobotTask(meta.tasks)]
        )
        datasets.append(loader.transform_dataset(dataset, data_config))
    return ConcatDataset(datasets), data_config


def build_mixed_data_loader(config, sources):
    """Use OpenPI batching and distributed sampling on all selected frames."""
    import openpi.training.data_loader as loader

    dataset, data_config = build_mixed_dataset(config, sources)
    distributed = torch.distributed.is_initialized()
    world_size = torch.distributed.get_world_size() if distributed else 1
    if config.batch_size % world_size:
        raise ValueError("Batch size must be divisible by world size")
    sampler = (
        DistributedSampler(dataset, shuffle=True, seed=config.seed, drop_last=True)
        if distributed
        else None
    )
    batches = loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size // world_size,
        sharding=None,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        seed=config.seed,
        framework="pytorch",
    )
    return loader.DataLoaderImpl(data_config, batches)
