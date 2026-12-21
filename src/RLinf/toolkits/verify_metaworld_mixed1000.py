"""CPU integration check for the two-source SFT loader; does not train a model."""

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.data.openpi_mixture import build_mixed_dataset
from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config


def main():
    torch.set_num_threads(4)
    cfg = OmegaConf.load("examples/sft/config/metaworld_mixed1000_sft_openpi_pi05.yaml")
    config = get_openpi_config(
        cfg.actor.model.openpi.config_name,
        model_path=cfg.actor.model.model_path,
        batch_size=2,
        data_kwargs=cfg.actor.openpi_data,
    )
    dataset, _ = build_mixed_dataset(config, cfg.actor.openpi_sources)
    assert [len(d) for d in dataset.datasets] == [26805, 41743]
    report = {"episodes": 1000, "frames": len(dataset), "sources": []}
    for transformed, source in zip(dataset.datasets, cfg.actor.openpi_sources):
        raw = transformed._dataset._dataset
        print(f"Checking boundaries: {source.root}", flush=True)
        full_table = raw.hf_dataset
        raw.hf_dataset = full_table.select_columns(
            ["action", "episode_index", "task_index", "timestamp", "frame_index", "index"]
        )
        checked = 0
        for start, end in zip(
            raw.episode_data_index["from"], raw.episode_data_index["to"]
        ):
            for index in (int(start), int(end) - 1):
                item = raw[index]
                assert item["action"].shape == (5, 4)
                assert torch.isfinite(item["action"]).all()
                # At an episode's last frame, action padding must stay in that episode.
                if index == int(end) - 1:
                    assert torch.equal(item["action"], item["action"][:1].expand(5, 4))
                assert int(item["task_index"]) in raw.meta.tasks
                checked += 1
        raw.hf_dataset = full_table
        for index in (0, len(transformed) - 1):
            sample = transformed[index]
            assert sample["actions"].shape == (5, 32)
            assert np.isfinite(sample["actions"]).all()
            assert sample["tokenized_prompt"].size > 0
        report["sources"].append(
            {
                "root": source.root,
                "episodes": raw.num_episodes,
                "frames": len(raw),
                "boundary_samples_checked": checked,
            }
        )
    import openpi.training.data_loader as loader
    from torch.utils.data import Subset

    batches = loader.TorchDataLoader(
        Subset(dataset, [0, 26805]),
        local_batch_size=2,
        sharding=None,
        num_workers=0,
        num_batches=1,
        framework="pytorch",
    )
    observation, actions = next(iter(loader.DataLoaderImpl(None, batches)))
    assert actions.shape == (2, 5, 32) and torch.isfinite(actions).all()
    assert observation.state.shape == (2, 32)
    report["cross_source_batch_shape"] = list(actions.shape)
    output = Path("sft_results/metaworld_mixed1000/dataset_verification.json")
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
