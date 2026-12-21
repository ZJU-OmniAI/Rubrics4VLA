"""Verify a continued-SFT checkpoint against its base and run strict reload inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from toolkits.collect_metaworld_pi05 import model_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.no_value_head = True
    torch.set_num_threads(4)
    weights = torch.load(
        args.model_path / "model_state_dict/full_weights.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    changed, unchanged, frozen = [], [], []
    with safe_open(args.base / "model.safetensors", framework="pt") as base:
        for key, value in weights.items():
            assert torch.isfinite(value).all(), f"Nonfinite weight: {key}"
            if key not in base.keys():
                continue  # tied weights may have only one name in safetensors
            original = base.get_tensor(key).to(value.dtype)
            equal = torch.equal(value, original)
            (unchanged if equal else changed).append(key)
            if key.startswith("paligemma_with_expert.paligemma."):
                assert equal, f"Frozen VLM changed: {key}"
                frozen.append(key)
    assert frozen and changed, "Expected frozen VLM and updated action expert"
    assert any("gemma_expert" in key for key in changed)
    assert "action_out_proj.weight" in changed

    from rlinf.models.embodiment.openpi import get_model

    model = get_model(model_config(args))
    # Unlike the production loader's strict=False, require every policy tensor.
    model.load_state_dict(weights, strict=True)
    model = model.to("cuda").eval()
    record = json.loads(args.episode.read_text())
    with np.load(args.episode.with_suffix(".npz"), allow_pickle=False) as data:
        obs = {
            "main_images": torch.from_numpy(data["images"][:1].copy()),
            "states": torch.from_numpy(data["states"][:1].copy()),
            "task_descriptions": [record["task_description"]],
            "wrist_images": None,
            "extra_view_images": None,
        }
    with torch.inference_mode():
        actions, _ = model.predict_action_batch(obs, mode="eval", compute_values=False)
    actions = torch.as_tensor(actions)
    assert actions.shape == (1, 5, 4) and torch.isfinite(actions).all()
    report = {
        "checkpoint": str(args.model_path.resolve()),
        "base": str(args.base.resolve()),
        "strict_reload": True,
        "all_weights_finite": True,
        "unchanged_vlm_tensors": len(frozen),
        "changed_tensors": changed,
        "unchanged_tensors": len(unchanged),
        "inference_action_shape": list(actions.shape),
        "inference_actions_finite": True,
    }
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
