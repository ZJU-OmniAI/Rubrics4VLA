"""Explicit FSDP exclusions must never leave trainable parameters unsynchronized."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf


def test_exclusion_requires_frozen_parameters(monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "rlinf/hybrid_engines/fsdp/strategy/fsdp.py"
    )
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if node.name == "wrap_model")
    wrapper = Mock()
    namespace = {
        "nn": torch.nn,
        "DeviceMesh": object,
        "FSDP": wrapper,
        "os": os,
        "init_fn": None,
        "torch_dtype_from_precision": lambda value: value,
        "MixedPrecision": Mock(),
        "get_sharding_strategy": lambda value: value,
        "get_fsdp_wrap_policy": Mock(return_value=None),
        "get_backward_prefetch_strategy": lambda value: value,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    config = OmegaConf.create(
        {
            "model": {"is_lora": False, "model_type": "openpi"},
            "fsdp_config": {
                "mixed_precision": dict.fromkeys(
                    ("param_dtype", "reduce_dtype", "buffer_dtype")
                ),
                "sharding_strategy": "no_shard",
                "ignored_frozen_modules": ["vision"],
                "backward_prefetch": None,
                "forward_prefetch": False,
                "limit_all_gathers": False,
                "use_orig_params": True,
            },
        }
    )
    model = torch.nn.ModuleDict({"vision": torch.nn.Linear(2, 2)})
    strategy = SimpleNamespace(cfg=config)
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(ValueError, match="Cannot exclude trainable module"):
        namespace["wrap_model"](strategy, model, None)
    wrapper.assert_not_called()
    model.vision.requires_grad_(False)
    namespace["wrap_model"](strategy, model, None)
    assert wrapper.call_args.kwargs["ignored_modules"] == [model.vision]
