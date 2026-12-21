"""The VLA worker must use the batch already fetched by the SFT loop."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils import _pytree


def test_openpi_does_not_advance_iterator_twice():
    # Compile just this method to avoid starting the distributed worker runtime.
    path = (
        Path(__file__).resolve().parents[2] / "rlinf/workers/sft/fsdp_vla_sft_worker.py"
    )
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef))
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "get_train_model_output"
    )
    model_type = type(
        "SupportedModel",
        (),
        {"LINGBOTVLA": "lingbot", "__new__": lambda cls, value: value},
    )
    namespace = {
        "Any": object,
        "torch": torch,
        "_pytree": _pytree,
        "SupportedModel": model_type,
        "ForwardType": SimpleNamespace(SFT="sft"),
        "register_pytree_dataclasses": lambda x: None,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    actions = torch.ones(1, 5, 32)
    observation = {"state": torch.zeros(1, 32)}
    worker = SimpleNamespace(
        cfg=SimpleNamespace(
            actor=SimpleNamespace(model=SimpleNamespace(model_type="openpi"))
        ),
        data_iter=iter(()),
        device="cpu",
        amp_context=nullcontext(),
        model=lambda **kwargs: kwargs["data"]["actions"].sum(),
    )
    assert (
        namespace["get_train_model_output"](worker, (observation, actions)).item()
        == 160
    )
