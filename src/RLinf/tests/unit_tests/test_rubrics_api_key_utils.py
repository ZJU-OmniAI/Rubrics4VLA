# ruff: noqa: D103
import pytest
from omegaconf import OmegaConf

from rlinf.algorithms.rewards.rubrics.api_key_utils import select_actor_vlm_api_key


def test_select_actor_vlm_api_key_uses_rank_specific_key():
    cfg = OmegaConf.create(
        {
            "vlm_api_key": "fallback",
            "vlm_api_keys": ["actor0", "actor1", "actor2"],
        }
    )

    assert select_actor_vlm_api_key(cfg, actor_rank=1, actor_world_size=3) == "actor1"


def test_select_actor_vlm_api_key_falls_back_to_single_key():
    cfg = OmegaConf.create({"vlm_api_key": "fallback"})

    assert select_actor_vlm_api_key(cfg, actor_rank=2, actor_world_size=4) == "fallback"


def test_select_actor_vlm_api_key_requires_enough_keys():
    cfg = OmegaConf.create(
        {
            "vlm_api_key": "fallback",
            "vlm_api_keys": ["actor0", "actor1"],
        }
    )

    with pytest.raises(ValueError, match="at least one key per actor rank"):
        select_actor_vlm_api_key(cfg, actor_rank=1, actor_world_size=3)


def test_select_actor_vlm_api_key_rejects_empty_rank_key():
    cfg = OmegaConf.create(
        {
            "vlm_api_key": "fallback",
            "vlm_api_keys": ["actor0", ""],
        }
    )

    with pytest.raises(ValueError, match=r"vlm_api_keys\[1\] is empty"):
        select_actor_vlm_api_key(cfg, actor_rank=1, actor_world_size=2)
