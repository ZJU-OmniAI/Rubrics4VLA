"""Helpers for selecting per-actor rubrics API credentials."""


_MISSING = object()


def _cfg_get(cfg, key: str, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        try:
            value = cfg.get(key, _MISSING)
            if value is not _MISSING:
                return value
        except Exception:
            pass
    return getattr(cfg, key, default)


def select_actor_vlm_api_key(
    rubrics_cfg,
    *,
    actor_rank: int,
    actor_world_size: int,
) -> str:
    """Select one VLM API key for this actor rank.

    ``rubrics.vlm_api_keys`` is an optional list keyed by actor rank. If omitted,
    legacy ``rubrics.vlm_api_key`` is used for every actor.
    """
    api_keys = _cfg_get(rubrics_cfg, "vlm_api_keys", None)
    if api_keys is None:
        api_key = _cfg_get(rubrics_cfg, "vlm_api_key", None)
        if api_key is None or str(api_key).strip() == "":
            raise ValueError("rubrics.vlm_api_key is required when vlm_api_keys is not set.")
        return str(api_key)

    api_keys = list(api_keys)
    if len(api_keys) < actor_world_size:
        raise ValueError(
            "rubrics.vlm_api_keys must provide at least one key per actor rank: "
            f"got {len(api_keys)} key(s), actor_world_size={actor_world_size}."
        )
    api_key = api_keys[actor_rank]
    if api_key is None or str(api_key).strip() == "":
        raise ValueError(
            f"rubrics.vlm_api_keys[{actor_rank}] is empty for actor_rank={actor_rank}."
        )
    return str(api_key)
