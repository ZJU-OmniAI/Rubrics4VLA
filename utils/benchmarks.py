"""Map the paper's benchmark names to the original RLinf configurations."""

LIBERO = {
    suite: f"libero_{key}_ppo_openpi_rubrics_evolving_full"
    for suite, key in {
        "spatial": "spatial", "object": "object", "goal": "goal", "long": "10"
    }.items()
}
ROBOTWIN = {
    task: f"robotwin_{task}_grpo_openvlaoft_rubrics_evolving"
    for task in ("move_can_pot", "place_container_plate", "place_empty_cup")
}
METAWORLD = "metaworld_50_ppo_openpi_pi05_rubrics"


def resolve_config(benchmark, suite=None, task=None):
    """Return a config name and the platform used by the RLinf shell scripts."""
    if suite and benchmark != "libero":
        raise ValueError("--suite is only valid with libero")
    if task and benchmark != "robotwin":
        raise ValueError("--task is only valid with robotwin")
    if benchmark == "libero":
        return LIBERO[suite or "goal"], "LIBERO"
    if benchmark == "robotwin":
        if not task:
            raise ValueError("robotwin requires --task")
        return ROBOTWIN[task], "ALOHA"
    if benchmark == "metaworld":
        return METAWORLD, "LIBERO"
    raise ValueError(f"Unknown benchmark: {benchmark}")
