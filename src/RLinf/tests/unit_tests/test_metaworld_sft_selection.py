"""A zero collision count is not sufficient without detector provenance."""

import json

from toolkits.prepare_metaworld_sft import select_records


def test_selection_requires_measured_collisions_and_alignment(tmp_path):
    valid = {
        "success_once": True,
        "collision_count": 0,
        "collision_detector_enabled": True,
        "sft_alignment": "pre_action_observation_t_action_t",
    }
    records = [
        valid,
        {**valid, "collision_detector_enabled": False},
        {**valid, "success_once": False},
        {**valid, "collision_count": 1},
        {**valid, "sft_alignment": None},
    ]
    for i, record in enumerate(records):
        (tmp_path / f"trial_{i}.json").write_text(json.dumps(record))
    selected, rejected = select_records(tmp_path, 0)
    assert len(selected) == 1
    assert rejected == {
        "unknown_collision_coverage": 1,
        "failure": 1,
        "too_many_collisions": 1,
        "missing_aligned_observations": 1,
    }
