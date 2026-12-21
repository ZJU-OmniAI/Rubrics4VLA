"""Balanced selection must preserve scarce tasks and prefer fewer contacts."""

from collections import Counter
from pathlib import Path

import pytest

from toolkits.select_metaworld_sft_balanced import balanced_selection


def test_fair_quotas_and_contact_ranking():
    records = []
    for task, counts in enumerate(([0], [3, 0, 2, 1, 4], [8, 0, 2, 1, 9])):
        for index, collisions in enumerate(counts):
            records.append(
                (
                    Path(f"{task}_{index}"),
                    {"task_id": task, "collision_count": collisions, "steps": 50},
                )
            )
    selected = balanced_selection(records, 7)
    assert Counter(r["task_id"] for _, r in selected) == {0: 1, 1: 3, 2: 3}
    for task in (1, 2):
        assert sorted(
            r["collision_count"] for _, r in selected if r["task_id"] == task
        ) == [0, 1, 2]
    assert len({p for p, _ in selected}) == 7
    assert selected == balanced_selection(list(reversed(records)), 7)
    with pytest.raises(ValueError):
        balanced_selection(records, 12)


def test_partial_last_quota_prefers_lower_contact_candidate():
    records = [
        (Path(str(t)), {"task_id": t, "collision_count": c, "steps": 50})
        for t, c in enumerate([5, 0, 2])
    ]
    assert {r["task_id"] for _, r in balanced_selection(records, 2)} == {1, 2}
