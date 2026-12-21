"""Utilities for LIBERO collision event classification."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_EMPTY_SPEC = {"object_instances": frozenset(), "fixture_bodies": frozenset()}
_ACTOR_TYPES = {"robot", "operable"}
_OBSTACLE_TYPES = {"fixture", "inoperable"}


def default_libero_task_objects_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "data" / "libero_task_objects"


@lru_cache(maxsize=256)
def load_task_operable_spec(
    task_suite_name: str | None,
    task_id: int | None,
    task_objects_dir: str | None = None,
) -> dict[str, frozenset[str]]:
    if not task_suite_name or task_id is None:
        return _EMPTY_SPEC

    base_dir = (
        Path(task_objects_dir)
        if task_objects_dir
        else default_libero_task_objects_dir()
    )
    path = base_dir / f"{task_suite_name}_task_{int(task_id)}.json"
    if not path.exists():
        logger.warning("[LIBERO collision] missing task object spec: %s", path)
        return _EMPTY_SPEC

    with path.open("r") as f:
        payload = json.load(f)

    object_instances = set()
    fixture_bodies = set()
    for entity in payload.get("operable_entities", []):
        category = entity.get("category")
        if category == "object":
            object_instances.update(
                name for name in entity.get("instance_names", []) if name
            )
        elif category == "fixture":
            fixture_bodies.update(
                name for name in entity.get("body_names", []) if name
            )

    return {
        "object_instances": frozenset(object_instances),
        "fixture_bodies": frozenset(fixture_bodies),
    }


def body_matches_instance_name(body_name: str, instance_name: str) -> bool:
    return body_name == instance_name or body_name.startswith(f"{instance_name}_")


def classify_collision_body(
    body_name: str | None,
    original_type: Any,
    operable_spec: dict[str, frozenset[str]],
) -> str:
    if not body_name:
        return "inoperable"
    if body_name.startswith("robot0_") or body_name.startswith("gripper0_"):
        return "robot"
    for instance_name in operable_spec.get("object_instances", frozenset()):
        if body_matches_instance_name(body_name, instance_name):
            return "operable"
    if body_name in operable_spec.get("fixture_bodies", frozenset()):
        return "operable"
    if original_type == "fixture":
        return "fixture"
    return "inoperable"


def _original_type_for_body(event: dict, body_name: str) -> Any:
    if event.get("body1") == body_name:
        return event.get("body1_type")
    if event.get("body2") == body_name:
        return event.get("body2_type")
    return None


def is_effective_collision_event(event: dict) -> bool:
    body1_type = event.get("body1_type")
    body2_type = event.get("body2_type")
    return (
        body1_type in _ACTOR_TYPES and body2_type in _OBSTACLE_TYPES
    ) or (
        body2_type in _ACTOR_TYPES and body1_type in _OBSTACLE_TYPES
    )


def classify_unique_collision_events(
    raw_events: list[dict],
    *,
    task_suite_name: str | None,
    task_id: int | None,
    task_objects_dir: str | None = None,
    count_contact_enters: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Classify unique body-pair contacts and return all/effective events.

    Effective collisions are unique contacts where either the robot or a task
    operable body touches a non-target fixture or inoperable body.
    With count_contact_enters, preserve re-entry events at different control
    steps. Inputs must be contact-enter events, not per-frame contact snapshots.
    """
    operable_spec = load_task_operable_spec(
        task_suite_name,
        int(task_id) if task_id is not None else None,
        task_objects_dir,
    )
    all_events = []
    effective_events = []
    seen_pairs = set()

    for event in raw_events:
        body1 = event.get("body1")
        body2 = event.get("body2")
        if not body1 or not body2:
            continue
        pair = tuple(sorted((body1, body2)))
        event_key = (event.get("step"), pair) if count_contact_enters else pair
        if event_key in seen_pairs:
            continue
        seen_pairs.add(event_key)

        classified = {
            "step": event.get("step"),
            "body1": pair[0],
            "body2": pair[1],
            "body1_type": classify_collision_body(
                pair[0],
                _original_type_for_body(event, pair[0]),
                operable_spec,
            ),
            "body2_type": classify_collision_body(
                pair[1],
                _original_type_for_body(event, pair[1]),
                operable_spec,
            ),
        }
        all_events.append(classified)
        if is_effective_collision_event(classified):
            effective_events.append(classified)

    return all_events, effective_events
