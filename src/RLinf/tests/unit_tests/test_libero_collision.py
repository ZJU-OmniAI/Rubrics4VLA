import json
import importlib.util
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[2]
_MODULE_PATH = _ROOT / "rlinf" / "utils" / "libero_collision.py"
_SPEC = importlib.util.spec_from_file_location("libero_collision", _MODULE_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
classify_unique_collision_events = _MOD.classify_unique_collision_events


def test_libero_collision_filters_effective_contacts(tmp_path):
    spec = {
        "operable_entities": [
            {"category": "object", "instance_names": ["cream_cheese_1"]},
            {"category": "fixture", "body_names": ["bowl_1_main"]},
        ]
    }
    (tmp_path / "libero_goal_task_6.json").write_text(json.dumps(spec))

    raw_events = [
        {
            "step": 1,
            "body1": "robot0_link7",
            "body2": "cream_cheese_1_main",
            "body1_type": "robot",
            "body2_type": "object",
        },
        {
            "step": 2,
            "body1": "cream_cheese_1_main",
            "body2": "bowl_1_main",
            "body1_type": "object",
            "body2_type": "fixture",
        },
        {
            "step": 3,
            "body1": "robot0_link7",
            "body2": "wooden_cabinet_1_base",
            "body1_type": "robot",
            "body2_type": "fixture",
        },
        {
            "step": 4,
            "body1": "cream_cheese_1_main",
            "body2": "table",
            "body1_type": "object",
            "body2_type": "scene",
        },
        {
            "step": 5,
            "body1": "table",
            "body2": "cream_cheese_1_main",
            "body1_type": "scene",
            "body2_type": "object",
        },
    ]

    all_events, effective_events = classify_unique_collision_events(
        raw_events,
        task_suite_name="libero_goal",
        task_id=6,
        task_objects_dir=str(tmp_path),
    )

    assert len(all_events) == 4
    assert [
        (event["body1_type"], event["body2_type"]) for event in effective_events
    ] == [
        ("robot", "fixture"),
        ("operable", "inoperable"),
    ]


def test_libero_collision_keeps_normal_operable_contacts_non_effective(tmp_path):
    spec = {
        "operable_entities": [
            {"category": "object", "instance_names": ["plate_1"]},
            {"category": "fixture", "body_names": ["flat_stove_1_burner"]},
        ]
    }
    (tmp_path / "libero_goal_task_5.json").write_text(json.dumps(spec))

    raw_events = [
        {
            "step": 1,
            "body1": "robot0_right_gripper",
            "body2": "plate_1_main",
            "body1_type": "robot",
            "body2_type": "object",
        },
        {
            "step": 2,
            "body1": "plate_1_main",
            "body2": "flat_stove_1_burner",
            "body1_type": "object",
            "body2_type": "fixture",
        },
    ]

    all_events, effective_events = classify_unique_collision_events(
        raw_events,
        task_suite_name="libero_goal",
        task_id=5,
        task_objects_dir=str(tmp_path),
    )

    assert len(all_events) == 2
    assert effective_events == []
