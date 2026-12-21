import json

import pytest

from vlm_eval.rubrics import (
    build_prompt,
    compute_quality_scores_from_errors,
    fuse_reward,
    is_evolved_format,
    load_rubric_configs,
    normalize_error_point_scoring,
    parse_classic_response,
    parse_evolved_response,
    score_keys_for_config,
)
from vlm_eval.video_utils import collect_video_metadata, load_videos_from_prepared_dir


CLASSIC_RUBRIC = {
    "task": "open the middle drawer of the cabinet",
    "task_id": 0,
    "dimensions": {
        "task_progress": {
            "description": "Progress toward opening the drawer.",
            "anchors": {"0.0": "no progress", "1.0": "drawer opened"},
        },
        "smoothness": {
            "description": "Motion smoothness.",
            "anchors": {"0.0": "jerky", "1.0": "smooth"},
        },
        "manipulation_quality": {
            "description": "Handle grasp and pull quality.",
            "anchors": {"0.0": "misses handle", "1.0": "clean pull"},
        },
        "safety": {
            "description": "Avoids unintended collisions.",
            "anchors": {"0.0": "collision", "1.0": "no collision"},
        },
    },
}


EVOLVED_RUBRIC = {
    "task": "open the middle drawer of the cabinet",
    "task_id": 0,
    "dimensions": {
        "subgoal_progress": {
            "description": "Progress toward opening the drawer.",
            "anchors": {
                "0.0": "no progress",
                "0.67": "drawer partially open",
                "1.0": "drawer opened",
            },
        },
        "environmental_constraints": {
            "points": [{"id": "ec_1", "description": "Collides with the cabinet."}]
        },
        "motion_specification": {
            "points": [{"id": "ms_1", "description": "Moves away from the drawer."}]
        },
        "interaction_quality": {
            "points": [{"id": "iq_1", "description": "Misses the drawer handle."}]
        },
    },
}


def test_prefer_evolved_maps_evolved_suffix_to_base_task_id(tmp_path):
    (tmp_path / "libero_goal_task_0.json").write_text(json.dumps(CLASSIC_RUBRIC))
    evolving_dir = tmp_path / "evolving"
    evolving_dir.mkdir()
    (evolving_dir / "libero_goal_task_0_evolved.json").write_text(
        json.dumps(EVOLVED_RUBRIC)
    )

    classic_by_id, _ = load_rubric_configs(str(tmp_path), prefer_evolved=False)
    evolved_by_id, _ = load_rubric_configs(str(tmp_path), prefer_evolved=True)

    assert is_evolved_format(classic_by_id["libero_goal_task_0"]) is False
    assert is_evolved_format(evolved_by_id["libero_goal_task_0"]) is True


def test_classic_and_evolved_loaders_do_not_fallback(tmp_path):
    classic_only = tmp_path / "classic_only"
    classic_only.mkdir()
    (classic_only / "libero_goal_task_0.json").write_text(json.dumps(CLASSIC_RUBRIC))

    evolved_only = tmp_path / "evolved_only"
    evolved_only.mkdir()
    (evolved_only / "libero_goal_task_0_evolved.json").write_text(
        json.dumps(EVOLVED_RUBRIC)
    )

    strict_evolved_by_id, _ = load_rubric_configs(
        str(classic_only), prefer_evolved=True
    )
    strict_classic_by_id, _ = load_rubric_configs(
        str(evolved_only), prefer_evolved=False
    )

    assert "libero_goal_task_0" not in strict_evolved_by_id
    assert "libero_goal_task_0" not in strict_classic_by_id


def test_load_rubric_configs_uses_robotwin_task_key(tmp_path):
    config = dict(EVOLVED_RUBRIC)
    config["task_key"] = "robotwin-beat-block-hammer"
    (tmp_path / "some_other_name_evolved.json").write_text(json.dumps(config))

    evolved_by_id, _ = load_rubric_configs(str(tmp_path), prefer_evolved=True)

    assert "robotwin_beat_block_hammer" in evolved_by_id
    assert evolved_by_id["robotwin_beat_block_hammer"]["task_key"] == "robotwin_beat_block_hammer"


def test_load_rubric_configs_uses_filename_task_key_fallback(tmp_path):
    config = dict(EVOLVED_RUBRIC)
    config.pop("task_key", None)
    (tmp_path / "robotwin_beat_block_hammer_evolved.json").write_text(json.dumps(config))

    evolved_by_id, _ = load_rubric_configs(str(tmp_path), prefer_evolved=True)

    assert "robotwin_beat_block_hammer" in evolved_by_id
    assert evolved_by_id["robotwin_beat_block_hammer"]["task_key"] == "robotwin_beat_block_hammer"


def test_collect_video_metadata_reads_episode_artifacts(tmp_path):
    ep_dir = tmp_path / "episode_000"
    ep_dir.mkdir()
    video_path = ep_dir / "full_trajectory.mp4"
    video_path.write_bytes(b"fake mp4")
    (ep_dir / "episode.json").write_text(json.dumps({
        "task_key": "robotwin_beat_block_hammer",
        "task_description": "beat the block with the hammer",
        "success": 1.0,
        "global_step": 12,
    }))

    metas = collect_video_metadata(str(tmp_path))

    assert len(metas) == 1
    assert metas[0]["task_key"] == "robotwin_beat_block_hammer"
    assert metas[0]["task"] == "robotwin_beat_block_hammer"
    assert metas[0]["success"] is True
    assert metas[0]["task_description"] == "beat the block with the hammer"


def test_load_prepared_dir_uses_selection_task_key(tmp_path):
    task_dir = tmp_path / "robotwin_beat_block_hammer"
    task_dir.mkdir()
    video_path = task_dir / "episode_000__full_trajectory.mp4"
    video_path.write_bytes(b"fake mp4")
    (tmp_path / "selection_info.json").write_text(json.dumps({
        "tasks": [
            {
                "task_key": "robotwin_beat_block_hammer",
                "task_id": "robotwin_beat_block_hammer",
                "task_description": "beat the block with the hammer",
                "dir_name": "robotwin_beat_block_hammer",
                "videos": [
                    {
                        "fname": video_path.name,
                        "success": False,
                        "trial": 7,
                    }
                ],
            }
        ]
    }))

    videos_by_task = load_videos_from_prepared_dir(str(tmp_path))

    assert list(videos_by_task) == ["robotwin_beat_block_hammer"]
    meta = videos_by_task["robotwin_beat_block_hammer"][0]
    assert meta["task_key"] == "robotwin_beat_block_hammer"
    assert meta["task_description"] == "beat the block with the hammer"
    assert meta["success"] is False


def test_classic_prompt_uses_actual_dimension_keys():
    _, user_prompt = build_prompt(CLASSIC_RUBRIC["task"], CLASSIC_RUBRIC)

    assert "task_progress" in user_prompt
    assert "smoothness" in user_prompt
    assert "manipulation_quality" in user_prompt
    assert "safety" in user_prompt
    assert "Required JSON: {}" not in user_prompt


def test_classic_parser_rejects_wrong_keys_and_accepts_required_keys():
    wrong = '{"success": 1.0, "grasp": 1.0}'
    scores, _, err = parse_classic_response(wrong, CLASSIC_RUBRIC)
    assert scores is None
    assert "missing_key" in err

    valid = {
        "scores": {
            "task_progress": 1.0,
            "smoothness": 0.8,
            "manipulation_quality": 0.7,
            "safety": 1.0,
        }
    }
    scores, _, err = parse_classic_response(json.dumps(valid), CLASSIC_RUBRIC)
    assert err is None
    assert scores == valid["scores"]


def test_enabled_dimensions_filter_classic_prompt_parser_and_reward():
    rubric = json.loads(json.dumps(CLASSIC_RUBRIC))
    rubric["enabled_dimensions"] = ["task_progress", "safety"]

    assert score_keys_for_config(rubric) == ["task_progress", "safety"]
    _, user_prompt = build_prompt(rubric["task"], rubric)
    assert "task_progress" in user_prompt
    assert "safety" in user_prompt
    assert "smoothness" not in user_prompt
    assert "manipulation_quality" not in user_prompt

    raw = json.dumps({
        "scores": {
            "task_progress": 0.5,
            "safety": 1.0,
            "smoothness": 0.0,
        }
    })
    scores, _, err = parse_classic_response(raw, rubric)
    assert err is None
    assert scores == {"task_progress": 0.5, "safety": 1.0}
    assert fuse_reward(scores, success=0.0) == pytest.approx(0.4)


def test_dimension_enabled_false_filters_dimension():
    rubric = json.loads(json.dumps(CLASSIC_RUBRIC))
    rubric["dimensions"]["smoothness"]["enabled"] = False

    assert score_keys_for_config(rubric) == [
        "task_progress",
        "manipulation_quality",
        "safety",
    ]


def test_classic_reward_uses_classic_dimension_scores():
    scores = {
        "task_progress": 1.0,
        "smoothness": 1.0,
        "manipulation_quality": 1.0,
        "safety": 1.0,
    }

    assert fuse_reward(scores, success=1.0) == 1.0
    assert fuse_reward(scores, success=0.0) == 0.5


def test_enabled_dimensions_filter_evolved_prompt_parser_and_reward():
    rubric = json.loads(json.dumps(EVOLVED_RUBRIC))
    rubric["enabled_dimensions"] = ["subgoal_progress", "interaction_quality"]

    assert score_keys_for_config(rubric) == [
        "subgoal_progress",
        "interaction_quality",
    ]
    _, user_prompt = build_prompt(rubric["task"], rubric)
    assert "subgoal_progress" in user_prompt
    assert "interaction_quality" in user_prompt
    assert "environmental_constraints" not in user_prompt
    assert "motion_specification" not in user_prompt

    raw = json.dumps({
        "arm_summary": "The arm opens the drawer but misses the handle briefly.",
        "subgoal_progress": 1.0,
        "errors": {
            "interaction_quality": ["iq_1"],
            "environmental_constraints": ["ec_1"],
        },
    })
    scores, errors, explanations, arm_summary = parse_evolved_response(raw, rubric)
    assert arm_summary.startswith("The arm opens")
    assert explanations is None
    assert errors == {"interaction_quality": ["iq_1"]}
    assert scores == {"subgoal_progress": 1.0, "interaction_quality": 0.0}
    assert fuse_reward(scores, success=0.0) == pytest.approx(1.0 / 3.0)


def test_evolved_score_keys_use_canonical_order():
    assert score_keys_for_config(EVOLVED_RUBRIC) == [
        "subgoal_progress",
        "environmental_constraints",
        "motion_specification",
        "interaction_quality",
    ]


def test_evolved_prompt_uses_progress_first_and_anchor_language():
    _, user_prompt = build_prompt(EVOLVED_RUBRIC["task"], EVOLVED_RUBRIC)

    assert user_prompt.index("subgoal_progress") < user_prompt.index("environmental_constraints")
    assert '"0.67": "drawer partially open"' in user_prompt
    assert "numeric anchor" in user_prompt


def test_evolved_parser_accepts_only_progress_anchors():
    valid = {
        "arm_summary": "The arm pulls the drawer partway open.",
        "subgoal_progress": 0.67,
        "errors": {
            "environmental_constraints": ["ec_1"],
            "motion_specification": [],
            "interaction_quality": [],
        },
    }
    scores, errors, explanations, arm_summary = parse_evolved_response(
        json.dumps(valid), EVOLVED_RUBRIC
    )

    assert arm_summary == valid["arm_summary"]
    assert explanations is None
    assert errors["environmental_constraints"] == ["ec_1"]
    assert scores["subgoal_progress"] == 0.67
    assert scores["environmental_constraints"] == 0.0

    invalid = dict(valid)
    invalid["subgoal_progress"] = 0.5
    scores, errors, explanations, arm_summary = parse_evolved_response(
        json.dumps(invalid), EVOLVED_RUBRIC
    )
    assert scores is None
    assert errors is None
    assert explanations is None
    assert arm_summary is None


def test_error_point_scoring_fixed_deduct():
    errors = {
        "environmental_constraints": ["ec_1"],
        "motion_specification": ["ms_1", "unknown"],
        "interaction_quality": [],
    }

    scores = compute_quality_scores_from_errors(
        EVOLVED_RUBRIC,
        errors,
        scoring_config={"mode": "fixed_deduct", "deduct_per_error": 0.25},
    )

    assert scores == {
        "environmental_constraints": 0.75,
        "motion_specification": 0.75,
        "interaction_quality": 1.0,
    }


def test_error_point_scoring_even_split():
    rubric = json.loads(json.dumps(EVOLVED_RUBRIC))
    rubric["dimensions"]["environmental_constraints"]["points"].append(
        {"id": "ec_2", "description": "Moves an unrelated object."}
    )
    errors = {
        "environmental_constraints": ["ec_1"],
        "motion_specification": ["ms_1"],
        "interaction_quality": [],
    }

    scores = compute_quality_scores_from_errors(
        rubric,
        errors,
        scoring_config={"mode": "even_split"},
    )

    assert scores == {
        "environmental_constraints": 0.5,
        "motion_specification": 0.0,
        "interaction_quality": 1.0,
    }


def test_parse_evolved_response_uses_error_point_scoring_config():
    raw = json.dumps({
        "arm_summary": "The arm pulls the drawer partway open.",
        "subgoal_progress": 0.67,
        "errors": {
            "environmental_constraints": ["ec_1"],
            "motion_specification": [],
            "interaction_quality": [],
        },
    })

    scores, errors, _, _ = parse_evolved_response(
        raw,
        EVOLVED_RUBRIC,
        error_point_scoring={"mode": "fixed_deduct", "deduct_per_error": 0.25},
    )

    assert errors["environmental_constraints"] == ["ec_1"]
    assert scores["environmental_constraints"] == 0.75


@pytest.mark.parametrize(
    "scoring",
    [
        {"mode": "unknown"},
        {"mode": "fixed_deduct", "deduct_per_error": -0.1},
        {"mode": "fixed_deduct", "deduct_per_error": 1.1},
        {"mode": "fixed_deduct", "deduct_per_error": "x"},
    ],
)
def test_invalid_error_point_scoring_config_raises(scoring):
    with pytest.raises(ValueError):
        normalize_error_point_scoring(scoring)


def test_non_fixed_modes_ignore_deduct_per_error():
    assert normalize_error_point_scoring(
        {"mode": "even_split", "deduct_per_error": "unused"}
    )["deduct_per_error"] == 0.5
