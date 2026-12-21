"""Paper-contract regression tests; no simulator, GPU, or external API calls."""

import asyncio
import importlib.util
import json
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = load("paper_scorer", "rlinf/algorithms/rewards/rubrics/vlm_scorer.py")
evolving = load("paper_evolver", "rlinf/algorithms/rewards/rubrics/evolver.py")
diagnostics = load("paper_diagnostics", "rlinf/utils/behavior_diagnostics.py")
from vlm_eval import rubrics as offline
from vlm_eval.generate_evolved_rubrics import (
    _normalize_error_points,
    _normalize_progress_anchors,
)

DIMS = list(scoring.DEFAULT_EVOLVED_SCORE_WEIGHTS)
RUBRIC = {
    "task": "move the cup",
    "dimensions": {
        "subgoal_progress": {
            "anchors": {"0.0": "unmoved", "0.5": "grasped", "1.0": "placed"}
        },
        **{
            dim: {"points": [{"id": f"{prefix}_1", "description": f"old {dim}"}]}
            for dim, prefix in zip(DIMS[1:], ["ec", "ms", "iq"])
        },
    },
}


def scorer():
    return scoring.VLMScorer(api_base="http://unused", api_key="test", model="test")


@pytest.mark.parametrize("success", [0.0, 1.0])
@pytest.mark.parametrize("progress", [0.0, 0.5, 1.0])
def test_equation_one_online_offline_and_evolving(success, progress):
    scores = dict(zip(DIMS, [progress, 1.0, 0.0, 1.0]))
    expected = (success + progress + 2.0) / 5.0
    judge = scorer()
    ev = evolving.RubricsEvolver(OmegaConf.create({}), judge, RUBRIC)
    assert judge.fuse_reward(scores, success) == pytest.approx(expected)
    assert offline.fuse_reward(scores, success) == pytest.approx(expected)
    assert judge.fuse_reward(
        scores, success, ev.get_current_weights()
    ) == pytest.approx(expected)
    for _ in range(200):
        ev.update_stats([{"success": 1.0}])
    assert judge.fuse_reward(
        scores, success, ev.get_current_weights()
    ) == pytest.approx(expected)


def test_threshold_strict_nonempty_all_items_and_window():
    ev = evolving.RubricsEvolver(OmegaConf.create({}), scorer(), RUBRIC)
    assert not ev._find_candidates()
    assert ev.window_size == 100 and ev.evolution_interval == 1
    for _ in range(101):
        ev.update_stats(
            [
                {
                    "success": 0.0,
                    "triggered": {
                        "environmental_constraints": {"ec_1": False},
                        "motion_specification": {"ms_1": False},
                        "interaction_quality": {"iq_1": False},
                    },
                }
            ]
        )
    assert len(ev._find_candidates()) == 3
    buf = ev._trigger_buf["environmental_constraints"]["ec_1"]
    assert len(buf) == 100
    buf[-1] = True
    assert len(ev._find_candidates()) == 3  # .01 is below .02
    buf[-2] = True
    assert len(ev._find_candidates()) == 2  # .02 is not below .02
    restored = evolving.RubricsEvolver(OmegaConf.create({}), scorer(), RUBRIC)
    restored.load_state_dict(ev.state_dict())
    assert (
        restored.state_dict()["trigger_buffers"] == ev.state_dict()["trigger_buffers"]
    )


def test_multi_pair_generation_for_every_item_and_high_score_success(tmp_path):
    judge = scorer()
    judge.generate_replacement_point = AsyncMock(
        return_value={"description": "new error"}
    )
    judge.select_replacement_point = AsyncMock(
        return_value={"description": "new error"}
    )
    ev = evolving.RubricsEvolver(
        OmegaConf.create({"snapshot_dir": str(tmp_path)}), judge, RUBRIC
    )
    for reward in [0.2, 0.9]:
        ev.update_stats(
            [{"success": 1.0, "rubric_reward": reward, "key_frames": [reward]}]
        )
    for index in range(2):
        ev.update_stats(
            [
                {
                    "success": 0.0,
                    "key_frames": [index],
                    "triggered": {
                        "environmental_constraints": {"ec_1": False},
                        "motion_specification": {"ms_1": False},
                        "interaction_quality": {"iq_1": False},
                    },
                }
            ]
        )

    async def run():
        assert await ev.maybe_evolve(0)
        await ev.get_current_rubric_config()

    asyncio.run(run())
    assert judge.generate_replacement_point.await_count == 6
    assert judge.select_replacement_point.await_count == 3
    assert judge.generate_replacement_point.await_args_list[0].kwargs[
        "succ_frames"
    ] == [0.9]
    assert len(ev._last_replaced) == 3  # more items than distinct video pairs
    assert all(
        not buf for points in ev._trigger_buf.values() for buf in points.values()
    )


def test_aggregate_support_uses_distinct_pairs_and_no_rescoring():
    judge = scorer()
    choice = {"description": "oscillation", "support_count": 2,
              "supporting_pair_ids": ["pair_1", "pair_3"]}
    judge._call_evolved_openai = AsyncMock(return_value=(json.dumps(choice), ""))
    judge.score_async_evolved = AsyncMock()
    proposals = [{"pair_id": f"pair_{i}", "description": text}
                 for i, text in enumerate(["oscillation", "detour", "oscillation"], 1)]
    point = asyncio.run(judge.select_replacement_point(
        "move cup", "motion_specification", [{"description": "old"}], proposals))
    assert point == choice
    judge.score_async_evolved.assert_not_called()
    assert judge._call_evolved_openai.await_count == 1
    assert judge._call_evolved_openai.await_args.args[0] == []


@pytest.mark.parametrize("support", [["pair_1", "pair_1"], ["pair_1", "invented"], ["pair_1"]])
def test_reject_invalid_aggregate_support(support):
    judge = scorer()
    judge.max_retries = 0
    value = {"description": "detour", "support_count": 2, "supporting_pair_ids": support}
    judge._call_evolved_openai = AsyncMock(return_value=(json.dumps(value), ""))
    assert asyncio.run(judge.select_replacement_point(
        "move cup", "motion_specification", [],
        [{"pair_id": "pair_1", "description": "detour"}])) is None


def test_initialization_limits_and_spacing():
    points = {
        dim: [{"description": "same"}, {"description": "same"}]
        + [{"description": str(i)} for i in range(8)]
        for dim in DIMS[1:]
    }
    assert all(len(v) == 5 for v in _normalize_error_points(points).values())
    assert all(len(v) == 2 for v in _normalize_error_points(points, 2).values())
    normalized = _normalize_progress_anchors(
        {"anchors": {"0": "none", "0.1": "grasp", "0.8": "move", "1": "done"}}
    )
    assert list(normalized["anchors"]) == ["0.0", "0.33", "0.67", "1.0"]
    assert _normalize_progress_anchors({"anchors": {"0": "none", "1": "done"}}) is None


def test_progress_and_jitter_are_diagnostic_not_reward():
    t = np.arange(5, dtype=float)
    gripper = np.stack([t * t, t * 0, t * 0], axis=1)
    target = 3 * gripper
    result = diagnostics.compute_object_metrics(
        {
            "target_positions": target,
            "gripper_positions": gripper,
            "goal_positions": [50, 0, 0],
        }
    )
    assert result["object_target_progress_mean"] == pytest.approx(48)
    assert result["interaction_jitter_amplification"] == pytest.approx(3)
    result = diagnostics.compute_object_metrics(
        {"target_positions": np.zeros((5, 3)), "gripper_positions": gripper}
    )
    assert result["interaction_jitter_amplification"] == 0
    result = diagnostics.compute_object_metrics(
        {"target_positions": target, "gripper_positions": np.zeros((5, 3))}
    )
    assert np.isnan(result["interaction_jitter_amplification"])
    assert "interaction_jitter_amplification" not in DIMS


PAPER_CONFIGS = [
    f"libero_{s}_ppo_openpi_rubrics_evolving_full"
    for s in ["spatial", "object", "goal", "10"]
] + [
    f"robotwin_{t}_grpo_openvlaoft_rubrics_evolving"
    for t in ["place_container_plate", "move_can_pot", "place_empty_cup"]
] + ["metaworld_50_ppo_openpi_pi05_rubrics"]


@pytest.mark.parametrize("name", PAPER_CONFIGS)
def test_paper_config_contract(name, monkeypatch):
    from hydra import compose, initialize_config_dir

    monkeypatch.setenv("REPO_PATH", str(ROOT.parents[1]))
    monkeypatch.setenv("EMBODIED_PATH", str(ROOT / "examples/embodiment"))
    with initialize_config_dir(version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")):
        cfg = compose(config_name=name)
    r = cfg.rubrics
    assert "environmental_constraints_source" not in r
    assert r.vlm_model == "qwen3.7-plus"
    assert r.error_point_scoring.mode == "zero_on_any"
    assert r.evolving.weighting_mode == "equal"
    assert r.evolving.window_size == 100
    assert r.evolving.mastered_threshold == 0.02
    assert r.evolving.evolution_interval == 1
    assert r.evolving.replace_per_evolution is None
    assert not r.evolving.fill_missing_points
    capture = cfg.env.train.video_cfg.rubrics_capture
    if name.startswith("libero"):
        assert (capture.camera_width, capture.camera_height) == (512, 512)
        assert capture.capture_timing == "step" and capture.frame_stride == 1
        assert capture.max_episode_frames >= cfg.env.train.max_episode_steps
        assert r.frame_fraction == 0.25
    elif name.startswith("metaworld"):
        assert (capture.camera_width, capture.camera_height) == (480, 480)
        assert len(r.required_task_keys) == 50
        assert cfg.env.eval.max_episode_steps == 200
    else:
        assert (capture.camera_width, capture.camera_height) == (640, 480)
    if not name.startswith("metaworld"):
        assert capture.native_resolution_required


def test_macro_average_outcome_split_and_missing_coverage():
    summary = load("paper_summary", "../../scripts/summarize_paper_diagnostics.py")
    good = {
        "success": 1,
        "episode_length": 10,
        "collision_count": 2,
        "behavior_metrics": {
            "object_target_progress_mean": 0.2,
            "interaction_jitter_amplification": 0.5,
        },
    }
    failed = {
        "success": 0,
        "episode_length": 30,
        "collision_count": 4,
        "behavior_metrics": {},
    }
    result = summary.aggregate({"a": [good, failed], "b": [good]})
    assert result["macro_average"]["all"]["SR"] == 0.75
    assert result["macro_average"]["successful"]["Steps"] == 10
    assert result["groups"]["a"]["all"]["coverage"]["Jit."] == 1
    assert (
        summary.aggregate({"a": [good], "b": [failed]})["macro_average"]["all"]["Jit."]
        is None
    )


def test_config_redaction_does_not_mutate_live_secrets():
    redaction = load("paper_redaction", "rlinf/utils/config_logging.py")
    cfg = {
        "rubrics": {
            "vlm_api_key": "example-credential",
            "vlm_api_keys": ["one", "two"],
            "max_tokens": 1024,
        }
    }
    redacted = redaction.redact_config(cfg)
    assert redacted["rubrics"]["vlm_api_key"] == "<redacted>"
    assert redacted["rubrics"]["vlm_api_keys"] == "<redacted>"
    assert redacted["rubrics"]["max_tokens"] == 1024
    assert cfg["rubrics"]["vlm_api_key"] == "example-credential"


def test_semantic_filter_failure_does_not_replace():
    judge = scorer()
    judge._call_evolved_openai = AsyncMock(return_value=("{}", ""))
    judge.score_async_evolved = AsyncMock()
    result = asyncio.run(
        judge.select_replacement_point(
            "task", DIMS[1], [], [{"description": "new", "pair_id": "pair_1"}]
        )
    )
    assert result is None
    judge.score_async_evolved.assert_not_called()


@pytest.mark.parametrize("name", PAPER_CONFIGS)
def test_paper_configs_compose_and_cover_required_tasks(name, monkeypatch, tmp_path):
    from hydra import compose, initialize_config_dir

    for key, value in {
        "REPO_PATH": str(ROOT.parents[1]),
        "EMBODIED_PATH": str(ROOT / "examples/embodiment"),
        "MODEL_PATH": "/tmp/example-model",
        "VLM_API_KEY": "test",
    }.items():
        monkeypatch.setenv(key, value)
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name=name)
        OmegaConf.resolve(cfg)
    keys = list(cfg.rubrics.required_task_keys)
    if name.startswith("libero"):
        suite = name.split("_ppo")[0]
        assert set(keys) == {f"{suite}_task_{i}" for i in range(10)}
    elif name.startswith("robotwin"):
        assert keys == [name.split("_grpo")[0]]
    else:
        tasks = json.loads((ROOT / "rlinf/envs/metaworld/metaworld_config.json").read_text())
        assert set(keys) == {"metaworld_" + task.replace("-", "_")
                             for task in tasks["TASK_DESCRIPTIONS"]}
    judge = scorer()
    for key in keys:
        (tmp_path / f"{key}_evolved.json").write_text(json.dumps(dict(RUBRIC, task_key=key)))
    judge.load_rubric_configs(str(tmp_path))
    for key in keys:
        assert judge.get_rubric_config(task_key=key)["task_key"] == key


def test_missing_quality_dimension_is_not_silently_perfect():
    response = {
        "arm_summary": "The robot moved.",
        "subgoal_progress": 0.5,
        "errors": {dim: [] for dim in DIMS[1:]},
    }
    judge = scorer()
    assert judge._parse_evolved_response(json.dumps(response), RUBRIC)[0] is not None
    del response["errors"][DIMS[-1]]
    assert judge._parse_evolved_response(json.dumps(response), RUBRIC) == (None, None)


@pytest.mark.parametrize("path", sorted((ROOT / "examples/embodiment/config").glob("*rubrics*.yaml")), ids=lambda p: p.stem)
def test_all_released_rubrics_configs_compose(path, monkeypatch):
    from hydra import compose, initialize_config_dir
    for key, value in {"REPO_PATH": str(ROOT.parents[1]), "EMBODIED_PATH": str(ROOT / "examples/embodiment"),
                       "MODEL_PATH": "/tmp/example-model", "VLM_API_KEY": "test", "VLM_API_BASE": "http://unused",
                       "ROBOTWIN_ASSETS_PATH": "/tmp/assets"}.items():
        monkeypatch.setenv(key, value)
    with initialize_config_dir(version_base="1.1", config_dir=str(path.parent)):
        cfg = compose(config_name=path.stem)
        OmegaConf.resolve(cfg)
    assert cfg.algorithm.use_rubrics_reward
    assert "environmental_constraints_source" not in cfg.rubrics


def test_paper_and_privileged_experiment_entries_are_distributed():
    root = ROOT / "examples/embodiment/config"
    assert len(list(root.glob("*rubrics*.yaml"))) == 17
    assert {p.stem for p in root.glob("*.yaml") if "rubrics" not in p.stem} == {
        "libero_goal_ppo_openpi_privileged" + suffix
        for suffix in ("", "_distance", "_collision", "_step")
    }
    assert not [p for p in (ROOT / "examples").rglob("*.yaml") if not p.is_relative_to(root)]


@pytest.mark.parametrize("mode,primary,quality", [
    ("equal", 0.2, 0.2),
    ("success_progress", 0.30, 0.40 / 3),
    ("quality", 0.125, 0.25),
])
def test_s7_fusion(mode, primary, quality):
    judge = scorer()
    tracker = evolving.RubricsEvolver(OmegaConf.create({"weighting_mode": mode}), judge, RUBRIC)
    for i in range(5):
        scores = {key: float(i == j) for j, key in enumerate(DIMS, 1)}
        reward = judge.fuse_reward(scores, float(i == 0), weights=tracker.get_current_weights())
        assert reward == pytest.approx(primary if i < 2 else quality)


def test_s8_even_split_deduplicates_item_ids():
    judge = scorer()
    judge.error_point_scoring = {"mode": "even_split"}
    task = json.loads(json.dumps(RUBRIC))
    task["dimensions"][DIMS[1]]["points"].append({"id": "ec_2", "description": "second"})
    raw = {"arm_summary": "The arm moved.", "subgoal_progress": 0.5,
           "errors": {DIMS[1]: ["ec_1", "ec_1", "unknown"], DIMS[2]: [], DIMS[3]: []}}
    scores, _ = judge._parse_evolved_response(json.dumps(raw), task)
    assert scores[DIMS[1]] == 0.5


def test_h8_direct_scores_use_different_training_and_evaluation_means():
    judge = scorer()
    values = dict(zip(offline.DIRECT_SCORE_DIMENSIONS, (0, 0.33, 0.67, 1)))
    judge._call_evolved_openai = AsyncMock(return_value=(json.dumps(values), ""))
    scores, triggers = asyncio.run(judge.score_async_evolved([1], "move cup", {}, direct=True))
    assert triggers is None
    assert offline.direct_score_mean(scores) == 0.5
    assert offline.direct_vlm_reward(1, scores) == 0.6
    assert judge._call_evolved_openai.await_args.args[1] == offline.PROMPTS["direct_score"]["system"]
    with pytest.raises(ValueError):
        offline.direct_score_mean({**scores, "safety": 0.5})


def test_h6_numeric_anchor_is_required():
    raw = json.dumps({"arm_summary": "The arm moved.", "subgoal_progress": "0.5",
                      "errors": {d: [] for d in DIMS[1:]}})
    assert scorer()._parse_evolved_response(raw, RUBRIC) == (None, None)
    assert offline.parse_evolved_response(raw, RUBRIC)[0] is None


def test_c1_reward_processor_without_rubric_files():
    from rlinf.algorithms.rewards.rubrics import RubricsRewardProcessor

    cfg = OmegaConf.create({
        "env": {"train": {"task_suite_name": "libero_goal"}},
        "runner": {"logger": {"log_path": "logs"}},
        "rubrics": {"direct_vlm": True, "required_task_keys": ["task_without_files"],
                    "evolving": {"enabled": False}},
    })
    judge = scorer()
    judge.max_retries = 0
    values = dict(zip(offline.DIRECT_SCORE_DIMENSIONS, (0, 0.33, 0.67, 1)))
    judge._call_evolved_openai = AsyncMock(return_value=(json.dumps(values), ""))
    processor = RubricsRewardProcessor(cfg, judge)
    episode = {"task_description": "move cup", "success": 1.0, "key_frames": [1]}
    result = asyncio.run(processor._score_one_episode(episode))
    assert result[:2] == (0.6, False)
    assert not processor.evolvers
    judge._call_evolved_openai = AsyncMock(return_value=("{}", ""))
    result = asyncio.run(processor._score_one_episode(episode))
    assert result[:2] == (1.0, True) and result[4]
