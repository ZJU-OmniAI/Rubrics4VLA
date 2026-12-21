"""
Unit tests for the current evolving rubrics framework.
Run with: python -m pytest tests/test_rubrics_evolving.py -v
"""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

_ROOT = Path(__file__).parent.parent
_RUBRICS = _ROOT / "rlinf" / "algorithms" / "rewards" / "rubrics"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_vlm_scorer_mod = _load_module(
    "rlinf.algorithms.rewards.rubrics.vlm_scorer",
    _RUBRICS / "vlm_scorer.py",
)
_evolver_mod = _load_module(
    "rlinf.algorithms.rewards.rubrics.evolver",
    _RUBRICS / "evolver.py",
)
sys.modules.setdefault("rlinf", types.ModuleType("rlinf"))
sys.modules.setdefault("rlinf.algorithms", types.ModuleType("rlinf.algorithms"))
sys.modules.setdefault("rlinf.algorithms.rewards", types.ModuleType("rlinf.algorithms.rewards"))
sys.modules.setdefault("rlinf.algorithms.rewards.rubrics", types.ModuleType("rlinf.algorithms.rewards.rubrics"))
sys.modules["rlinf"].__path__ = [str(_ROOT / "rlinf")]
sys.modules["rlinf.algorithms"].__path__ = [str(_ROOT / "rlinf" / "algorithms")]
sys.modules["rlinf.algorithms.rewards"].__path__ = [str(_ROOT / "rlinf" / "algorithms" / "rewards")]
sys.modules["rlinf.algorithms.rewards.rubrics"].__path__ = [str(_RUBRICS)]
sys.modules["rlinf.algorithms.rewards.rubrics"].VLMScorer = _vlm_scorer_mod.VLMScorer
sys.modules["rlinf.algorithms.rewards.rubrics"].RubricsEvolver = _evolver_mod.RubricsEvolver
_processor_mod = _load_module(
    "rlinf.algorithms.rewards.rubrics.processor",
    _RUBRICS / "processor.py",
)

VLMScorer = _vlm_scorer_mod.VLMScorer
RubricsEvolver = _evolver_mod.RubricsEvolver
RubricsRewardProcessor = _processor_mod.RubricsRewardProcessor


EVOLVED_RUBRIC = {
    "task": "put the cream cheese in the bowl",
    "task_id": 6,
    "objects": [
        {"name": "cream cheese", "type": "manipulable", "visual_description": "small blue rectangular box"},
        {"name": "bowl", "type": "manipulable", "visual_description": "small metallic dish"},
    ],
    "dimensions": {
        "subgoal_progress": {
            "description": "Measures task completion progress.",
            "anchors": {
                "0.0": "No meaningful progress.",
                "0.33": "The cream cheese is grasped.",
                "0.67": "The cream cheese is moved to the bowl.",
                "1.0": "The cream cheese is placed in the bowl.",
            },
        },
        "environmental_constraints": {
            "points": [
                {"id": "ec_1", "description": "The robot collides with the bowl."},
                {"id": "ec_2", "description": "The robot moves unrelated objects."},
            ]
        },
        "motion_specification": {
            "points": [
                {"id": "ms_1", "description": "The robot makes an unnecessary detour."},
            ]
        },
        "interaction_quality": {
            "points": [
                {"id": "iq_1", "description": "The robot lifts an empty gripper."},
            ]
        },
    },
}

CLASSIC_RUBRIC = {
    "task": "pick up the mug",
    "task_id": 1,
    "dimensions": {
        "task_progress": {
            "scale": [0, 1],
            "description": "How much of the task was completed",
            "anchors": {"0.0": "nothing done", "1.0": "fully done"},
        },
        "smoothness": {
            "scale": [0, 1],
            "description": "Motion quality",
            "anchors": {"0.0": "very jerky", "1.0": "smooth"},
        },
        "manipulation_quality": {
            "scale": [0, 1],
            "description": "Grasp quality",
            "anchors": {"0.0": "dropped", "1.0": "perfect grasp"},
        },
        "safety": {
            "scale": [0, 1],
            "description": "Safety",
            "anchors": {"0.0": "collision", "1.0": "no collision"},
        },
    },
}


class TestVLMScorerStatic:
    def _make_scorer(self, error_point_scoring=None):
        return VLMScorer(
            api_base="http://localhost:8000/v1",
            api_key="EMPTY",
            model="test-model",
            error_point_scoring=error_point_scoring,
        )

    def test_is_evolved_format_true(self):
        assert VLMScorer.is_evolved_format(EVOLVED_RUBRIC) is True

    def test_is_evolved_format_false(self):
        assert VLMScorer.is_evolved_format(CLASSIC_RUBRIC) is False

    def test_compute_quality_scores_from_errors(self):
        scorer = self._make_scorer()
        scores = scorer._compute_quality_scores_from_errors(
            EVOLVED_RUBRIC,
            {"environmental_constraints": [], "motion_specification": ["ms_1"], "interaction_quality": ["iq_1", "iq_2"]}
        )
        assert scores == {
            "environmental_constraints": 1.0,
            "motion_specification": 0.0,
            "interaction_quality": 0.0,
        }

    def test_compute_quality_scores_fixed_deduct(self):
        scorer = self._make_scorer(
            {"mode": "fixed_deduct", "deduct_per_error": 0.25}
        )
        scores = scorer._compute_quality_scores_from_errors(
            EVOLVED_RUBRIC,
            {
                "environmental_constraints": ["ec_1", "ec_2"],
                "motion_specification": ["ms_1"],
                "interaction_quality": ["iq_1", "unknown"],
            },
        )
        assert scores == {
            "environmental_constraints": 0.5,
            "motion_specification": 0.75,
            "interaction_quality": 0.75,
        }

    def test_compute_quality_scores_even_split(self):
        scorer = self._make_scorer({"mode": "even_split"})
        scores = scorer._compute_quality_scores_from_errors(
            EVOLVED_RUBRIC,
            {
                "environmental_constraints": ["ec_1"],
                "motion_specification": ["ms_1"],
                "interaction_quality": [],
            },
        )
        assert scores == {
            "environmental_constraints": 0.5,
            "motion_specification": 0.0,
            "interaction_quality": 1.0,
        }

    @pytest.mark.parametrize(
        "scoring",
        [
            {"mode": "unknown"},
            {"mode": "fixed_deduct", "deduct_per_error": -0.1},
            {"mode": "fixed_deduct", "deduct_per_error": 1.1},
            {"mode": "fixed_deduct", "deduct_per_error": "x"},
        ],
    )
    def test_invalid_error_point_scoring_raises(self, scoring):
        with pytest.raises(ValueError):
            self._make_scorer(scoring)

    def test_parse_evolved_response_ok(self):
        scorer = self._make_scorer()
        raw = (
            '{"arm_summary": "The robotic arm fails to grasp the blue block and lifts an empty gripper.", '
            '"subgoal_progress": 0.33, '
            '"errors": {"environmental_constraints": ["ec_2"], "motion_specification": ["ms_1"], "interaction_quality": []}}'
        )
        scores, triggered = scorer._parse_evolved_response(raw, EVOLVED_RUBRIC)
        assert scores == {
            "subgoal_progress": 0.33,
            "environmental_constraints": 0.0,
            "motion_specification": 0.0,
            "interaction_quality": 1.0,
        }
        assert triggered == {
            "subgoal_progress": {},
            "environmental_constraints": {"ec_1": False, "ec_2": True},
            "motion_specification": {"ms_1": True},
            "interaction_quality": {"iq_1": False},
        }

    def test_parse_evolved_response_missing_errors(self):
        scorer = self._make_scorer()
        raw = '{"arm_summary": "The robotic arm moves.", "subgoal_progress": 0.67}'
        scores, triggered = scorer._parse_evolved_response(raw, EVOLVED_RUBRIC)
        assert scores is None
        assert triggered is None

    def test_build_prompt_evolved_structure(self):
        scorer = self._make_scorer()
        sys_p, usr_p = scorer.build_prompt_evolved(EVOLVED_RUBRIC["task"], EVOLVED_RUBRIC)
        assert "arm_summary" in sys_p
        assert "errors" in usr_p
        assert "small blue rectangular box" in usr_p
        assert "subgoal_progress" in usr_p
        assert "ec_1" in usr_p
        assert "Example format" in usr_p

    def test_build_prompt_evolved_describes_scoring_mode(self):
        scorer = self._make_scorer(
            {"mode": "fixed_deduct", "deduct_per_error": 0.25}
        )
        sys_p, usr_p = scorer.build_prompt_evolved(EVOLVED_RUBRIC["task"], EVOLVED_RUBRIC)
        assert "deducts 0.25" in sys_p
        assert "deducts 0.25" in usr_p

    def test_enabled_dimensions_filter_evolved_prompt_and_parse(self):
        scorer = self._make_scorer()
        rubric = json.loads(json.dumps(EVOLVED_RUBRIC))
        rubric["enabled_dimensions"] = ["subgoal_progress", "interaction_quality"]

        sys_p, usr_p = scorer.build_prompt_evolved(rubric["task"], rubric)
        assert "subgoal_progress" in usr_p
        assert "interaction_quality" in usr_p
        assert "environmental_constraints" not in usr_p
        assert "motion_specification" not in usr_p
        assert "interaction_quality" in sys_p
        assert "environmental_constraints" not in sys_p

        raw = (
            '{"arm_summary": "The robotic arm reaches the bowl and lifts an empty gripper.", '
            '"subgoal_progress": 0.67, '
            '"errors": {"interaction_quality": ["iq_1"], "environmental_constraints": ["ec_1"]}}'
        )
        scores, triggered = scorer._parse_evolved_response(raw, rubric)
        assert scores == {
            "subgoal_progress": 0.67,
            "interaction_quality": 0.0,
        }
        assert triggered == {
            "subgoal_progress": {},
            "interaction_quality": {"iq_1": True},
        }


class TestRubricsEvolver:
    def _make_evolver(self, extra_cfg=None):
        from omegaconf import OmegaConf

        cfg_dict = {
            "window_size": 10,
            "hysteresis": 5,
            "phase_thresholds": [0.3, 0.7],
            "evolution_interval": 20,
            "mastered_threshold": 0.05,
            "min_fail_episodes": 3,
            "replace_per_evolution": 1,
            "snapshot_dir": "/tmp/test_rubrics_snapshots",
        }
        if extra_cfg:
            cfg_dict.update(extra_cfg)
        cfg = OmegaConf.create(cfg_dict)
        scorer = MagicMock()
        return RubricsEvolver(cfg, scorer, EVOLVED_RUBRIC)

    def test_rubric_config_deep_copied(self):
        ev = self._make_evolver()
        ev._rubric_config["dimensions"]["environmental_constraints"]["points"][0]["description"] = "changed"
        assert EVOLVED_RUBRIC["dimensions"]["environmental_constraints"]["points"][0]["description"] == "The robot collides with the bowl."

    def test_rebuild_trigger_buf(self):
        ev = self._make_evolver()
        assert "ec_1" in ev._trigger_buf["environmental_constraints"]
        assert "ec_2" in ev._trigger_buf["environmental_constraints"]
        assert "ms_1" in ev._trigger_buf["motion_specification"]
        assert "iq_1" in ev._trigger_buf["interaction_quality"]
        assert "subgoal_progress" not in ev._trigger_buf

    def test_disabled_deductive_dimensions_are_not_tracked(self):
        from omegaconf import OmegaConf

        rubric = json.loads(json.dumps(EVOLVED_RUBRIC))
        rubric["enabled_dimensions"] = ["subgoal_progress", "interaction_quality"]
        cfg = OmegaConf.create({
            "window_size": 10,
            "hysteresis": 5,
            "phase_thresholds": [0.3, 0.7],
            "evolution_interval": 20,
            "mastered_threshold": 0.05,
            "min_fail_episodes": 3,
            "replace_per_evolution": 1,
            "snapshot_dir": "/tmp/test_rubrics_snapshots",
        })
        ev = RubricsEvolver(cfg, MagicMock(), rubric)

        assert set(ev._trigger_buf) == {"interaction_quality"}
        ev.update_stats([
            {
                "success": 0.0,
                "triggered": {
                    "environmental_constraints": {"ec_1": True},
                    "interaction_quality": {"iq_1": True},
                },
            }
        ])
        assert list(ev._trigger_buf["interaction_quality"]["iq_1"]) == [True]

    def test_update_stats_trigger_buf(self):
        ev = self._make_evolver()
        ep = {
            "success": 1.0,
            "triggered": {
                "environmental_constraints": {"ec_1": True, "ec_2": False},
                "motion_specification": {"ms_1": False},
                "interaction_quality": {"iq_1": False},
            },
        }
        ev.update_stats([ep])
        assert list(ev._trigger_buf["environmental_constraints"]["ec_1"]) == [True]
        assert list(ev._trigger_buf["environmental_constraints"]["ec_2"]) == [False]

    def test_find_candidates_mastered(self):
        ev = self._make_evolver()
        for dim, pid_map in ev._trigger_buf.items():
            for pid in pid_map:
                for _ in range(10):
                    pid_map[pid].append(False)
        candidates = ev._find_candidates()
        assert len(candidates) == 1
        assert candidates[0]["trigger_rate"] == 0.0

    def test_save_snapshot_writes_config_and_log_dirs(self, tmp_path):
        config_dir = tmp_path / "config_snapshots"
        log_dir = tmp_path / "log_snapshots"
        ev = self._make_evolver({
            "snapshot_dir": str(config_dir),
            "log_snapshot_dir": str(log_dir),
        })

        ev._save_snapshot(global_step=12)

        filename = "task_6_step000012.json"
        assert (config_dir / filename).exists()
        assert (log_dir / filename).exists()


class TestRubricsRewardProcessor:
    def _make_processor(self, evolving_enabled=False):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "evolving": {"enabled": evolving_enabled},
            },
            "runner": {"logger": {"log_path": "/tmp/test_logs"}},
        })
        scorer = MagicMock()
        scorer.rubric_configs = {}
        with patch.object(RubricsRewardProcessor, "_get_task_suite", return_value=None):
            return RubricsRewardProcessor(cfg, scorer)

    def test_no_evolvers_when_disabled(self):
        proc = self._make_processor(evolving_enabled=False)
        assert proc.evolvers == {}

    def test_evolvers_created_for_evolved_format_configs(self):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "evolving": {
                    "enabled": True,
                    "window_size": 10,
                    "hysteresis": 5,
                    "phase_thresholds": [0.3, 0.7],
                    "evolution_interval": 20,
                    "mastered_threshold": 0.05,
                    "min_fail_episodes": 3,
                    "replace_per_evolution": 1,
                    "snapshot_dir": "/tmp/test_snapshots",
                },
            },
            "runner": {"logger": {"log_path": "/tmp/test_logs"}},
        })
        scorer = MagicMock()
        scorer.rubric_configs = {
            EVOLVED_RUBRIC["task"]: EVOLVED_RUBRIC,
            CLASSIC_RUBRIC["task"]: CLASSIC_RUBRIC,
        }
        with patch.object(RubricsRewardProcessor, "_get_task_suite", return_value=None):
            proc = RubricsRewardProcessor(cfg, scorer)
        assert EVOLVED_RUBRIC["task"] in proc.evolvers
        assert CLASSIC_RUBRIC["task"] not in proc.evolvers

    def test_libero_episode_lookup_uses_suite_task_id_key(self):
        proc = self._make_processor(evolving_enabled=False)
        ep = {
            "task_id": 6,
            "task_description": EVOLVED_RUBRIC["task"],
            "task_key": None,
        }

        assert proc._episode_lookup_key(ep) == "libero_goal_task_6"

    def test_explicit_task_key_takes_precedence_and_is_canonicalized(self):
        proc = self._make_processor(evolving_enabled=False)
        ep = {
            "task_id": 6,
            "task_description": EVOLVED_RUBRIC["task"],
            "task_key": "robotwin-beat-block-hammer",
        }

        assert proc._episode_lookup_key(ep) == "robotwin_beat_block_hammer"

    def test_legacy_episode_lookup_falls_back_to_description(self):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "calvin_d"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "evolving": {"enabled": False},
            },
            "runner": {"logger": {"log_path": "/tmp/test_logs"}},
        })
        scorer = MagicMock()
        scorer.rubric_configs = {}
        proc = RubricsRewardProcessor(cfg, scorer)

        ep = {"task_id": 6, "task_description": "legacy task", "task_key": None}
        assert proc._episode_lookup_key(ep) == "legacy task"

    def test_libero_evolver_key_matches_episode_lookup_without_task_key(self):
        from omegaconf import OmegaConf

        rubric = json.loads(json.dumps(EVOLVED_RUBRIC))
        rubric["task_key"] = "libero_goal_task_6"
        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "evolving": {
                    "enabled": True,
                    "window_size": 10,
                    "hysteresis": 5,
                    "phase_thresholds": [0.3, 0.7],
                    "evolution_interval": 20,
                    "mastered_threshold": 0.05,
                    "min_fail_episodes": 3,
                    "replace_per_evolution": 1,
                    "snapshot_dir": "/tmp/test_snapshots",
                },
            },
            "runner": {"logger": {"log_path": "/tmp/test_logs"}},
        })
        scorer = MagicMock()
        scorer.rubric_configs = {rubric["task"]: rubric}
        with patch.object(RubricsRewardProcessor, "_get_task_suite", return_value=None):
            proc = RubricsRewardProcessor(cfg, scorer)

        ep = {
            "task_id": 6,
            "task_description": rubric["task"],
            "task_key": None,
        }
        lookup_key = proc._episode_lookup_key(ep)
        assert lookup_key == "libero_goal_task_6"
        assert lookup_key in proc.evolvers

    def test_loaded_libero_rubric_filename_key_matches_episode_lookup(self, tmp_path):
        from omegaconf import OmegaConf

        source = tmp_path / "libero_goal_task_6_evolved.json"
        source.write_text(json.dumps(EVOLVED_RUBRIC))

        scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
        scorer.load_rubric_configs(str(tmp_path))

        rubric = scorer.rubric_configs["put the cream cheese in the bowl"]
        assert rubric["task_key"] == "libero_goal_task_6"

        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "evolving": {
                    "enabled": True,
                    "window_size": 10,
                    "hysteresis": 5,
                    "phase_thresholds": [0.3, 0.7],
                    "evolution_interval": 20,
                    "mastered_threshold": 0.05,
                    "min_fail_episodes": 3,
                    "replace_per_evolution": 1,
                    "snapshot_dir": str(tmp_path / "snapshots"),
                },
            },
            "runner": {"logger": {"log_path": str(tmp_path)}},
        })
        with patch.object(RubricsRewardProcessor, "_get_task_suite", return_value=None):
            proc = RubricsRewardProcessor(cfg, scorer)

        ep = {
            "task_id": 6,
            "task_description": "put the cream cheese in the bowl",
            "task_key": None,
        }
        lookup_key = proc._episode_lookup_key(ep)
        assert lookup_key == "libero_goal_task_6"
        assert lookup_key in proc.evolvers

        evolver = proc.evolvers[lookup_key]
        assert evolver.get_current_weights() is not None

    def test_libero_episode_stats_group_updates_matching_evolver(self):
        from omegaconf import OmegaConf

        rubric = json.loads(json.dumps(EVOLVED_RUBRIC))
        rubric["task_key"] = "libero_goal_task_6"
        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "evolving": {
                    "enabled": True,
                    "window_size": 10,
                    "hysteresis": 5,
                    "phase_thresholds": [0.3, 0.7],
                    "evolution_interval": 20,
                    "mastered_threshold": 0.05,
                    "min_fail_episodes": 3,
                    "replace_per_evolution": 1,
                    "snapshot_dir": "/tmp/test_snapshots",
                },
            },
            "runner": {"logger": {"log_path": "/tmp/test_logs"}},
        })
        scorer = MagicMock()
        scorer.rubric_configs = {rubric["task"]: rubric}
        with patch.object(RubricsRewardProcessor, "_get_task_suite", return_value=None):
            proc = RubricsRewardProcessor(cfg, scorer)

        ep = {
            "task_id": 6,
            "task_description": rubric["task"],
            "task_key": None,
            "success": 1.0,
            "triggered": {
                "environmental_constraints": {"ec_1": False, "ec_2": True},
                "motion_specification": {"ms_1": False},
                "interaction_quality": {"iq_1": False},
            },
        }
        lookup_key = proc._episode_lookup_key(ep)
        proc.evolvers[lookup_key].update_stats([ep])

        metrics = proc.evolvers[lookup_key].get_metrics()
        assert metrics["rubrics/success_rate_ema"] == 1.0
        assert metrics["rubrics/trigger_rate/environmental_constraints/ec_2"] == 1.0

    def test_sync_evolver_states_emits_per_task_metrics(self):
        class FakeEvolver:
            def __init__(self, metrics):
                self.metrics = metrics

            async def get_current_rubric_config(self):
                return {}

            def state_dict(self):
                return {}

            def get_metrics(self):
                return self.metrics

        proc = self._make_processor(evolving_enabled=False)
        proc.evolvers = {
            "libero_goal_task_0": FakeEvolver({
                "rubrics/current_phase": 1.0,
                "rubrics/success_rate_ema": 0.2,
            }),
            "libero_goal_task_6": FakeEvolver({
                "rubrics/current_phase": 3.0,
                "rubrics/success_rate_ema": 0.9,
            }),
        }

        metrics = asyncio.run(proc._sync_evolver_states())

        assert metrics["rubrics/evolver_task_count"] == 2.0
        assert metrics["rubrics/by_task/libero_goal_task_0/current_phase"] == 1.0
        assert metrics["rubrics/by_task/libero_goal_task_0/success_rate_ema"] == 0.2
        assert metrics["rubrics/by_task/libero_goal_task_6/current_phase"] == 3.0
        assert metrics["rubrics/by_task/libero_goal_task_6/success_rate_ema"] == 0.9
        assert "rubrics/current_phase" in metrics


class TestScoreOneEpisodeRouting:
    def _make_full_processor(self, rubric_configs: dict):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "rubrics": {
                "frame_interval": 5,
                "max_frames": 8,
                "save_log": False,
                "send_as_video": False,
                "video_fps": 4,
                "evolving": {"enabled": False},
            },
            "runner": {"logger": {"log_path": "/tmp/test_logs"}},
        })
        scorer = MagicMock()
        scorer.rubric_configs = rubric_configs
        with patch.object(RubricsRewardProcessor, "_get_task_suite", return_value=None):
            proc = RubricsRewardProcessor(cfg, scorer)
        return proc, scorer

    def test_evolved_path_vlm_success(self):
        proc, scorer = self._make_full_processor({EVOLVED_RUBRIC["task"]: EVOLVED_RUBRIC})
        vlm_scores = {
            "subgoal_progress": 0.67,
            "environmental_constraints": 0.0,
            "motion_specification": 1.0,
            "interaction_quality": 1.0,
        }
        vlm_triggered = {
            "subgoal_progress": {},
            "environmental_constraints": {"ec_1": False, "ec_2": True},
            "motion_specification": {"ms_1": False},
            "interaction_quality": {"iq_1": False},
        }

        async def mock_score_async_evolved(*a, **kw):
            return vlm_scores, vlm_triggered

        scorer.score_async_evolved = mock_score_async_evolved
        scorer.fuse_reward = MagicMock(return_value=0.78)

        ep = {"task_id": 6, "key_frames": ["frame"], "success": 1.0}
        with patch.object(proc, "_get_task_description", return_value=EVOLVED_RUBRIC["task"]):
            reward, fallback, scores, triggered, fallback_reason, arm_summary = asyncio.run(proc._score_one_episode(ep))

        assert fallback is False
        assert scores == vlm_scores
        assert triggered == vlm_triggered
        assert reward == 0.78
        assert fallback_reason == ""
        assert arm_summary is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
