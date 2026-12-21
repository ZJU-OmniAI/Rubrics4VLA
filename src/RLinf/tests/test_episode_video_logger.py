"""
Unit tests for the optional non-rubrics episode video logger.
"""

import asyncio
import importlib.util
import json
import numpy as np
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import torch
from omegaconf import OmegaConf

_ROOT = Path(__file__).parent.parent
_PACKAGE_ROOT = _ROOT / "rlinf"
_RUBRICS = _ROOT / "rlinf" / "algorithms" / "rewards" / "rubrics"
_UTILS = _ROOT / "rlinf" / "utils"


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
sys.modules["rlinf"].__path__ = [str(_PACKAGE_ROOT)]
sys.modules.setdefault("rlinf.algorithms", types.ModuleType("rlinf.algorithms"))
sys.modules["rlinf.algorithms"].__path__ = [str(_PACKAGE_ROOT / "algorithms")]
sys.modules.setdefault("rlinf.algorithms.rewards", types.ModuleType("rlinf.algorithms.rewards"))
sys.modules["rlinf.algorithms.rewards"].__path__ = [
    str(_PACKAGE_ROOT / "algorithms" / "rewards")
]
sys.modules.setdefault("rlinf.algorithms.rewards.rubrics", types.ModuleType("rlinf.algorithms.rewards.rubrics"))
sys.modules["rlinf.algorithms.rewards.rubrics"].__path__ = [str(_RUBRICS)]
sys.modules.setdefault("rlinf.utils", types.ModuleType("rlinf.utils"))
sys.modules["rlinf.utils"].__path__ = [str(_UTILS)]
_load_module(
    "rlinf.utils.libero_collision",
    _UTILS / "libero_collision.py",
)
sys.modules.setdefault("rlinf.envs", types.ModuleType("rlinf.envs"))
_env_utils_mod = types.ModuleType("rlinf.envs.utils")
_env_utils_mod.put_info_on_image = lambda img, info: img
_env_utils_mod.tile_images = lambda images, nrows=1: images[0]
sys.modules["rlinf.envs.utils"] = _env_utils_mod
_load_module(
    "rlinf.utils.episode_artifacts",
    _UTILS / "episode_artifacts.py",
)
_episode_artifacts_mod = sys.modules["rlinf.utils.episode_artifacts"]
_record_video_mod = _load_module(
    "rlinf.envs.wrappers.record_video",
    _ROOT / "rlinf" / "envs" / "wrappers" / "record_video.py",
)
sys.modules["rlinf.algorithms.rewards.rubrics"].VLMScorer = _vlm_scorer_mod.VLMScorer
sys.modules["rlinf.algorithms.rewards.rubrics"].RubricsEvolver = _evolver_mod.RubricsEvolver
_processor_mod = _load_module(
    "rlinf.algorithms.rewards.rubrics.processor",
    _RUBRICS / "processor.py",
)

RecordVideo = _record_video_mod.RecordVideo
EpisodeArtifactBuilder = _episode_artifacts_mod.EpisodeArtifactBuilder
EpisodeArtifactWriter = _episode_artifacts_mod.EpisodeArtifactWriter
EpisodeVideoLogger = _processor_mod.EpisodeVideoLogger
RubricsRewardProcessor = _processor_mod.RubricsRewardProcessor
VLMScorer = _vlm_scorer_mod.VLMScorer


class _DummyScorer:
    rubric_configs = {}


class _EvolvedDummyScorer:
    def __init__(self):
        self.rubric = {
            "task_key": "libero_goal_task_6",
            "task": "put the cream cheese in the bowl",
            "task_id": 6,
            "dimensions": {
                "subgoal_progress": {
                    "description": "progress",
                    "anchors": {"0.0": "none", "1.0": "done"},
                },
                "environmental_constraints": {"points": []},
                "motion_specification": {"points": []},
                "interaction_quality": {"points": []},
            },
        }
        self.rubric_configs = {self.rubric["task"]: self.rubric}
        self.rubric_configs_by_key = {self.rubric["task_key"]: self.rubric}

    async def score_async_evolved(self, frames, task_description, rubric_config, **kwargs):
        assert rubric_config["task_key"] == "libero_goal_task_6"
        return {"subgoal_progress": 1.0}, {}

    def fuse_reward(self, scores, success, weights=None):
        return 0.9


class _TaskKeyScorer:
    def __init__(self):
        self.rubric = {
            "task_key": "robotwin_beat_block_hammer",
            "task": "Pick up the hammer and use it to hit the block.",
            "dimensions": {"subgoal_progress": {"description": "", "anchors": {}}},
        }
        self.rubric_configs = {self.rubric["task"]: self.rubric}
        self.rubric_configs_by_key = {self.rubric["task_key"]: self.rubric}
        self.prompt_tasks = []

    async def score_async(self, frames, task_description, rubric_config, **kwargs):
        self.prompt_tasks.append(task_description)
        assert rubric_config is self.rubric
        return {"subgoal_progress": 0.75}

    def fuse_reward(self, scores, success, weights=None):
        return 0.75


class _DummyChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = True
        self.metadata = {"render_fps": 10}
        self._chunk_idx = 0

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task"],
        }, {}

    def chunk_step(self, _actions):
        self._chunk_idx += 1
        if self._chunk_idx == 1:
            obs_list = [
                {
                    "main_images": np.full((1, 4, 4, 3), 10, dtype=np.uint8),
                    "task_descriptions": ["task"],
                }
            ]
            infos_list = [
                {
                    "episode": {
                        "success_once": [True],
                        "success_at_end": [True],
                    }
                }
            ]
            return (
                obs_list,
                np.zeros((1, 1), dtype=np.float32),
                np.zeros((1, 1), dtype=bool),
                np.zeros((1, 1), dtype=bool),
                np.zeros((1, 1), dtype=bool),
                infos_list,
            )

        if self._chunk_idx == 2:
            reset_obs = {
                "main_images": np.full((1, 4, 4, 3), 20, dtype=np.uint8),
                "task_descriptions": ["task"],
            }
            final_obs = {
                "main_images": np.full((1, 4, 4, 3), 15, dtype=np.uint8),
                "task_descriptions": ["task"],
            }
            infos_list = [
                {
                    "final_observation": final_obs,
                    "episode": {
                        "success_once": [False],
                        "success_at_end": [False],
                    },
                }
            ]
            return (
                [reset_obs],
                np.zeros((1, 1), dtype=np.float32),
                np.zeros((1, 1), dtype=bool),
                np.ones((1, 1), dtype=bool),
                np.ones((1, 1), dtype=bool),
                infos_list,
            )

        reset_obs = {
            "main_images": np.full((1, 4, 4, 3), 30, dtype=np.uint8),
            "task_descriptions": ["task"],
        }
        final_obs = {
            "main_images": np.full((1, 4, 4, 3), 25, dtype=np.uint8),
            "task_descriptions": ["task"],
        }
        infos_list = [
            {
                "final_observation": final_obs,
                "episode": {
                    "success_once": [True],
                    "success_at_end": [True],
                },
            }
        ]
        return (
            [reset_obs],
            np.zeros((1, 1), dtype=np.float32),
            np.zeros((1, 1), dtype=bool),
            np.ones((1, 1), dtype=bool),
            np.ones((1, 1), dtype=bool),
            infos_list,
        )


class _DummyInteriorTerminationChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task"],
        }, {}

    def chunk_step(self, _actions):
        obs_list = [
            {
                "main_images": np.full((1, 4, 4, 3), 10, dtype=np.uint8),
                "task_descriptions": ["task"],
            }
        ]
        infos_list = [{}]
        return (
            obs_list,
            np.zeros((1, 4), dtype=np.float32),
            np.array([[False, True, False, False]], dtype=bool),
            np.zeros((1, 4), dtype=bool),
            np.array([[False, False, False, True]], dtype=bool),
            infos_list,
        )


class _DummyCollapsedChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = True
        self.metadata = {"render_fps": 10}
        self.task_key = "robotwin_beat_block_hammer"
        self.task_keys = [self.task_key]

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task"],
            "task_keys": list(self.task_keys),
        }, {}

    def chunk_step(self, _actions):
        reset_obs = {
            "main_images": np.full((1, 4, 4, 3), 20, dtype=np.uint8),
            "task_descriptions": ["task"],
            "task_keys": list(self.task_keys),
        }
        final_obs = {
            "main_images": np.full((1, 4, 4, 3), 15, dtype=np.uint8),
            "task_descriptions": ["task"],
            "task_keys": list(self.task_keys),
        }
        infos_list = [
            {
                "final_observation": final_obs,
                "episode": {
                    "success_once": [True],
                    "success_at_end": [True],
                },
            }
        ]
        return (
            [reset_obs],
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1, 4), dtype=bool),
            np.array([[False, False, False, True]], dtype=bool),
            infos_list,
        )


class _DummyArtifactChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "artifact_images": np.full((1, 1, 6, 6, 3), 100, dtype=np.uint8),
            "task_descriptions": ["task"],
        }, {}

    def chunk_step(self, _actions):
        artifact_frames = np.stack(
            [
                np.full((1, 6, 6, 3), value, dtype=np.uint8)
                for value in (101, 102, 103)
            ],
            axis=1,
        )
        obs_list = [
            {
                "main_images": np.full((1, 4, 4, 3), 10, dtype=np.uint8),
                "artifact_images": artifact_frames,
                "task_descriptions": ["task"],
            }
        ]
        infos_list = [
            {
                "episode": {
                    "success_once": [True],
                    "success_at_end": [True],
                }
            }
        ]
        return (
            obs_list,
            np.zeros((1, 4), dtype=np.float32),
            np.array([[False, False, False, True]], dtype=bool),
            np.zeros((1, 4), dtype=bool),
            np.array([[False, False, False, True]], dtype=bool),
            infos_list,
        )


class _DummyInfoArtifactChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task"],
        }, {}

    def chunk_step(self, _actions):
        obs_list = [
            {
                "main_images": np.full((1, 4, 4, 3), 10, dtype=np.uint8),
                "task_descriptions": ["task"],
            }
        ]
        artifact_frames = [
            np.full((4, 4, 3), value, dtype=np.uint8)
            for value in (111, 112, 113)
        ]
        infos_list = [
            {
                "artifact_frames": artifact_frames,
                "artifact_fps": [15],
                "artifact_resolution": [[4, 4]],
                "artifact_native_resolution": [False],
                "artifact_frame_source": ["head_camera"],
                "episode": {
                    "success_once": [True],
                    "success_at_end": [True],
                },
            }
        ]
        return (
            obs_list,
            np.zeros((1, 1), dtype=np.float32),
            np.ones((1, 1), dtype=bool),
            np.zeros((1, 1), dtype=bool),
            np.ones((1, 1), dtype=bool),
            infos_list,
        )


class _DummyRaggedInfoArtifactChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 2
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((2, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task0", "task1"],
        }, {}

    def chunk_step(self, _actions):
        obs_list = [
            {
                "main_images": np.full((2, 4, 4, 3), 10, dtype=np.uint8),
                "task_descriptions": ["task0", "task1"],
            }
        ]
        artifact_frames = [
            [
                np.full((4, 4, 3), value, dtype=np.uint8)
                for value in (121, 122, 123)
            ],
            [
                np.full((4, 4, 3), value, dtype=np.uint8)
                for value in (221, 222)
            ],
        ]
        infos_list = [
            {
                "artifact_frames": artifact_frames,
                "artifact_fps": [15, 15],
                "artifact_resolution": [[4, 4], [4, 4]],
                "artifact_native_resolution": [False, False],
                "artifact_frame_source": ["head_camera", "head_camera"],
                "episode": {
                    "success_once": [True, False],
                    "success_at_end": [True, False],
                },
            }
        ]
        return (
            obs_list,
            np.zeros((2, 4), dtype=np.float32),
            np.array(
                [[False, False, False, True], [False, False, False, False]],
                dtype=bool,
            ),
            np.array(
                [[False, False, False, False], [False, False, False, True]],
                dtype=bool,
            ),
            np.array(
                [[False, False, False, True], [False, False, False, True]],
                dtype=bool,
            ),
            infos_list,
        )


class _DummyPerEnvArtifactMetadataEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 2
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((2, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task0", "task1"],
        }, {}

    def chunk_step(self, _actions):
        obs_list = [
            {
                "main_images": np.full((2, 4, 4, 3), 10, dtype=np.uint8),
                "task_descriptions": ["task0", "task1"],
            }
        ]
        artifact_frames = [
            [np.full((4, 4, 3), 121, dtype=np.uint8)],
            [np.full((6, 6, 3), 221, dtype=np.uint8)],
        ]
        infos_list = [
            {
                "artifact_frames": artifact_frames,
                "artifact_fps": [15, 7],
                "artifact_resolution": [[4, 4], [6, 6]],
                "artifact_native_resolution": [False, True],
                "artifact_source_resolution": [[3, 3], [6, 6]],
                "artifact_frame_source": ["agentview_image_resize", "render"],
                "episode": {
                    "success_once": [True, True],
                    "success_at_end": [True, True],
                },
            }
        ]
        return (
            obs_list,
            np.zeros((2, 1), dtype=np.float32),
            np.ones((2, 1), dtype=bool),
            np.zeros((2, 1), dtype=bool),
            np.ones((2, 1), dtype=bool),
            infos_list,
        )


class _DummyManyArtifactFramesEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task"],
        }, {}

    def chunk_step(self, _actions):
        artifact_frames = [
            np.full((4, 4, 3), value, dtype=np.uint8)
            for value in range(10, 20)
        ]
        obs_list = [
            {
                "main_images": np.full((1, 4, 4, 3), 10, dtype=np.uint8),
                "task_descriptions": ["task"],
            }
        ]
        infos_list = [
            {
                "artifact_frames": artifact_frames,
                "artifact_fps": [10],
                "artifact_resolution": [[4, 4]],
                "artifact_native_resolution": [True],
                "artifact_frame_source": ["artifact_camera"],
                "episode": {
                    "success_once": [True],
                    "success_at_end": [True],
                },
            }
        ]
        return (
            obs_list,
            np.zeros((1, 1), dtype=np.float32),
            np.ones((1, 1), dtype=bool),
            np.zeros((1, 1), dtype=bool),
            np.ones((1, 1), dtype=bool),
            infos_list,
        )


class _DummyMixedPolicyArtifactChunkEnv:
    def __init__(self):
        self.seed = 0
        self.num_envs = 1
        self.auto_reset = False
        self.metadata = {"render_fps": 10}

    def reset(self):
        return {
            "main_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
            "task_descriptions": ["task"],
        }, {}

    def chunk_step(self, _actions):
        obs_list = [
            {
                "main_images": np.full((1, 4, 4, 3), 10, dtype=np.uint8),
                "task_descriptions": ["task"],
            },
            {
                "main_images": np.full((1, 4, 4, 3), 11, dtype=np.uint8),
                "artifact_images": np.full(
                    (1, 1, 6, 6, 3), 101, dtype=np.uint8
                ),
                "task_descriptions": ["task"],
            },
        ]
        infos_list = [
            {},
            {
                "episode": {
                    "success_once": [True],
                    "success_at_end": [True],
                }
            },
        ]
        return (
            obs_list,
            np.zeros((1, 2), dtype=np.float32),
            np.array([[False, True]], dtype=bool),
            np.zeros((1, 2), dtype=bool),
            np.array([[False, True]], dtype=bool),
            infos_list,
        )


def test_vlm_scorer_loads_parallel_task_key_index(tmp_path):
    rubric = {
        "task_key": "robotwin_beat_block_hammer",
        "task": "Pick up the hammer and use it to hit the block.",
        "dimensions": {"subgoal_progress": {"description": "", "anchors": {}}},
    }
    (tmp_path / "robotwin_beat_block_hammer.json").write_text(json.dumps(rubric))

    scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
    scorer.load_rubric_configs(str(tmp_path))

    assert scorer.rubric_configs[rubric["task"]] is scorer.rubric_configs_by_key[
        rubric["task_key"]
    ]


def test_vlm_scorer_task_key_index_does_not_overwrite_duplicates(tmp_path):
    classic = {
        "task_key": "robotwin_beat_block_hammer",
        "task": "Classic hammer rubric.",
        "dimensions": {"subgoal_progress": {"description": "", "anchors": {}}},
    }
    evolved = {
        "task_key": "robotwin_beat_block_hammer",
        "task": "Evolved hammer rubric.",
        "dimensions": {
            "subgoal_progress": {"description": "", "anchors": {}},
            "motion_specification": {
                "description": "",
                "points": [{"id": "ms_1", "description": "bad hit"}],
            },
        },
    }
    (tmp_path / "robotwin_beat_block_hammer.json").write_text(json.dumps(classic))
    (tmp_path / "robotwin_beat_block_hammer_evolved.json").write_text(
        json.dumps(evolved)
    )

    scorer = VLMScorer(api_base="http://fake", api_key="fake", model="fake")
    scorer.load_rubric_configs(str(tmp_path))

    assert scorer.rubric_configs_by_key["robotwin_beat_block_hammer"] is scorer.rubric_configs[
        classic["task"]
    ]
    assert scorer.rubric_configs_by_key["robotwin_beat_block_hammer"] is not scorer.rubric_configs[
        evolved["task"]
    ]


def test_episode_video_logger_processes_completed_clips(tmp_path):
    cfg = OmegaConf.create(
        {
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "episode_video_log": {
                "enabled": True,
                "frame_interval": 2,
                "max_frames": 4,
                "save_every_n_steps": 1,
                "log_dir": str(tmp_path / "episode_videos"),
                "save_full_trajectory": True,
                "save_key_frames": True,
                "send_as_video": True,
                "video_fps": 6,
            },
        }
    )
    logger = EpisodeVideoLogger(cfg)
    logger._get_task_description = MagicMock(
        return_value="put the cream cheese in the bowl"
    )

    saved = []

    def _capture_save(global_step, ep, ep_idx):
        saved.append(
            (
                global_step,
                ep["env_id"],
                ep_idx,
                len(ep["key_frames"]),
                ep.get("frame_source"),
                ep.get("resolution"),
                ep.get("num_artifact_frames"),
            )
        )

    logger._save_episode_log = _capture_save

    rollout_batch = {
        "task_ids": torch.tensor([6], dtype=torch.int32),
        "high_freq_episode_clips": [
            {
                "env_id": 0,
                "end_t": 3,
                "task_id": 6,
                "success": 1.0,
                "fps": 8,
                "frame_source": "artifact_images",
                "resolution": [16, 16],
                "frame_stride": 1,
                "num_artifact_frames": 6,
                "artifact_native_resolution": True,
                "artifact_frame_source": "artifact_camera",
                "frames": torch.randint(0, 255, (6, 16, 16, 3), dtype=torch.uint8),
            }
        ],
    }

    result = asyncio.run(logger.process(rollout_batch, global_step=7))

    assert result is rollout_batch
    assert saved == [(7, 0, 0, 4, "artifact_images", [16, 16], 6)]


def test_episode_artifact_builder_does_not_infer_start_t_from_artifact_frames():
    builder = EpisodeArtifactBuilder(frame_interval=2, max_frames=4)
    episodes = builder.build_from_clips(
        [
            {
                "env_id": 0,
                "end_t": 3,
                "success": 1.0,
                "fps": 8,
                "frames": torch.randint(
                    0, 255, (6, 16, 16, 3), dtype=torch.uint8
                ),
            }
        ]
    )

    assert len(episodes) == 1
    assert episodes[0]["start_t"] is None
    assert episodes[0]["end_t"] == 3
    assert episodes[0]["episode_length"] == 6


def test_episode_video_logger_saves_non_primary_rank_logs(tmp_path):
    cfg = OmegaConf.create(
        {
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "episode_video_log": {
                "enabled": True,
                "frame_interval": 2,
                "max_frames": 4,
                "save_every_n_steps": 1,
                "log_dir": str(tmp_path / "episode_videos"),
                "save_full_trajectory": False,
                "save_key_frames": False,
                "send_as_video": True,
                "video_fps": 6,
            },
        }
    )
    logger = EpisodeVideoLogger(cfg, actor_rank=1, actor_world_size=2)
    logger._get_task_description = MagicMock(return_value="task")

    rollout_batch = {
        "task_ids": torch.tensor([6], dtype=torch.int32),
        "high_freq_episode_clips": [
            {
                "env_id": 0,
                "end_t": 3,
                "task_id": 6,
                "success": 1.0,
                "fps": 8,
                "frame_source": "artifact_images",
                "resolution": [16, 16],
                "frame_stride": 1,
                "num_artifact_frames": 6,
                "artifact_native_resolution": True,
                "artifact_frame_source": "artifact_camera",
                "frames": torch.randint(0, 255, (6, 16, 16, 3), dtype=torch.uint8),
            }
        ],
    }

    asyncio.run(logger.process(rollout_batch, global_step=7))

    episode_path = (
        tmp_path
        / "episode_videos"
        / "episode_video_log"
        / "actor_rank_1"
        / "step000007"
        / "env0_ep0"
        / "episode.json"
    )
    assert episode_path.exists()
    episode_record = json.loads(episode_path.read_text())
    assert episode_record.get("task_key") is None
    assert episode_record["frame_source"] == "artifact_images"
    assert episode_record["resolution"] == [16, 16]
    assert episode_record["num_artifact_frames"] == 6
    assert episode_record["artifact_native_resolution"] is True
    assert episode_record["artifact_frame_source"] == "artifact_camera"
    assert (
        tmp_path
        / "episode_videos"
        / "episode_video_log"
        / "actor_rank_1"
        / "episodes.jsonl"
    ).exists()

    assert not (
        tmp_path
        / "episode_videos"
        / "episode_video_log"
        / "actor_rank_1"
        / "step000007"
        / "env0_ep0"
        / "full_trajectory.mp4"
    ).exists()


def test_episode_artifact_writer_uses_nested_step_layout(tmp_path):
    writer = EpisodeArtifactWriter(
        log_root=str(tmp_path),
        save_full_trajectory=False,
        save_key_frames=False,
    )
    episodes = [
        {
            "env_id": 3,
            "success": 1.0,
            "success_once": True,
            "success_at_end": True,
            "truncated": False,
            "all_frames": [],
            "key_frames": [],
        }
    ]

    writer.write(episodes, artifact_group="step000042", episode_index_base=5)

    assert (tmp_path / "step000042" / "env3_ep5" / "episode.json").exists()
    assert (tmp_path / "episodes.jsonl").exists()


def test_episode_artifact_writer_can_skip_full_trajectory(tmp_path):
    writer = EpisodeArtifactWriter(
        log_root=str(tmp_path),
        save_full_trajectory=False,
        save_key_frames=False,
    )
    episodes = [
        {
            "env_id": 0,
            "success": 1.0,
            "success_once": True,
            "success_at_end": True,
            "truncated": False,
            "fps": 8,
            "all_frames": [
                np.zeros((8, 8, 3), dtype=np.uint8),
                np.ones((8, 8, 3), dtype=np.uint8),
            ],
            "key_frames": [],
        }
    ]

    writer.write(episodes, artifact_group="eval_seed0")

    ep_dir = tmp_path / "eval_seed0" / "env0_ep0"
    assert (ep_dir / "episode.json").exists()
    assert not (ep_dir / "full_trajectory.mp4").exists()


def test_episode_video_logger_initializes_without_task_suite_name(tmp_path):
    cfg = OmegaConf.create(
        {
            "env": {"train": {}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "episode_video_log": {
                "enabled": True,
                "frame_interval": 2,
                "max_frames": 4,
                "save_every_n_steps": 1,
                "log_dir": str(tmp_path / "episode_videos"),
                "save_full_trajectory": False,
                "save_key_frames": False,
                "send_as_video": True,
                "video_fps": 6,
            },
        }
    )
    logger = EpisodeVideoLogger(cfg)

    assert logger.task_suite_name is None


def test_rubrics_processor_task_key_lookup_uses_episode_description(tmp_path):
    cfg = OmegaConf.create(
        {
            "env": {"train": {}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "rubrics": {
                "frame_interval": 2,
                "max_frames": 4,
                "save_log": False,
                "save_every_n_steps": 1,
                "log_dir": str(tmp_path / "rubrics"),
                "video_fps": 6,
                "send_as_video": False,
                "evolving": {"enabled": False},
            },
        }
    )
    scorer = _TaskKeyScorer()
    processor = RubricsRewardProcessor(cfg, scorer)

    ep = {
        "env_id": 0,
        "task_key": "robotwin_beat_block_hammer",
        "task_description": "Grab the black hammer and strike the block.",
        "success": 0.0,
        "key_frames": ["frame"],
    }
    reward, fallback, scores, triggered, fallback_reason, arm_summary = asyncio.run(processor._score_one_episode(ep))

    assert fallback is False
    assert reward == 0.75
    assert scores == {"subgoal_progress": 0.75}
    assert triggered is None
    assert fallback_reason == ""
    assert arm_summary is None
    assert scorer.prompt_tasks == ["Grab the black hammer and strike the block."]


def test_rubrics_processor_saves_non_primary_rank_logs(tmp_path):
    cfg = OmegaConf.create(
        {
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "rubrics": {
                "frame_interval": 2,
                "max_frames": 4,
                "save_log": True,
                "save_every_n_steps": 1,
                "log_dir": str(tmp_path / "rubrics"),
                "video_fps": 6,
                "send_as_video": True,
                "save_full_trajectory": False,
                "evolving": {"enabled": False},
            },
        }
    )
    processor = RubricsRewardProcessor(
        cfg,
        _DummyScorer(),
        actor_rank=1,
        actor_world_size=2,
    )
    processor._get_task_description = MagicMock(return_value="task")

    async def _fake_score_all_episodes(episodes):
        return [0.75], [False], [{"score": 0.75}], [None], [""], [None]

    processor._score_all_episodes = _fake_score_all_episodes

    rewards = torch.zeros((4, 1, 1), dtype=torch.float32)
    rollout_batch = {
        "rewards": rewards,
        "task_ids": torch.tensor([6], dtype=torch.int32),
        "high_freq_episode_clips": [
            {
                "env_id": 0,
                "end_t": 3,
                "task_id": 6,
                "success": 1.0,
                "fps": 8,
                "frame_source": "artifact_images",
                "resolution": [16, 16],
                "frame_stride": 1,
                "num_artifact_frames": 6,
                "artifact_native_resolution": True,
                "artifact_frame_source": "artifact_camera",
                "frames": torch.randint(0, 255, (6, 16, 16, 3), dtype=torch.uint8),
            }
        ],
    }

    result = asyncio.run(processor.process(rollout_batch, global_step=7))

    assert result["rewards"][3, 0, 0].item() == 0.75
    assert (
        tmp_path
        / "rubrics"
        / "rubrics_log"
        / "step000007"
        / "env0_ep0"
        / "score_rank1.json"
    ).exists()
    score_path = (
        tmp_path
        / "rubrics"
        / "rubrics_log"
        / "step000007"
        / "env0_ep0"
        / "score_rank1.json"
    )
    score_record = json.loads(score_path.read_text())
    assert score_record["end_t"] == 3
    assert score_record["lookup_key"] == "libero_goal_task_6"
    assert score_record["rubrics_phase"] is None
    assert score_record["episode_length"] is None
    assert score_record["frame_source"] == "artifact_images"
    assert score_record["resolution"] == [16, 16]
    assert score_record["num_all_frames"] == 6
    assert score_record["num_artifact_frames"] == 6
    assert score_record["artifact_native_resolution"] is True
    assert score_record["artifact_frame_source"] == "artifact_camera"
    assert (
        tmp_path
        / "rubrics"
        / "rubrics_log"
        / "scores_rank1.jsonl"
    ).exists()
    assert not (
        tmp_path
        / "rubrics"
        / "rubrics_log"
        / "step000007"
        / "env0_ep0"
        / "full_trajectory_rank1.mp4"
    ).exists()


def test_rubrics_processor_writes_phase_into_score(tmp_path):
    cfg = OmegaConf.create(
        {
            "env": {"train": {"task_suite_name": "libero_goal"}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "rubrics": {
                "frame_interval": 2,
                "max_frames": 4,
                "save_log": True,
                "save_every_n_steps": 1,
                "log_dir": str(tmp_path / "rubrics"),
                "video_fps": 6,
                "send_as_video": True,
                "save_full_trajectory": False,
                "evolving": {
                    "enabled": True,
                    "window_size": 10,
                    "hysteresis": 5,
                    "phase_thresholds": [0.4, 0.7],
                    "evolution_interval": 20,
                    "mastered_threshold": 0.05,
                    "min_fail_episodes": 3,
                    "replace_per_evolution": 1,
                    "snapshot_dir": str(tmp_path / "snapshots"),
                },
            },
        }
    )
    processor = RubricsRewardProcessor(cfg, _EvolvedDummyScorer())

    rewards = torch.zeros((4, 1, 1), dtype=torch.float32)
    rollout_batch = {
        "rewards": rewards,
        "task_ids": torch.tensor([6], dtype=torch.int32),
        "high_freq_episode_clips": [
            {
                "env_id": 0,
                "start_t": 0,
                "end_t": 3,
                "task_id": 6,
                "task_description": "put the cream cheese in the bowl",
                "success": 1.0,
                "fps": 8,
                "frames": torch.randint(0, 255, (6, 16, 16, 3), dtype=torch.uint8),
            }
        ],
    }

    asyncio.run(processor.process(rollout_batch, global_step=7))

    score_path = (
        tmp_path
        / "rubrics"
        / "rubrics_log"
        / "step000007"
        / "env0_ep0"
        / "score.json"
    )
    score_record = json.loads(score_path.read_text())
    assert score_record["lookup_key"] == "libero_goal_task_6"
    assert score_record["rubrics_phase"] == 1
    assert score_record["rubrics_phase_weights"]["subgoal_progress"] == 1.0
    assert score_record["rubric_reward"] == 0.9


def test_record_video_reopens_after_success_boundary_before_actual_reset():
    env = _DummyChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
        },
        fps=10,
    )

    wrapper.reset()

    wrapper.chunk_step(None)
    first_clips = wrapper.pop_completed_episode_clips()
    assert len(first_clips) == 1
    assert first_clips[0]["success_once"] is True
    assert first_clips[0]["success_at_end"] is True

    wrapper.chunk_step(None)
    assert wrapper.pop_completed_episode_clips() == []

    wrapper.chunk_step(None)
    second_clips = wrapper.pop_completed_episode_clips()
    assert len(second_clips) == 1
    assert second_clips[0]["success_once"] is True
    assert second_clips[0]["success_at_end"] is True


def test_record_video_finalizes_collapsed_chunk_at_last_done_step():
    env = _DummyCollapsedChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
        },
        fps=10,
    )

    wrapper.reset()
    wrapper.chunk_step(None)

    clips = wrapper.pop_completed_episode_clips()
    assert len(clips) == 1
    assert clips[0]["success_once"] is True
    assert clips[0]["success_at_end"] is True
    assert clips[0]["truncated"] is True
    assert clips[0]["task_key"] == "robotwin_beat_block_hammer"
    assert clips[0]["frames"].shape[0] == 2
    assert len(wrapper._per_env_episode_frames[0]) == 1


def test_record_video_success_uses_any_chunk_termination_for_collapsed_signal():
    env = _DummyInteriorTerminationChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
        },
        fps=10,
    )

    wrapper.reset()
    wrapper.chunk_step(None)

    clips = wrapper.pop_completed_episode_clips()
    assert len(clips) == 1
    assert clips[0]["success"] == 1.0
    assert clips[0]["success_once"] is True
    assert clips[0]["success_at_end"] is False


def test_record_video_artifact_clip_does_not_change_render_frames():
    env = _DummyArtifactChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
            "rubrics_capture": {
                "enabled": True,
                "fps": 15,
                "strip_from_obs": True,
            },
        },
        fps=10,
    )

    obs, _info = wrapper.reset()
    assert "artifact_images" not in obs
    assert wrapper.render_images[0].shape == (4, 4, 3)
    assert len(wrapper._per_env_episode_frames[0]) == 1
    assert wrapper._per_env_episode_frames[0][0].shape == (6, 6, 3)

    obs_list, *_rest, infos_list = wrapper.chunk_step(None)

    assert "artifact_images" not in obs_list[0]
    assert wrapper.render_images[-1].shape == (4, 4, 3)
    assert "artifact_frames" not in infos_list[0]

    clips = wrapper.pop_completed_episode_clips()
    assert len(clips) == 1
    clip = clips[0]
    assert clip["frames"].shape == (4, 6, 6, 3)
    assert clip["fps"] == 15
    assert clip["frame_source"] == "artifact_images"
    assert clip["resolution"] == [6, 6]
    assert clip["num_artifact_frames"] == 4


def test_record_video_info_artifact_frames_metadata():
    env = _DummyInfoArtifactChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
            "rubrics_capture": {
                "enabled": True,
                "fps": 12,
                "strip_from_obs": True,
            },
        },
        fps=10,
    )

    wrapper.reset()
    obs_list, *_rest, infos_list = wrapper.chunk_step(None)

    assert "artifact_images" not in obs_list[0]
    assert "artifact_frames" not in infos_list[0]
    assert "artifact_fps" not in infos_list[0]

    clips = wrapper.pop_completed_episode_clips()
    assert len(clips) == 1
    clip = clips[0]
    assert clip["frames"].shape == (3, 4, 4, 3)
    assert clip["fps"] == 15
    assert clip["frame_source"] == "info.artifact_frames"
    assert clip["resolution"] == [4, 4]
    assert clip["num_artifact_frames"] == 3
    assert clip["artifact_native_resolution"] is False
    assert clip["artifact_frame_source"] == "head_camera"


def test_record_video_ragged_info_artifact_frames_keep_env_alignment():
    env = _DummyRaggedInfoArtifactChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
            "rubrics_capture": {
                "enabled": True,
                "fps": 15,
                "strip_from_obs": True,
            },
        },
        fps=10,
    )

    wrapper.reset()
    wrapper.chunk_step(None)

    clips = sorted(
        wrapper.pop_completed_episode_clips(),
        key=lambda clip: int(clip["env_id"]),
    )
    assert len(clips) == 2
    assert clips[0]["env_id"] == 0
    assert clips[0]["frames"].shape == (3, 4, 4, 3)
    assert clips[0]["success_once"] is True
    assert clips[0]["truncated"] is False
    assert clips[1]["env_id"] == 1
    assert clips[1]["frames"].shape == (2, 4, 4, 3)
    assert clips[1]["success_once"] is False
    assert clips[1]["truncated"] is True


def test_record_video_info_artifact_metadata_is_selected_per_env():
    env = _DummyPerEnvArtifactMetadataEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
            "rubrics_capture": {
                "enabled": True,
                "strip_from_obs": True,
            },
        },
        fps=10,
    )

    wrapper.reset()
    wrapper.chunk_step(None)

    clips = sorted(
        wrapper.pop_completed_episode_clips(),
        key=lambda clip: int(clip["env_id"]),
    )
    assert len(clips) == 2
    assert clips[0]["fps"] == 15
    assert clips[0]["resolution"] == [4, 4]
    assert clips[0]["artifact_native_resolution"] is False
    assert clips[0]["artifact_source_resolution"] == [3, 3]
    assert clips[0]["artifact_frame_source"] == "agentview_image_resize"
    assert clips[1]["fps"] == 7
    assert clips[1]["resolution"] == [6, 6]
    assert clips[1]["artifact_native_resolution"] is True
    assert clips[1]["artifact_source_resolution"] == [6, 6]
    assert clips[1]["artifact_frame_source"] == "render"


def test_record_video_max_episode_frames_uniformly_samples_full_clip():
    env = _DummyManyArtifactFramesEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
            "rubrics_capture": {
                "enabled": True,
                "fps": 10,
                "max_episode_frames": 4,
                "strip_from_obs": True,
            },
        },
        fps=10,
    )

    wrapper.reset()
    wrapper.chunk_step(None)

    clips = wrapper.pop_completed_episode_clips()
    assert len(clips) == 1
    clip = clips[0]
    assert clip["frames"].shape == (4, 4, 4, 3)
    assert clip["num_artifact_frames"] == 4
    assert clip["num_source_artifact_frames"] == 10
    assert clip["frames"][:, 0, 0, 0].tolist() == [10, 13, 16, 19]


def test_record_video_mixed_policy_then_artifact_uses_artifact_metadata():
    env = _DummyMixedPolicyArtifactChunkEnv()
    wrapper = RecordVideo(
        env,
        {
            "video_base_dir": "/tmp/unused",
            "info_on_video": False,
            "rubrics_capture": {
                "enabled": True,
                "fps": 3,
                "strip_from_obs": True,
            },
        },
        fps=10,
    )

    wrapper.reset()
    obs_list, *_rest, infos_list = wrapper.chunk_step(None)

    assert "artifact_images" not in obs_list[1]
    assert "artifact_frames" not in infos_list[1]
    clips = wrapper.pop_completed_episode_clips()
    assert len(clips) == 1
    clip = clips[0]
    assert clip["frame_source"] == "artifact_images"
    assert clip["resolution"] == [6, 6]
    assert clip["frames"].shape == (1, 6, 6, 3)
    assert clip["frames"][0, 0, 0, 0].item() == 101


def test_evolution_gather_filters_caps_and_orders_worker_evidence(monkeypatch):
    processor = object.__new__(RubricsRewardProcessor)
    processor.actor_rank = 0
    processor.actor_world_size = 2
    processor.is_primary_rank = True
    processor.evolvers = {"task": types.SimpleNamespace(window_size=2)}
    processor._episode_lookup_key = lambda ep: ep["task_key"]
    processor._should_sync_evolvers = lambda: True
    def pair(end, fallback=False):
        return ({"task_key": "task", "end_t": end, "key_frames": [end],
                 "full_frames": ["must not transfer"]}, .8, fallback, None, {}, None, None)
    def gather(local, output, dst):
        assert dst == 0
        assert [ep["end_t"] for ep in local] == [3, 4]
        assert all("full_frames" not in ep for ep in local)
        output[:] = [local, [{"end_t": 2, "actor_rank": 1}]]
    monkeypatch.setattr(torch.distributed, "gather_object", gather)
    result = processor._gather_evolution_episodes([pair(1), pair(3), pair(4), pair(5, True)])
    assert [ep["end_t"] for ep in result] == [2, 3, 4]


def test_empty_nonprimary_actor_still_participates_in_evolution(monkeypatch):
    from unittest.mock import AsyncMock
    processor = object.__new__(RubricsRewardProcessor)
    processor.actor_rank = 1
    processor.actor_world_size = 2
    processor.is_primary_rank = False
    processor.evolvers = {"task": types.SimpleNamespace(window_size=100)}
    processor._should_sync_evolvers = lambda: True
    processor._sync_evolver_states = AsyncMock(return_value={})
    processor._global_ep_counter = 0
    calls = []
    def gather(local, output, dst):
        calls.append((local, output, dst))
    monkeypatch.setattr(torch.distributed, "gather_object", gather)
    empty = {key: [] for key in ["rubric_rewards", "fallback_flags", "scores_list",
                                  "triggered_list", "reasons_list", "reasonings_list"]}
    processor._sort_episode_score_pairs = lambda *args, **kwargs: []
    result = asyncio.run(processor.apply_scored_rewards(
        {"rewards": torch.zeros(1, 1, 1)}, [], empty, save_logs=False))
    assert calls == [([], None, 0)]
    processor._sync_evolver_states.assert_awaited_once()
    assert result["rewards"].sum() == 0



def test_rubric_online_and_batch_scores_ignore_simulator_collisions(tmp_path):
    from unittest.mock import AsyncMock
    judge = VLMScorer(api_base="http://unused", api_key="test", model="test")
    rubric = _EvolvedDummyScorer().rubric
    task = rubric["task"]
    judge.rubric_configs = {task: rubric}
    judge.rubric_configs_by_key = {rubric["task_key"]: rubric}
    scores = {"subgoal_progress": 1.0, "environmental_constraints": 1.0,
              "motion_specification": 1.0, "interaction_quality": 1.0}
    judge.score_async_evolved = AsyncMock(return_value=(scores, {}))
    judge.openai_response_to_text = MagicMock(return_value=('{}', ''))
    judge._parse_evolved_response = MagicMock(return_value=(scores, {}))
    cfg = OmegaConf.create({"env": {"train": {"task_suite_name": "libero_goal"}},
                           "runner": {"logger": {"log_path": str(tmp_path)}},
                           "rubrics": {"save_log": False, "save_full_trajectory": False,
                           "environmental_constraints_source": "libero_collision"}})
    processor = RubricsRewardProcessor(cfg, judge)
    for count in [0, 100]:
        clip = {"env_id": 0, "end_t": 1, "task_id": 6, "task_key": rubric["task_key"],
                "task_description": task, "success": 1.0,
                "frames": torch.zeros(3, 16, 16, 3, dtype=torch.uint8),
                "collision": bool(count), "collision_count": count,
                "collision_events": [{"body1": "robot", "body2": f"obstacle{i}"} for i in range(count)]}
        episode = processor.build_episodes_from_clips([clip])[0]
        assert not any("collision" in key for key in episode)
        reward, fallback, got_scores, *_ = asyncio.run(processor._score_one_episode(episode))
        assert not fallback and reward == 1.0 and got_scores["environmental_constraints"] == 1.0
        episode.update(collision_events=clip["collision_events"], has_collision_metadata=True)
        context = {"ep": episode, "rubric_config": rubric, "weights": None, "is_evolved": True}
        reward, fallback, got_scores, *_ = processor._score_batch_response(context, {})
        assert not fallback and reward == 1.0 and got_scores["environmental_constraints"] == 1.0


def test_rubrics_replace_success_anywhere_in_terminal_chunk():
    """Early/last-action success must yield the same terminal rubric return."""
    for success_index in range(5):
        processor = object.__new__(RubricsRewardProcessor)
        processor.evolvers = {}
        processor._global_ep_counter = 0
        rewards = torch.full((3, 2, 5), .125)
        rewards[1, 0] = 0
        rewards[1, 0, success_index] = 1.
        untouched = rewards.clone()
        episode = {"end_t": 1, "env_id": 0}
        result = {
            "rubric_rewards": [.6], "fallback_flags": [False],
            "scores_list": [None], "triggered_list": [None],
            "fallback_reasons": [""], "arm_summaries": [None],
        }
        batch = asyncio.run(processor.apply_scored_rewards(
            {"rewards": rewards}, [episode], result, save_logs=False,
        ))
        assert torch.isclose(batch["rewards"][1, 0].sum(), torch.tensor(.6))
        assert torch.equal(batch["rewards"][1, 0, :-1], torch.zeros(4))
        assert torch.equal(rewards[:, 1], untouched[:, 1])
        assert torch.equal(rewards[[0, 2], 0], untouched[[0, 2], 0])
