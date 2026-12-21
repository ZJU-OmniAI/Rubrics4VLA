"""Exercise initial rollout configuration and rubric construction without GPUs/API calls."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from vlm_eval import collect_initial_rollouts as collect
from vlm_eval import generate_evolved_rubrics as gen
from vlm_eval.prepare_eval_videos import prepare


@pytest.mark.parametrize(
    "config", sorted(p.stem for p in collect.CONFIG_DIR.glob("*rubrics*.yaml"))
)
def test_initial_rollout_composes_without_judge(config, tmp_path, monkeypatch):
    args = collect.build_parser().parse_args(
        [
            "--config",
            config,
            "--output-dir",
            str(tmp_path / "initial rollout"),
            "--model-path",
            "/checkpoints/sft",
            "--epochs",
            "2",
            "--num-envs",
            "32",
        ]
    )
    command, env = collect.build_command(args)
    for key in (
        "REPO_PATH",
        "EMBODIED_PATH",
        "MODEL_PATH",
        "ROBOT_PLATFORM",
        "VLM_API_KEY",
    ):
        monkeypatch.setenv(key, env[key])
    with initialize_config_dir(version_base="1.1", config_dir=str(collect.CONFIG_DIR)):
        cfg = compose(config_name=config, overrides=command[4:])
    assert cfg.algorithm.use_rubrics_reward is False
    assert cfg.algorithm.eval_rollout_epoch == 2
    assert cfg.env.eval.total_num_envs == 32
    assert cfg.env.eval.video_cfg.rubrics_capture.enabled is True
    assert cfg.episode_video_log.save_eval_full_trajectory is True
    assert cfg.episode_video_log.enabled is True
    assert cfg.runner.logger.log_path == str(tmp_path / "initial rollout")
    assert (
        OmegaConf.to_container(cfg.rollout.model, resolve=True)["model_path"]
        == "/checkpoints/sft"
    )


@pytest.mark.parametrize(
    "successes,failures", [([], ["f1", "f2"]), (["s"], ["f"]), (["s"], ["f", "f"])]
)
def test_initialization_rejects_insufficient_distinct_episodes(
    successes, failures, tmp_path
):
    args = gen.build_parser().parse_args([])
    with pytest.raises(
        ValueError, match="collect one success and at least two failures"
    ):
        asyncio.run(
            gen.run_single_task(
                args,
                successes,
                failures,
                "Move can",
                None,
                None,
                str(tmp_path / "rubric.json"),
                "robotwin_move_can_pot",
            )
        )
    assert not (tmp_path / "rubric.json").exists()


@pytest.mark.parametrize("api_mode", ["openai", "gemini_rest"])
def test_episode_selection_to_initial_rubric(api_mode, tmp_path, monkeypatch):
    source = tmp_path / "episodes"
    task_key = "robotwin_move_can_pot"
    for index, success in enumerate([True, False, False]):
        episode = source / f"env0_ep{index}"
        episode.mkdir(parents=True)
        (episode / "full_trajectory.mp4").write_bytes(b"mock-video")
        (episode / "episode.json").write_text(
            json.dumps(
                {
                    "task_key": task_key,
                    "task_description": "Move the can beside the pot.",
                    "success": success,
                }
            )
        )
    selected = tmp_path / "selected"
    prepare(str(source), str(selected), None, n_fail=2, n_success=1, use_copy=True)
    manifest = json.loads((selected / "selection_info.json").read_text())["tasks"][0]
    assert (manifest["n_success"], manifest["n_fail"]) == (1, 2)

    # Mock only the provider boundary: run the real discovery, prompts, parsing and output.
    requests = []

    def answer(system, user, videos):
        requests.append((system, user, videos))
        if "subgoal_progress rubric dimension" in system:
            return {
                "description": "Can movement",
                "anchors": {
                    "0.0": "Can untouched",
                    "0.5": "Can lifted",
                    "1.0": "Can beside pot",
                },
            }
        if "error point candidates" in system or "merging error point" in system:
            return {
                dim: [
                    {"description": "Visible error"},
                    {"description": "Visible error"},
                ]
                for dim in (
                    "environmental_constraints",
                    "motion_specification",
                    "interaction_quality",
                )
            }
        if "visual descriptions" in system:
            return {"can": "A small blue metal cylinder."}
        return {
            "objects": [{"name": "can", "type": "manipulable"}],
            "subtasks": [
                {
                    "name": "Move can",
                    "description": "Lift and move",
                    "end_state": "Beside pot",
                }
            ],
        }

    async def fake_openai(
        client, model, system, user, videos, *, temperature, max_tokens, extra_body
    ):
        assert extra_body == {"enable_thinking": False}
        return json.dumps(answer(system, user, videos))

    async def fake_gemini(
        api_base, api_key, model, system, user, videos, *, temperature, max_tokens
    ):
        return json.dumps(answer(system, user, videos))

    monkeypatch.setattr(gen, "_call_openai", fake_openai)
    monkeypatch.setattr(gen, "_call_gemini", fake_gemini)
    output = tmp_path / "rubric.json"
    args = gen.build_parser().parse_args(
        [
            "--eval_dir",
            str(selected),
            "--output",
            str(output),
            "--api_mode",
            api_mode,
            "--api_key",
            "unused-test-key",
        ]
    )
    args.extra_body = {"enable_thinking": False}
    asyncio.run(gen.run(args))
    result = json.loads(output.read_text())
    assert result["task_key"] == task_key
    assert result["objects"][0]["visual_description"] == "A small blue metal cylinder."
    assert list(result["dimensions"]["subgoal_progress"]["anchors"]) == [
        "0.0",
        "0.5",
        "1.0",
    ]
    for dim in (
        "environmental_constraints",
        "motion_specification",
        "interaction_quality",
    ):
        assert (
            len(result["dimensions"][dim]["points"]) == 1
        )  # Exact duplicates removed, no filling.
        assert result["dimensions"][dim]["points"][0]["id"]
    assert (
        len(requests) == 6
    )  # One success parse, progress, two failures, merge, visual aliases.
    assert len(json.loads((tmp_path / "rubric_trace.json").read_text())) == 6


def test_openai_provider_options_use_sdk_extra_body(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = asyncio.run(
        gen._call_openai(
            client,
            "judge",
            "system",
            "user",
            [str(video)],
            extra_body={"enable_thinking": False},
        )
    )
    assert result == '{"ok": true}'
    request = create.call_args.kwargs
    assert request["extra_body"] == {"enable_thinking": False}
    assert request["messages"][1]["content"][0]["video_url"]["url"].startswith(
        "data:video/mp4;base64,"
    )


def test_task_description_discovery_without_unpublished_defaults(tmp_path):
    assert gen._load_task_description("metaworld_button_press_topdown_v3").startswith(
        "Press a button"
    )
    assert gen._load_task_description("robotwin_move_can_pot") is None
    mapping = tmp_path / "tasks.json"
    mapping.write_text(json.dumps({"robotwin_move_can_pot": {"task": "Move the can."}}))
    assert (
        gen._load_task_description("robotwin_move_can_pot", str(mapping))
        == "Move the can."
    )
