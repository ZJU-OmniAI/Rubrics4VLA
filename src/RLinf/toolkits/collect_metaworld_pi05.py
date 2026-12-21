"""Collect task-labelled pi0.5 SFT episodes through RLinf's Rubrics wrapper."""

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.envs.metaworld import MetaWorldBenchmark
from rlinf.envs.metaworld.metaworld_env import MetaWorldEnv
from rlinf.envs.wrappers.record_video import RecordVideo
from rlinf.utils.logging import get_logger

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "examples/embodiment/config"
logger = get_logger()


def write_json(path: Path, value: object) -> None:
    """Atomically persist JSON so interrupted collections keep a valid index."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_selection(records: list[dict]) -> dict:
    """Build the prepared-video format consumed by vlm_eval.video_utils."""
    tasks = {}
    for record in records:
        key = record["task_key"]
        task = tasks.setdefault(
            key,
            {
                "task_key": key,
                "task_id": record["task_id"],
                "task_description": record["task_description"],
                "dir_name": key,
                "videos": [],
            },
        )
        task["videos"].append(
            {
                "fname": Path(record["video_path"]).name,
                "relpath": record["video_path"],
                "trial": record["trial_id"],
                "success": record["success_once"],
                "task_id": record["task_id"],
            }
        )
    return {"tasks": list(tasks.values())}


def model_config(args: argparse.Namespace):
    """Resolve the model defaults, including action chunks and denoise steps."""
    base = OmegaConf.load(CONFIG_DIR / "model/pi0_5.yaml")
    experiment = OmegaConf.load(
        CONFIG_DIR / "metaworld_50_ppo_openpi_pi05_rubrics.yaml"
    )
    config = OmegaConf.merge(
        {"actor": {"model": base}},
        experiment,
        {"actor": {"model": {"model_path": str(args.model_path)}}},
    )
    if getattr(args, "no_value_head", False):
        config.actor.model.add_value_head = False
        config.actor.model.openpi.add_value_head = False
    return OmegaConf.create(OmegaConf.to_container(config.actor.model, resolve=True))


def environment_config(args: argparse.Namespace, count: int):
    """Configure capture and exact success boundaries for collection."""
    return OmegaConf.merge(
        OmegaConf.load(CONFIG_DIR / "env/metaworld_50.yaml"),
        {
            "total_num_envs": count,
            "seed": args.seed,
            "is_eval": False,
            "auto_reset": False,
            "ignore_terminations": False,
            "enable_behavior_collision_info": True,
            "max_episode_steps": args.max_steps,
            "max_steps_per_rollout_epoch": args.max_steps,
            "init_params": {"egl_device_id": args.egl_device_id},
            "video_cfg": {
                "save_video": False,
                "info_on_video": False,
                "video_base_dir": str(args.output),
                "fps": 25,
                "rubrics_capture": {
                    "enabled": True,
                    "source": "artifact_frames",
                    "fps": 25,
                    "camera_height": 480,
                    "camera_width": 480,
                    "native_resolution_required": True,
                    "max_episode_frames": args.max_steps + 1,
                    "frame_stride": 1,
                    "strip_from_obs": True,
                },
            },
        },
    )


def collect_batch(
    model, args: argparse.Namespace, jobs: list[tuple[int, int]]
) -> list[dict]:
    """Run one batch, keeping each clip only through its first real boundary."""
    count = len(jobs)
    cfg = environment_config(args, count)
    raw = MetaWorldEnv(cfg, count, 0, 1, None)
    env = RecordVideo(raw, cfg.video_cfg)
    records = []
    if args.append:
        for metadata_path in sorted(args.output.glob("metaworld_*/trial_*.json")):
            try:
                records.append(json.loads(metadata_path.read_text()))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    f"Skipping unreadable existing metadata {metadata_path}: {exc}"
                )
    trajectories = [[] for _ in jobs]
    training_images = [[] for _ in jobs]
    ended = np.zeros(count, dtype=bool)
    try:
        reset_ids = np.array(
            [
                task * raw.task_num_trials + trial % raw.task_num_trials
                for task, trial in jobs
            ]
        )
        obs, _ = env.reset(reset_state_ids=reset_ids)
        started = time.monotonic()
        for step in range(args.max_steps):
            if step % model.config.action_chunk == 0:
                active = np.flatnonzero(~ended)
                policy_obs = {
                    "main_images": obs["main_images"][active],
                    "states": obs["states"][active],
                    "task_descriptions": [obs["task_descriptions"][i] for i in active],
                    "wrist_images": None,
                    "extra_view_images": None,
                }
                with torch.inference_mode():
                    predicted, _ = model.predict_action_batch(
                        policy_obs, mode=args.mode, compute_values=False
                    )
                predicted = (
                    torch.as_tensor(predicted, dtype=torch.float32).detach().cpu()
                )
                if not torch.isfinite(predicted).all():
                    raise RuntimeError("Policy produced non-finite actions")
                plan = torch.zeros((count, model.config.action_chunk, 4))
                plan[active] = predicted[:, : model.config.action_chunk, :4]
            action = plan[:, step % model.config.action_chunk].clone()
            action[ended] = 0
            previous_state = obs["states"].numpy().copy()
            if args.save_sft:
                for i in np.flatnonzero(~ended):
                    training_images[i].append(
                        obs["main_images"][i].cpu().numpy().copy()
                    )
            obs, reward, terminated, truncated, info = env.step(action)
            if "collision_control_steps" not in info:
                raise RuntimeError(
                    "Collision detector did not return coverage information"
                )
            for i in np.flatnonzero(~ended):
                trajectories[i].append(
                    {
                        "state": previous_state[i].tolist(),
                        "action": action[i].tolist(),
                        "reward": float(reward[i]),
                        "success": bool(info["success"][i]),
                        "terminated": bool(terminated[i]),
                        "truncated": bool(truncated[i]),
                    }
                )
            for clip in env.pop_completed_episode_clips():
                i = int(clip["env_id"])
                if ended[i]:
                    raise RuntimeError("Duplicate clip for a completed environment")
                ended[i] = True
                task_id, trial = jobs[i]
                env_trial = trial % raw.task_num_trials
                if (
                    int(clip["task_id"]) != task_id
                    or int(clip["trial_id"]) != env_trial
                ):
                    raise RuntimeError(
                        "Clip task/trial metadata does not match its episode"
                    )
                record = {k: v for k, v in clip.items() if k != "frames"}
                record["env_trial_id"] = env_trial
                record["trial_id"] = trial
                success = bool(record["success_once"])
                if success != any(t["success"] for t in trajectories[i]):
                    raise RuntimeError(
                        "Clip success disagrees with environment success"
                    )
                folder = args.output / record["task_key"]
                folder.mkdir(parents=True, exist_ok=True)
                video = (
                    folder
                    / f"trial_{trial:03d}_{'success' if success else 'failure'}.mp4"
                )
                if video.exists():
                    raise FileExistsError(f"Refusing to overwrite {video}")
                frames = np.asarray(clip["frames"])
                imageio.mimwrite(
                    video, frames, fps=record["fps"], codec="libx264", quality=8
                )
                record.update(
                    {
                        "task_name": raw.env_names_all[task_id],
                        "video_path": str(video.relative_to(args.output)),
                        "steps": len(trajectories[i]),
                        "trajectory": trajectories[i],
                        "model_path": str(args.model_path),
                        "policy_mode": args.mode,
                        "noise_method": model.config.noise_method,
                        "num_denoise_steps": model.config.num_steps,
                        "action_chunk": model.config.action_chunk,
                        "policy_seed": args.seed,
                        "trial_semantics": "trial_id is the unique collection index; env_trial_id cycles through MetaWorld reset slots 0..9",
                        "collision_detector_enabled": True,
                        "collision_definition": "metaworld_forbidden_robot_contact_v1",
                    }
                )
                if args.save_sft:
                    training_path = video.with_suffix(".npz")
                    np.savez_compressed(
                        training_path,
                        images=np.stack(training_images[i]),
                        states=np.asarray(
                            [t["state"] for t in trajectories[i]], dtype=np.float32
                        ),
                        actions=np.asarray(
                            [t["action"] for t in trajectories[i]], dtype=np.float32
                        ),
                    )
                    record["sft_data_path"] = str(
                        training_path.relative_to(args.output)
                    )
                    record["sft_alignment"] = "pre_action_observation_t_action_t"
                write_json(video.with_suffix(".json"), record)
                records.append(record)
                logger.info(
                    f"Saved {record['task_key']} trial={trial} success={success} steps={record['steps']}"
                )
            if ended.all():
                break
            if (step + 1) % 25 == 0:
                logger.info(
                    f"Batch step={step + 1} completed={ended.sum()}/{count} elapsed={time.monotonic() - started:.1f}s"
                )
        if not ended.all():
            raise RuntimeError(
                f"Missing completed clips: {np.flatnonzero(~ended).tolist()}"
            )
    finally:
        env.close()
        raw.env.close()
    return records


def main() -> None:
    """Collect MT50 episodes with a single policy and save an offline VLM index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path", type=Path, default=ROOT / "model/RLinf-Pi05-MetaWorld-SFT"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--egl-device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-value-head",
        action="store_true",
        help="Load an SFT policy checkpoint saved without a critic head",
    )
    parser.add_argument(
        "--save-sft",
        action="store_true",
        help="Save lossless, pre-action policy images, states and actions",
    )
    parser.add_argument(
        "--mode",
        choices=("train", "eval"),
        default="train",
        help="train enables FlowSDE sampling without updating weights; eval uses the evaluation sampler",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="append new trial IDs to an existing output directory",
    )
    parser.add_argument("--start-trial", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.trials <= 10 or min(args.batch_size, args.max_steps) < 1:
        parser.error("trials must be 1..10; batch-size/max-steps must be positive")
    if (
        not args.task_ids
        or any(t < 0 or t >= 50 for t in args.task_ids)
        or len(set(args.task_ids)) != len(args.task_ids)
    ):
        parser.error("task-ids must be distinct MT50 indices in 0..49")
    args.output = args.output.resolve()
    args.model_path = args.model_path.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.append:
        parser.error("output is non-empty; pass --append to extend existing samples")
    os.environ.setdefault("MUJOCO_GL", "egl")
    mp.set_start_method("spawn", force=True)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run with host GPU access, outside a device-restricted sandbox."
        )
    from rlinf.models.embodiment.openpi import get_model

    config = model_config(args)
    write_json(
        args.output / "model_config.json", OmegaConf.to_container(config, resolve=True)
    )
    logger.info("Loading pi0.5 SFT on CUDA")
    model = get_model(config).to("cuda").eval()
    records = []
    requested_jobs = [
        (task, trial)
        for trial in range(args.start_trial, args.start_trial + args.trials)
        for task in args.task_ids
    ]
    completed_jobs = {
        (int(record["task_id"]), int(record["trial_id"])) for record in records
    }
    jobs = [job for job in requested_jobs if job not in completed_jobs]
    if not jobs:
        logger.info("All requested task/trial episodes already exist")
        return
    new_records = 0
    for start in range(0, len(jobs), args.batch_size):
        batch_records = collect_batch(
            model, args, jobs[start : start + args.batch_size]
        )
        records.extend(batch_records)
        new_records += len(batch_records)
        write_json(args.output / "selection_info.json", build_selection(records))
        successes = sum(r["success_once"] for r in records)
        summary = {
            "episodes": len(records),
            "successes": successes,
            "failures": len(records) - successes,
            "tasks_collected": len({r["task_key"] for r in records}),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "policy_mode": args.mode,
            "max_steps": args.max_steps,
            "tasks_missing_success": [
                name
                for name in MetaWorldBenchmark("metaworld_50").get_env_names()
                if not any(
                    r["task_name"] == name and r["success_once"] for r in records
                )
            ],
        }
        write_json(args.output / "summary.json", summary)
        logger.info(
            f"Progress new={new_records}/{len(jobs)}, stored={len(records)}: "
            f"{successes} success, {len(records) - successes} failure"
        )


if __name__ == "__main__":
    main()
