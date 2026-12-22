<div align="center">
  <img src="assets/figures/logo.png" alt="Rubrics4VLA" width="64" />
  <h1>Rubrics4VLA: Shaping Safer and More Reliable VLA Trajectories with Evolving Rubrics</h1>
  <p>Qiuting Yu<sup>1</sup>, Miao Pan<sup>1</sup>, Jiarun Li<sup>1</sup>, Kaili Liu<sup>2</sup>, Sicheng He<sup>1</sup>, Tao Zhang<sup>1</sup>,<br />Jintao Chen<sup>1</sup>, Yongliang Shen<sup>1</sup>, Xuhong Zhang<sup>1</sup>, Wenqi Zhang<sup>1</sup></p>
  <p><sup>1</sup>Zhejiang University &nbsp; <sup>2</sup>Xidian University</p>
  <p>
    <a href="https://zju-omniai.github.io/Rubrics4VLA/" title="Project Page"><img src="https://img.shields.io/badge/-Project_Page-1A73E8?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Project Page"></a>
    <a href="assets/paper/Rubrics4VLA.pdf" title="Paper PDF"><img src="https://img.shields.io/badge/Paper-PDF-B31B1B?style=for-the-badge" alt="Paper PDF"></a>
    <a href="https://zju-omniai.github.io/Rubrics4VLA/#cite" title="BibTeX"><img src="https://img.shields.io/badge/Cite-BibTeX-428742?style=for-the-badge" alt="Cite BibTeX"></a>
  </p>
  <p><a href="README.zh-CN.md">简体中文</a></p>
  <p>Can a robot learn the physical constraints left implicit in an instruction?</p>
</div>

<a id="project-video"></a>

## 🎬 Project Video

https://github.com/user-attachments/assets/af8194da-53db-4d1f-ae88-2474f541fe36

English narration · 03:37 · [Open video directly](https://github.com/user-attachments/assets/af8194da-53db-4d1f-ae88-2474f541fe36) · [中文讲解 · 03:59](README.zh-CN.md#project-video)
<br />1080p downloads · [English MP4](assets/videos/rubrics4vla-en.mp4) · [中文 MP4](assets/videos/rubrics4vla-zh.mp4)

## 🌟 Overview

A binary success signal does not tell us whether a robot acted safely or efficiently. It also gives little guidance when a trajectory makes substantial progress but fails near the final step.

Rubrics4VLA uses a vision-language model (VLM) to turn execution videos into structured feedback. The framework covers task progress, safety, motion quality, and interaction quality, while retaining task success as the objective.

![Rubrics4VLA overview](assets/figures/overview.png)

1. **Initialize task rubrics.** Compare successful and failed rollouts to define observable progress anchors and error items for each task.
2. **Score trajectories and train.** The VLM assesses each rollout against the current rubric. The structured scores are combined into a terminal reward for PPO or GRPO.
3. **Evolve rubrics.** Track which errors remain, retire those that become rare, and add newly observed failure modes.

As a policy learns to avoid one failure, another can become the main obstacle. Rubrics4VLA updates the criteria to keep training feedback focused on the unresolved behaviors.

## 📝 Abstract

Vision-language-action (VLA) models are commonly trained and evaluated with a binary task-success signal. This signal overlooks implicit physical requirements, including safe and smooth motion and stable object interaction, and cannot distinguish near-complete failures from attempts with little progress. Rubrics4VLA is a policy- and algorithm-agnostic framework for multidimensional trajectory assessment and reward construction. It evaluates success, task progress, safety, motion quality, and interaction quality. A vision-language model creates structured, task-specific rubrics and uses them to identify progress anchors and observable errors in execution videos. These judgments are aggregated into a scalar reward for reinforcement learning. As policies improve, Rubrics4VLA updates the rubrics using recent error-trigger statistics and newly observed failure modes, keeping feedback focused on unresolved behaviors.

## 📊 Result

Across the simulated benchmarks, Rubrics4VLA maintains or improves task success while reducing collisions and execution steps. On LIBERO, average success is maintained while collisions and execution steps fall by 21.9% and 6.1%. On MetaWorld, success rises by 3.8 percentage points, with 17.2% fewer collisions. On RoboTwin 2.0, success also improves, with collisions and execution steps reduced by 35.9% and 10.3%. The paper PDF reports the full benchmark results and real-robot evaluation.

## 🛠️ Reproduction Guide

The training workflow is designed for Linux with NVIDIA GPUs. The provided installer uses Python 3.11.14. Run commands from the repository root, and create a separate environment for the benchmark you plan to run.

### 1. Get the code and install one benchmark environment

```bash
git clone https://github.com/ZJU-OmniAI/Rubrics4VLA.git
cd Rubrics4VLA
```

Choose one setup. These environments use different policy dependencies.

**LIBERO with π₀**

```bash
bash src/RLinf/requirements/install.sh embodied --model openpi --env maniskill_libero --install-rlinf
source .venv/bin/activate
```

**MetaWorld with π₀.₅**

```bash
bash src/RLinf/requirements/install.sh embodied --model openpi --env metaworld --venv .venv-metaworld --install-rlinf
source .venv-metaworld/bin/activate
```

**RoboTwin 2.0 with OpenVLA-OFT**

```bash
bash src/RLinf/requirements/install.sh embodied --model openvla-oft --env robotwin --venv .venv-robotwin --install-rlinf
source .venv-robotwin/bin/activate
(cd src/RoboTwin && bash script/_download_assets.sh)
```

The RoboTwin installer requires the CUDA Toolkit, including `nvcc`. The simulator asset download is separate from the code checkout. The LIBERO installer downloads the ManiSkill assets, and the OpenPI installer downloads its tokenizer.

With the selected environment active, install the VLM and video-scoring dependencies:

```bash
python -m pip install -r src/RLinf/requirements/rubrics.txt
```

### 2. Provide a policy checkpoint and VLM access

Supply a task-matched initial SFT policy checkpoint. For example, the LIBERO-Goal configuration uses π₀.

Set the checkpoint path and VLM endpoint in the environment. Do not put API credentials in source files or configuration files.

```bash
export MODEL_PATH=/absolute/path/to/initial-sft-policy
export VLM_API_KEY=your-api-key
export VLM_API_BASE=https://your-vlm-compatible-endpoint
```

The preparation stage sends selected rollout videos to the configured VLM provider. Check that your provider and account support the video input used by the selected benchmark. Keep downloaded weights, simulator assets, generated rubrics, and run outputs on your own machine.

### 3. Prepare task rubrics from initial rollouts

For LIBERO-Goal, `prepare` evaluates the initial policy, selects successful and failed episodes, and asks the VLM to create the task rubrics.

```bash
python scripts/run.py prepare libero --suite goal
```

Use these selectors to prepare the other paper setups:

```bash
python scripts/run.py prepare metaworld
python scripts/run.py prepare robotwin --task move_can_pot
```

By default, the launcher collects two rollout epochs. It writes rollout videos and intermediate records under `results/initial/`, then writes one rubric JSON per configured task under `rubrics_configs/evolving/` (MetaWorld rubrics are in its `metaworld/` subdirectory). These generated task files are required for rubric-based training and are excluded from version control. If the initial rollouts do not contain suitable successes and distinct failures, collect more with `--epochs`.

Use `--dry-run` to inspect the command and planned paths without starting simulation or calling the VLM:

```bash
python scripts/run.py prepare libero --suite goal --dry-run
```

### 4. Train and evaluate a policy

Run the following commands in the environment matching the chosen benchmark. Training requires the generated rubric file for every task listed by that experiment configuration.

```bash
# Train on LIBERO-Goal
python scripts/run.py finetune libero --suite goal

# Point inference to the trained policy in the format expected by its model loader
export MODEL_PATH=/absolute/path/to/trained-policy
python scripts/run.py inference libero --suite goal
```

For the other paper benchmarks, switch to the matching environment and use these commands:

```bash
# MetaWorld
python scripts/run.py finetune metaworld
export MODEL_PATH=/absolute/path/to/trained-metaworld-policy
python scripts/run.py inference metaworld

# RoboTwin 2.0, shown with move_can_pot
python scripts/run.py finetune robotwin --task move_can_pot
export MODEL_PATH=/absolute/path/to/trained-robotwin-policy
python scripts/run.py inference robotwin --task move_can_pot
```

The paper uses the following policy and algorithm for each benchmark:

- **LIBERO:** π₀ with PPO. Select `--suite spatial`, `object`, `goal`, or `long`.
- **MetaWorld:** π₀.₅ with PPO. Use `python scripts/run.py finetune metaworld` and the matching `inference` command.
- **RoboTwin 2.0:** OpenVLA-OFT with GRPO. Select `--task move_can_pot`, `place_container_plate`, or `place_empty_cup`.

Training logs, checkpoints, evaluation videos, and diagnostics are written to a timestamped directory under `results/`. Set `RUBRICS_RESULTS_DIR` to choose a different local output directory. To continue an interrupted run, pass `--resume /path/to/run-or-checkpoint` to `finetune`. Use `--dry-run` to verify any launcher command before starting a run.

### 5. Direct scoring and reward ablations

The direct-VLM-reward baseline scores the video without task-specific rubrics. Run it as a separate training job:

```bash
python scripts/run.py finetune libero --suite goal -- \
  rubrics.direct_vlm=true rubrics.evolving.enabled=false
```

The paper's LIBERO-Goal distance, collision, and step-reward baselines are also included. Their configurations are `libero_goal_ppo_openpi_privileged_distance`, `libero_goal_ppo_openpi_privileged_collision`, and `libero_goal_ppo_openpi_privileged_step`. Start a run with:

```bash
bash src/RLinf/examples/embodiment/run_embodiment.sh \
  libero_goal_ppo_openpi_privileged_distance LIBERO
```

Use the corresponding configuration name for the collision variant. Before the step-reward run, calculate and fix the per-task reference steps from initial-policy episodes. The generated configuration is git-ignored:

```bash
python src/RLinf/toolkits/prepare_privileged_step_reference.py \
  /path/to/initial-policy/episodes.jsonl --fallback-steps 160 \
  --output src/RLinf/examples/embodiment/config/privileged_reward/libero_goal_reference.yaml

bash src/RLinf/examples/embodiment/run_embodiment.sh \
  libero_goal_ppo_openpi_privileged_step LIBERO "" \
  privileged_reward@env.train.privileged_reward=libero_goal_reference
```

These baselines require the same LIBERO-Goal environment and a task-matched policy.

For post-training direct evaluation, create a JSONL manifest with one task and video path per line. Video paths may be relative to the manifest:

```json
{"task":"put the bowl on the plate","video":"episodes/episode_000.mp4"}
```

Set `VLM_API_KEY` and `VLM_API_BASE`, then run:

```bash
python scripts/vlm_eval/direct_score.py episodes.jsonl --model qwen3.7-plus --output results/direct-scores.json
```

For the rollout diagnostics produced by an evaluation, the local summarizer can combine episode JSONL files without adding result tables or run artifacts to the repository:

```bash
python scripts/summarize_paper_diagnostics.py \
  --group goal=results/<run>/behavior_diagnostics/episodes.jsonl \
  --output results/goal-summary.json
```

## License

Released under the [Apache 2.0 license](LICENSE). Third-party source and license information is recorded in `UPSTREAM.md`.
