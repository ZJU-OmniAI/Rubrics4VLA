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
  <p><a href="README.md">English</a></p>
  <p>机器人能否学会遵守指令中没有明说的物理约束？</p>
</div>

<a id="project-video"></a>

## 🎬 项目视频

https://github.com/user-attachments/assets/1c8937f6-47d1-4990-889c-d42afc6080e5

中文讲解 · 03:59 · [直接打开视频](https://github.com/user-attachments/assets/1c8937f6-47d1-4990-889c-d42afc6080e5) · [English narration · 03:37](README.md#project-video)
<br />1080p 下载 · [中文 MP4](assets/videos/rubrics4vla-zh.mp4) · [English MP4](assets/videos/rubrics4vla-en.mp4)

## 🌟 Overview

仅有成功与否的二元信号，无法说明机器人执行得是否安全、高效。对于已经取得明显进展、却在最后阶段失败的轨迹，这种信号也难以提供有效区分。

Rubrics4VLA 使用视觉语言模型（VLM）从执行视频中生成结构化反馈，评估任务进展、安全性、运动质量和交互质量，同时保留任务成功作为优化目标。

![Rubrics4VLA 方法概览](assets/figures/overview.png)

1. **初始化任务准则。** 对照成功和失败轨迹，为任务定义可观察的进展锚点与错误项。
2. **评估轨迹并训练。** VLM 按当前准则评估每段轨迹，再把结构化评分组合为 PPO 或 GRPO 的终止奖励。
3. **演化评分准则。** 跟踪仍然出现的错误，移除已变得少见的错误项，并加入新观察到的失败模式。

随着策略学会避免已有问题，新的失败可能成为主要障碍。Rubrics4VLA 会相应更新准则，使训练反馈持续关注尚未解决的行为。

## 📝 Abstract

Vision-Language-Action（VLA）模型通常依赖二元任务成功信号进行训练和评估。这类信号难以覆盖安全、平滑运动和稳定交互等隐含的物理要求，也无法区分接近完成的失败与几乎没有进展的尝试。Rubrics4VLA 是一种与策略架构和强化学习算法无关的多维轨迹评估及奖励构建框架，从任务成功、任务进展、安全性、运动质量和交互质量五个维度评估轨迹。视觉语言模型根据执行视频生成结构化任务准则，并据此识别进展锚点和可观察错误，再将判断聚合为强化学习使用的标量奖励。随着策略逐步改进，Rubrics4VLA 会依据近期错误触发统计和新出现的失败模式更新准则，让反馈持续聚焦于尚未解决的问题。

## 📊 Result

在仿真基准上，Rubrics4VLA 在保持或提升任务成功表现的同时减少碰撞和执行步数。LIBERO 的平均成功率保持不变，碰撞和执行步数分别减少 21.9% 和 6.1%。MetaWorld 的成功率提高 3.8 个百分点，碰撞减少 17.2%。RoboTwin 2.0 的成功率也有所提升，碰撞和执行步数分别减少 35.9% 和 10.3%。完整基准结果及真实机器人评估见论文 PDF。

## 🛠️ 复现指南

训练流程面向 Linux 与 NVIDIA GPU。仓库提供的安装脚本使用 Python 3.11.14。请从仓库根目录运行命令，并为所选基准单独创建环境。

### 1. 获取代码并安装一个基准环境

```bash
git clone https://github.com/ZJU-OmniAI/Rubrics4VLA.git
cd Rubrics4VLA
```

按需选择一种环境。不同基准使用的策略依赖有所不同。

**LIBERO 与 π₀**

```bash
bash src/RLinf/requirements/install.sh embodied --model openpi --env maniskill_libero --install-rlinf
source .venv/bin/activate
```

**MetaWorld 与 π₀.₅**

```bash
bash src/RLinf/requirements/install.sh embodied --model openpi --env metaworld --venv .venv-metaworld --install-rlinf
source .venv-metaworld/bin/activate
```

**RoboTwin 2.0 与 OpenVLA-OFT**

```bash
bash src/RLinf/requirements/install.sh embodied --model openvla-oft --env robotwin --venv .venv-robotwin --install-rlinf
source .venv-robotwin/bin/activate
(cd src/RoboTwin && bash script/_download_assets.sh)
```

RoboTwin 安装需要 CUDA Toolkit 和其中的 `nvcc`。仿真资产需单独下载。LIBERO 安装脚本会下载 ManiSkill 资产，OpenPI 安装脚本会下载其 tokenizer。

激活选定环境后，安装 VLM 与视频评分所需依赖：

```bash
python -m pip install -r src/RLinf/requirements/rubrics.txt
```

### 2. 准备策略检查点和 VLM 接口

请自行准备与基准、任务匹配的初始 SFT 策略检查点。比如 LIBERO-Goal 配置使用 π₀。

在环境变量中设置检查点路径和 VLM 接口。请勿把 API 凭据写入源码或配置文件。

```bash
export MODEL_PATH=/absolute/path/to/initial-sft-policy
export VLM_API_KEY=your-api-key
export VLM_API_BASE=https://your-vlm-compatible-endpoint
```

数据准备阶段会把筛选后的轨迹视频发送至所配置的 VLM 服务。请确认服务和账号支持所选基准使用的视频输入。下载的权重、仿真资产、生成准则和运行输出均保留在本地。

### 3. 从初始轨迹生成任务准则

以 LIBERO-Goal 为例，`prepare` 会先使用初始策略评估并采集轨迹，再筛选成功与失败回合，交由 VLM 生成任务准则。

```bash
python scripts/run.py prepare libero --suite goal
```

其他论文基准可使用以下选择参数生成准则：

```bash
python scripts/run.py prepare metaworld
python scripts/run.py prepare robotwin --task move_can_pot
```

默认采集两个 rollout epoch。轨迹视频和中间记录保存在 `results/initial/`，随后为当前配置中的每项任务在 `rubrics_configs/evolving/` 生成一个准则 JSON 文件（MetaWorld 的准则保存在其 `metaworld/` 子目录）。基于准则的训练需要这些文件。生成文件被排除在版本控制之外。如果初始轨迹中没有足够的成功样本和不同失败样本，可通过 `--epochs` 增加采集轮数。

可以先用 `--dry-run` 查看将执行的命令与路径，不启动仿真或调用 VLM：

```bash
python scripts/run.py prepare libero --suite goal --dry-run
```

### 4. 训练并评估策略

在与基准对应的环境中运行命令。开始准则训练前，确保配置要求的每项任务都已生成准则文件。

```bash
# 在 LIBERO-Goal 上训练
python scripts/run.py finetune libero --suite goal

# 将路径改为训练后、符合模型加载器要求的策略格式，再做评估
export MODEL_PATH=/absolute/path/to/trained-policy
python scripts/run.py inference libero --suite goal
```

其他论文基准请切换到对应环境，并使用以下命令：

```bash
# MetaWorld
python scripts/run.py finetune metaworld
export MODEL_PATH=/absolute/path/to/trained-metaworld-policy
python scripts/run.py inference metaworld

# RoboTwin 2.0，以 move_can_pot 为例
python scripts/run.py finetune robotwin --task move_can_pot
export MODEL_PATH=/absolute/path/to/trained-robotwin-policy
python scripts/run.py inference robotwin --task move_can_pot
```

论文中各基准使用的策略与强化学习算法如下：

- **LIBERO：** π₀ 与 PPO。通过 `--suite spatial`、`object`、`goal` 或 `long` 选择套件。
- **MetaWorld：** π₀.₅ 与 PPO。使用 `python scripts/run.py finetune metaworld`，评估时运行对应的 `inference` 命令。
- **RoboTwin 2.0：** OpenVLA-OFT 与 GRPO。通过 `--task move_can_pot`、`place_container_plate` 或 `place_empty_cup` 选择任务。

训练日志、检查点、评估视频和诊断记录默认写入 `results/` 下带时间戳的目录。设置 `RUBRICS_RESULTS_DIR` 可以指定其他本地输出位置。中断后可在 `finetune` 命令中添加 `--resume /path/to/run-or-checkpoint` 继续训练。启动前可先用 `--dry-run` 检查命令。

### 5. 直接评分与奖励消融

直接 VLM 奖励基线不使用任务专属准则，而是直接依据视频评分。请将其作为独立训练任务运行：

```bash
python scripts/run.py finetune libero --suite goal -- \
  rubrics.direct_vlm=true rubrics.evolving.enabled=false
```

代码也包含论文中的 LIBERO-Goal 距离、碰撞和步数奖励基线，对应配置为 `libero_goal_ppo_openpi_privileged_distance`、`libero_goal_ppo_openpi_privileged_collision` 和 `libero_goal_ppo_openpi_privileged_step`。例如，启动距离奖励基线：

```bash
bash src/RLinf/examples/embodiment/run_embodiment.sh \
  libero_goal_ppo_openpi_privileged_distance LIBERO
```

碰撞奖励基线使用对应的配置名称。步数奖励训练前，先根据初始策略回合记录计算并固定每个任务的参考步数。生成的配置文件已加入 Git 忽略列表：

```bash
python src/RLinf/toolkits/prepare_privileged_step_reference.py \
  /path/to/initial-policy/episodes.jsonl --fallback-steps 160 \
  --output src/RLinf/examples/embodiment/config/privileged_reward/libero_goal_reference.yaml

bash src/RLinf/examples/embodiment/run_embodiment.sh \
  libero_goal_ppo_openpi_privileged_step LIBERO "" \
  privileged_reward@env.train.privileged_reward=libero_goal_reference
```

这些基线使用相同的 LIBERO-Goal 环境和相匹配的策略。

训练后的直接评分可使用独立脚本。先创建 JSONL 清单，每行写入任务描述和对应视频路径。视频路径可相对于清单文件：

```json
{"task":"put the bowl on the plate","video":"episodes/episode_000.mp4"}
```

设置 `VLM_API_KEY` 和 `VLM_API_BASE` 后运行：

```bash
python scripts/vlm_eval/direct_score.py episodes.jsonl --model qwen3.7-plus --output results/direct-scores.json
```

评估产生的回合诊断可用本地脚本汇总。汇总文件和实验输出无需加入仓库：

```bash
python scripts/summarize_paper_diagnostics.py \
  --group goal=results/<run>/behavior_diagnostics/episodes.jsonl \
  --output results/goal-summary.json
```

## 许可

本项目采用 [Apache 2.0 许可证](LICENSE)。第三方代码来源及许可信息记录在 `UPSTREAM.md`。
