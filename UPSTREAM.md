# Upstream provenance and contribution boundaries

Rubrics4VLA is a derivative of [RLinf](https://github.com/RLinf/RLinf), not a replacement attribution for it.

- **Verified RLinf base:** `cecb589dc1deee68bf172b44931a1f04db4cf35e`, committed 2026-03-20, “fix: make adoption logo in good order (#917)”. Its identity was checked against the official GitHub commit API.
- **First Rubrics4VLA import:** `7509901285d31a2263311d7229899860c1d1facc`, whose parent is that base.
- **Pre-alignment project snapshot:** `a5b2c85ab13985ee976dda8b7c241918efce165d`.
- **License:** the original RLinf Apache-2.0 text and copyright headers are retained. Changed upstream source files carry a Rubrics4VLA modification notice.

The existing history retains upstream authorship. A source-only export also preserves attribution through these pins, original headers, archived upstream documents, and file manifests. Do not describe a history-free export as original authorship of all contained code.

## File-level evidence

[upstream.lock.json](scripts/release/provenance/upstream.lock.json) records source repositories and comparison revisions. [upstream_blobs.json](scripts/release/provenance/upstream_blobs.json) contains Git blob IDs from those source trees. [files.json](scripts/release/provenance/files.json) records each released file's origin, relationship to the comparison tree, and current SHA-256. Regenerate it with `python scripts/release/provenance.py` after modifications.

`unchanged` means byte-identical to the upstream blob; `modified` means the path exists upstream with different bytes; `project-added` means absent from the RLinf comparison tree. The latter is a repository-diff classification, not proof of exclusive authorship. Third-party copies are classified separately even though they were added after the RLinf base.

## Rubrics4VLA implementation

The project adds `src/RLinf/rlinf/algorithms/rewards/rubrics/`, `model/`, `scripts/`, `utils/`, `data/libero_task_objects/`, trajectory artifacts and behavior diagnostics, corresponding tests, and experiment configurations. It modifies actor/environment rollout communication, video recording, runners, environment adapters, and related infrastructure to insert the terminal reward and collect diagnostics. `scripts/release/provenance/files.json` is the complete file-level boundary; this paragraph is only an orientation.

PPO/GRPO loss and advantage implementations and the main policy backbones remain attributed to RLinf and their original authors. The paper's RL contribution is the reward interface and rubric evolution, not a new optimizer or base VLA architecture. Retained CALVIN and other non-paper task configurations are compatibility examples outside the paper's reported benchmark scope. Internal development notes, local-run recipes and historical rubric snapshots are excluded from the public source.

## Bundled environments

The simulator snapshots live under `src/`. The manifest compares each file with its original path in the upstream tree.

- **LIBERO:** compared to RLinf/LIBERO `0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7`. Before this release's attribution edits, 1,115 of 1,116 bundled files matched byte-for-byte; the remaining source change was `libero/libero/envs/bddl_base_domain.py`. The upstream `.gitignore` was not copied. This is strong snapshot evidence, not a recovered `.git` revision.
- **RoboTwin:** compared to RLinf/RoboTwin `8f0813a9acd8de413de01e14bec23510016dddb8`. 727 of 731 bundled files matched; changes were in `envs/_base_task.py`, `envs/camera/camera.py`, `envs/robot/robot.py`, and `robotwin/envs/vector_env.py`. Three upstream revisions tie under the included-file comparison; all are recorded in the lock file. The exact checkout revision cannot be determined from the copied tree alone. Four omitted upstream text files were restored. The camera adapter now also supports native 512×512 judge frames.

These environment snapshots come from RLinf integration forks of the original projects. They are third-party components, not Rubrics4VLA's original simulator implementations. See [the third-party notices](#notices) for licenses and source links.

The public `src/RLinf/examples/` YAML set is intentionally restricted to rubric experiment entrypoints and their shared Hydra dependencies. Original RLinf documentation is retained for attribution and architecture reference; its full example configuration catalog is not part of this reduced release.

<a id="notices"></a>

## Third-party notices

| Component | Included location | Source and license |
|---|---|---|
| RLinf | `src/RLinf/`, inherited examples, tests, tools, docs and requirements | [RLinf](https://github.com/RLinf/RLinf), [Apache-2.0](LICENSE), original author notices retained |
| LIBERO, RLinf integration fork | `src/libero/` | [Original LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [RLinf fork](https://github.com/RLinf/LIBERO), [MIT](src/libero/LICENSE), Copyright 2023 Lifelong Robot Learning |
| RoboTwin 2.0, RLinf integration fork | `src/RoboTwin/` | [Original RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), [RLinf fork](https://github.com/RLinf/RoboTwin), [MIT](src/RoboTwin/LICENSE), Copyright 2025 Tianxing Chen (陈天行); RLinf integration credited in project documentation |

The copied RoboTwin snapshot omitted its original license. This release restores the [official project's MIT license](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE), Git blob `5f0a83b75f7b8fa2828766c65dea5ee8d4eedb1f`. RLinf integration changes remain credited to their contributors. The preceding section records the snapshot comparison.

Original copyright headers, embedded attribution and per-file notices are retained. RLinf itself integrates implementations from other projects; those existing notices are not replaced by the Rubrics4VLA notices.

Policies, model checkpoints, datasets, and large simulator assets installed separately are not relicensed by this repository. Refer to their originating repositories or model/dataset cards for their own terms. LIBERO's upstream license distinguishes its MIT code license from its dataset terms.
