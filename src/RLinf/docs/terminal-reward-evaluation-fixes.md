# Terminal reward and evaluation boundary fixes

These fixes cover the LIBERO terminal reward, RoboTwin evaluation episode boundaries, and reset-to-terminal target progress. They do not change the rubric scoring formula, rubric contents, or paper text.

## Terminal reward

The rubric processor replaces all reward entries in a scored episode's terminal action chunk before placing the rubric reward in its last position. This prevents an earlier binary success bonus inside the same chunk from being added during chunk-level reduction. Unscored chunks, other environments, and existing fallback selection are unchanged.

For example, an original chunk `[0, 1, 0, 0, 0]` with rubric reward `0.6` becomes `[0, 0, 0, 0, 0.6]`, with total `0.6` rather than `1.6`.

## RoboTwin evaluation boundaries and Steps

`RoboTwinEnv.chunk_step()` now returns `(observations, rewards, terminations, truncations, episode_ends, infos)`, the six-element interface already supported by EnvWorker and RecordVideo. `episode_ends` preserves real success/truncation before `ignore_terminations` masks the outer termination flags. Each environment emits this boundary once until reset, including partial resets.

The diagnostics recorder closes a successful episode at that boundary and ignores later padded chunks until the outer reset. With 25 actions per chunk and success in the first chunk, Steps is 25 rather than the outer horizon of 200. Failed episodes still run to their configured horizon. Initial/final states remain associated with the completed episode even when it immediately auto-resets.

**Resolution:** Steps retains the existing policy-action unit and RoboTwin's chunk-end boundary. The simulator interpolates a whole action chunk through TOPP and may stop inside that interpolation; this change does not invent a mapping from physics-control ticks to individual policy waypoints. Thus the terminal chunk is counted as a full chunk (25 actions in the paper configurations), and Steps is not an exact physics-tick count. No post-success chunks are counted.

## Initial target-to-goal distance

When object diagnostics are enabled, LIBERO saves initial target and goal positions after the final reset-settling step, before the first policy action. RoboTwin saves them after reset, before its first action chunk. Per-environment snapshots survive partial resets of other environments.

The environments emit `initial_target_position` and `initial_goal_position` in diagnostics info. The recorder retains them once per episode, separately from the post-action position stream, and includes them in exported NPZ traces. The progress metric uses the reset distance minus the final distance. For initial distance 1.0, first sampled distance 0.8, and final distance 0.2, progress is 0.8 rather than 0.6.

Keeping the reset positions separate avoids changing the alignment of existing target/gripper jitter traces. Legacy external traces without explicit initial positions continue to use their first supplied positions; environments without a resolvable target or goal still have unavailable distance metrics.

## CPU regression checks

Run the suites separately because existing episode-video tests install import stubs:

```bash
python -m pytest -p no:cacheprovider tests/unit_tests/test_episode_boundary_fixes.py -q
python -m pytest -p no:cacheprovider tests/test_episode_video_logger.py -q
python -m pytest -p no:cacheprovider tests/unit_tests/test_behavior_diagnostics.py -q
```

The new checks exercise the actual environment-wrapper, reward-processor, and recorder methods with CPU simulator doubles. They cover every binary-success position in a five-action terminal chunk, unaffected rewards elsewhere, reset snapshots, partial resets, immediate auto-reset, ignored termination, failed-episode truncation, and persisted initial positions. They do not launch a physics simulator, GPU training, or a paid VLM API.
