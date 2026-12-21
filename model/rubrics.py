"""
Rubric utilities: loading, prompt building, and response parsing.

Supports both classic (anchor-based) and evolved (error-point-based) rubric formats.
"""

import glob
import json
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Mapping, Sequence

PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text())
DIRECT_SCORE_DIMENSIONS = ("task_progress", "safety", "motion_quality", "interaction_quality")
DIRECT_SCORE_VALUES = (0, 0.33, 0.67, 1)
DIMENSION_DESCRIPTIONS = {
    "environmental_constraints": (
        "Visible safety and scene-constraint violations, including self-collisions "
        "and collisions with non-target objects that create physical risks which could otherwise be avoided."
    ),
    "motion_specification": (
        "Visible arm-motion quality problems involving smoothness, trajectory "
        "continuity, and path efficiency, including unnecessary detours, repeated "
        "corrections, and oscillatory motion."
    ),
    "interaction_quality": (
        "Visible robot-object interaction problems, including grasp locations "
        "or gripper configurations that do not suit the object's affordances, "
        "inaccurate target alignment, and improper placement."
    ),
}


def _parse_json_object(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("Judge response must be text")
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1)
        text = re.sub(r"\s*```$", "", text, count=1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Judge response does not contain a JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Judge response must be a JSON object")
    return value


def render_prompt(stage: str, **inputs: object) -> tuple[str, str]:
    """Replace only uppercase placeholders; literal JSON braces stay intact."""
    def replace(match):
        key = match.group(1)
        if key not in inputs:
            raise ValueError(f"missing prompt input: {key}")
        value = inputs[key]
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return PROMPTS[stage]["system"], re.sub(r"\{([A-Z][A-Z_]+)\}", replace, PROMPTS[stage]["user"])


def scene_context(objects: Sequence[dict]) -> str:
    """A.3: static is task-relative; background objects are constraints, not entries."""
    return (json.dumps(list(objects), ensure_ascii=False)
            + "\nstatic means the object must not be manipulated or moved in this task."
            + "\nBackground objects not named in the task are non-manipulable scene constraints;"
            + " do not add them to the extracted object list or disturb them.")


def validate_direct_scores(raw: Mapping[str, object]) -> dict[str, float]:
    if not isinstance(raw, Mapping) or raw.keys() != set(DIRECT_SCORE_DIMENSIONS):
        raise ValueError("direct scoring requires exactly the four dimension keys")
    scores = {}
    for dimension in DIRECT_SCORE_DIMENSIONS:
        value = raw[dimension]
        if type(value) not in (int, float) or value not in DIRECT_SCORE_VALUES:
            raise ValueError(f"{dimension} must be a JSON number in {{0, 0.33, 0.67, 1}}")
        scores[dimension] = float(value)
    return scores


def direct_score_mean(scores: Mapping[str, float]) -> float:
    """Post-training VLM score for a single trajectory, before dataset averaging."""
    return sum(validate_direct_scores(scores).values()) / 4


def direct_vlm_reward(success: float, scores: Mapping[str, float]) -> float:
    """Training baseline: one fifth each for environment success and four VLM scores."""
    if success not in (0, 1):
        raise ValueError("success must be the binary environment signal")
    return (success + sum(validate_direct_scores(scores).values())) / 5


def paper_judge_prompt(task, rubric):
    dims = rubric["dimensions"]
    progress = dims["subgoal_progress"]
    # Older release seeds use an unnamed background category.
    objects = [item for item in rubric.get("objects", [])
               if not (item.get("name") == "other" and item.get("type") == "static")]
    return render_prompt(
        "judge", TASK_DESCRIPTION=task,
        OBJECT_VISUAL_DESCRIPTIONS=scene_context(objects),
        PROGRESS_DESCRIPTION=progress.get("description", "Task progress"),
        PROGRESS_ANCHORS=progress["anchors"],
        SAFETY_ERROR_ITEMS=dims["environmental_constraints"]["points"],
        MOTION_ERROR_ITEMS=dims["motion_specification"]["points"],
        INTERACTION_ERROR_ITEMS=dims["interaction_quality"]["points"],
    )


EVOLVED_PROGRESS_DIM = "subgoal_progress"
EVOLVED_ERROR_DIMS = (
    "environmental_constraints",
    "motion_specification",
    "interaction_quality",
)
SCORE_KEYS = [
    EVOLVED_PROGRESS_DIM,
    *EVOLVED_ERROR_DIMS,
]
ERROR_POINT_SCORING_ZERO_ON_ANY = "zero_on_any"
ERROR_POINT_SCORING_FIXED_DEDUCT = "fixed_deduct"
ERROR_POINT_SCORING_EVEN_SPLIT = "even_split"
ERROR_POINT_SCORING_MODES = {
    ERROR_POINT_SCORING_ZERO_ON_ANY,
    ERROR_POINT_SCORING_FIXED_DEDUCT,
    ERROR_POINT_SCORING_EVEN_SPLIT,
}
DEFAULT_ERROR_POINT_SCORING = {
    "mode": ERROR_POINT_SCORING_ZERO_ON_ANY,
    "deduct_per_error": 0.5,
}
DIMENSION_SELECTION_KEY = "enabled_dimensions"
DIMENSION_DISABLED_KEY = "disabled_dimensions"
# Paper Eq. (1): equal weight for success and every enabled rubric dimension.
DEFAULT_EVOLVED_SCORE_WEIGHTS = {
    EVOLVED_PROGRESS_DIM: 1.0,
    "environmental_constraints": 1.0,
    "motion_specification": 1.0,
    "interaction_quality": 1.0,
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _canonical_task_key(task_key: str) -> str:
    return str(task_key).strip().replace("-", "_")


def _canonical_rubric_id(stem: str) -> str:
    """Map evolved rubric filenames back to the task id used by rollout videos."""
    suffix = "_evolved"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def _rubric_lookup_key(path: str, config: dict) -> str:
    task_key = config.get("task_key")
    if task_key:
        return _canonical_task_key(task_key)
    stem = os.path.splitext(os.path.basename(path))[0]
    return _canonical_task_key(_canonical_rubric_id(stem))


def load_rubric_configs(
    rubrics_dir: str,
    prefer_evolved: bool = False,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Read rubric JSON files in rubrics_dir.

    prefer_evolved=False loads only classic anchor rubrics.
    prefer_evolved=True loads only evolved error-point rubrics. Missing evolved
    configs are left missing rather than falling back to classic configs.

    Returns:
        rubric_by_id   : {filename_stem -> config}  e.g. "libero_goal_task_0" -> {...}
        rubric_by_desc : {task_description -> config}
    """
    grouped_by_id: dict[str, list] = {}
    for path in sorted(glob.glob(os.path.join(rubrics_dir, "**", "*.json"), recursive=True)):
        with open(path) as f:
            config = json.load(f)
        rubric_key = _rubric_lookup_key(path, config)
        config["task_key"] = rubric_key
        grouped_by_id.setdefault(rubric_key, []).append(config)

    rubric_by_id: dict[str, dict] = {}
    for stem, candidates in grouped_by_id.items():
        classic = [c for c in candidates if not is_evolved_format(c)]
        evolved = [c for c in candidates if is_evolved_format(c)]
        if prefer_evolved and evolved:
            rubric_by_id[stem] = evolved[0]
        elif not prefer_evolved and classic:
            rubric_by_id[stem] = classic[0]

    rubric_by_desc: dict[str, dict] = {}
    for cfg in rubric_by_id.values():
        desc = cfg.get("task")
        if desc:
            rubric_by_desc[desc] = cfg

    return rubric_by_id, rubric_by_desc


def is_evolved_format(rubric_config: dict) -> bool:
    dims = rubric_config.get("dimensions", {})
    return any(
        "points" in dim_cfg
        for dim_name, dim_cfg in dims.items()
        if dim_name != EVOLVED_PROGRESS_DIM
    )


def _dimension_name_list(value) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raw_values = [part.strip() for part in value.split(",")]
    else:
        try:
            raw_values = list(value)
        except TypeError:
            raw_values = [value]
    names: list[str] = []
    for raw in raw_values:
        name = str(raw).strip()
        if name and name not in names:
            names.append(name)
    return names


def _dimension_is_enabled(dim_cfg) -> bool:
    if not isinstance(dim_cfg, dict):
        return True
    value = dim_cfg.get("enabled", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def enabled_dimension_names(rubric_config: dict) -> list[str]:
    dimensions = rubric_config.get("dimensions", {})
    if not isinstance(dimensions, dict):
        return []
    explicit = _dimension_name_list(rubric_config.get(DIMENSION_SELECTION_KEY))
    if explicit is None:
        names = list(dimensions.keys())
    else:
        names = [name for name in explicit if name in dimensions]
    disabled = set(_dimension_name_list(rubric_config.get(DIMENSION_DISABLED_KEY)) or [])
    return [
        name
        for name in names
        if name not in disabled and _dimension_is_enabled(dimensions.get(name, {}))
    ]


def score_keys_for_config(rubric_config: dict) -> list[str]:
    """Return score keys in the order expected for this rubric format."""
    dimensions = rubric_config.get("dimensions", {})
    active_names = enabled_dimension_names(rubric_config)
    if is_evolved_format(rubric_config):
        ordered = [k for k in SCORE_KEYS if k in active_names]
        ordered.extend(k for k in active_names if k not in ordered and k in dimensions)
        return ordered
    return active_names


def ordered_dimension_items(rubric_config: dict) -> list[tuple[str, dict]]:
    """Return rubric dimensions in the canonical display/scoring order."""
    dimensions = rubric_config.get("dimensions", {})
    return [(key, dimensions[key]) for key in score_keys_for_config(rubric_config)]


def evolved_error_dimensions_for_config(rubric_config: dict) -> list[str]:
    dimensions = rubric_config.get("dimensions", {})
    return [
        name
        for name in score_keys_for_config(rubric_config)
        if name != EVOLVED_PROGRESS_DIM
        and isinstance(dimensions.get(name), dict)
        and "points" in dimensions[name]
    ]


def _to_decimal(value) -> Decimal | None:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def progress_anchor_items(rubric_config: dict) -> list[tuple[str, float, str]]:
    """Return subgoal_progress anchors sorted by numeric value."""
    anchors = (
        rubric_config.get("dimensions", {})
        .get(EVOLVED_PROGRESS_DIM, {})
        .get("anchors", {})
    )
    items = []
    for raw_value, desc in anchors.items():
        dec_value = _to_decimal(raw_value)
        if dec_value is None:
            continue
        items.append((str(raw_value), float(dec_value), str(desc)))
    return sorted(items, key=lambda item: item[1])


def get_progress_anchor_values(rubric_config: dict) -> list[float]:
    return [value for _, value, _ in progress_anchor_items(rubric_config)]


def normalize_anchor_score(value, rubric_config: dict) -> float | None:
    """Normalize a model/UI value if it exactly matches a subgoal_progress anchor."""
    value_dec = _to_decimal(value)
    if value_dec is None:
        return None
    for anchor_raw, anchor_value, _ in progress_anchor_items(rubric_config):
        anchor_dec = _to_decimal(anchor_raw)
        if anchor_dec is not None and value_dec == anchor_dec:
            return anchor_value
    return None


def normalize_error_point_scoring(config: dict | None = None) -> dict:
    scoring = dict(DEFAULT_ERROR_POINT_SCORING)
    if config:
        scoring.update(dict(config))
    mode = str(scoring.get("mode", ERROR_POINT_SCORING_ZERO_ON_ANY))
    if mode not in ERROR_POINT_SCORING_MODES:
        raise ValueError(
            f"unsupported error_point_scoring.mode={mode!r}; "
            f"expected one of {sorted(ERROR_POINT_SCORING_MODES)}"
        )
    scoring["mode"] = mode
    if mode == ERROR_POINT_SCORING_FIXED_DEDUCT:
        try:
            deduct_per_error = float(scoring.get("deduct_per_error", 0.5))
        except (TypeError, ValueError) as exc:
            raise ValueError("error_point_scoring.deduct_per_error must be a number") from exc
        if not 0.0 <= deduct_per_error <= 1.0:
            raise ValueError("error_point_scoring.deduct_per_error must be in [0.0, 1.0]")
    else:
        deduct_per_error = float(DEFAULT_ERROR_POINT_SCORING["deduct_per_error"])
    scoring["deduct_per_error"] = deduct_per_error
    return scoring


def error_point_scoring_instruction(scoring_config: dict | None = None) -> str:
    scoring = normalize_error_point_scoring(scoring_config)
    mode = scoring["mode"]
    if mode == ERROR_POINT_SCORING_FIXED_DEDUCT:
        return (
            "Each valid reported error ID deducts "
            f"{scoring['deduct_per_error']:.3g} from that quality dimension "
            "in post-processing, with a minimum score of 0.0."
        )
    if mode == ERROR_POINT_SCORING_EVEN_SPLIT:
        return (
            "For each quality dimension, its error IDs split one point evenly; "
            "each valid reported error ID deducts its share in post-processing, "
            "with a minimum score of 0.0."
        )
    return (
        "Any valid reported error ID makes that quality dimension score 0.0 "
        "in post-processing."
    )


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def _format_object_visuals(rubric_config: dict) -> list[str]:
    lines = []
    for obj in rubric_config.get("objects", []):
        name = obj.get("name", "")
        obj_type = obj.get("type", "")
        visual = obj.get("visual_description")
        line = f"- {name} ({obj_type}): {visual}" if visual else f"- {name} ({obj_type})"
        lines.append(line)
    return lines


def _build_evolved_return_format(rubric_config: dict, with_explanation: bool = False) -> dict:
    score_keys = score_keys_for_config(rubric_config)
    error_dims = evolved_error_dimensions_for_config(rubric_config)
    anchor_keys = [raw for raw, _, _ in progress_anchor_items(rubric_config)]
    anchor_hint = ", ".join(anchor_keys) or "provided anchors"
    fmt: dict = {"arm_summary": "..."}
    if EVOLVED_PROGRESS_DIM in score_keys:
        fmt[EVOLVED_PROGRESS_DIM] = f"<one of: {anchor_hint}>"
    if error_dims:
        fmt["errors"] = {}
    dimensions = rubric_config.get("dimensions", {})
    for dim_name in error_dims:
        dim_cfg = dimensions.get(dim_name, {})
        ids = [pt["id"] for pt in dim_cfg.get("points", [])]
        fmt["errors"][dim_name] = ids[:1]
    if with_explanation and EVOLVED_PROGRESS_DIM in score_keys:
        fmt[f"{EVOLVED_PROGRESS_DIM}_explanation"] = "..."
    return fmt


def build_prompt_evolved(
    task_description: str,
    rubric_config: dict,
    with_explanation: bool = False,
    error_point_scoring: dict | None = None,
) -> tuple[str, str]:
    if (not with_explanation
            and normalize_error_point_scoring(error_point_scoring)["mode"] == "zero_on_any"
            and set(score_keys_for_config(rubric_config)) == {EVOLVED_PROGRESS_DIM, *EVOLVED_ERROR_DIMS}):
        return paper_judge_prompt(task_description, rubric_config)
    anchor_keys = [raw for raw, _, _ in progress_anchor_items(rubric_config)]
    anchor_hint = ", ".join(anchor_keys) or "the provided anchor values"
    scoring_instruction = error_point_scoring_instruction(error_point_scoring)
    score_keys = score_keys_for_config(rubric_config)
    error_dims = evolved_error_dimensions_for_config(rubric_config)
    steps = [
        "1. Observe the full video before drawing any conclusions.",
        "2. Write a brief description showing that you understand what happens in the video (arm_summary).",
    ]
    step_idx = 3
    if EVOLVED_PROGRESS_DIM in score_keys:
        steps.append(
            f"{step_idx}. Choose exactly one subgoal_progress value from the provided anchors "
            f"({anchor_hint}); do not invent an intermediate score."
        )
        step_idx += 1
    if with_explanation and EVOLVED_PROGRESS_DIM in score_keys:
        steps.append(
            f"{step_idx}. Write a one-sentence explanation for the subgoal_progress score "
            "(subgoal_progress_explanation)."
        )
        step_idx += 1
    if error_dims:
        dims_text = ", ".join(error_dims)
        steps.append(
            f"{step_idx}. For each enabled quality dimension ({dims_text}), identify which "
            "listed error IDs are directly visible in the trajectory. "
            "Only include IDs you can observe — do not infer or guess. "
            f"{scoring_instruction}"
        )
    if with_explanation:
        system_prompt = (
            "You are an expert robot manipulation evaluator. "
            "You will be given a video of a robot performing a task.\n\n"
            "Evaluate the trajectory as follows:\n"
            + "\n".join(steps)
            + "\n\n"
            "Output valid JSON only. No prose, no markdown fences, no additional keys."
        )
    else:
        system_prompt = (
            "You are an expert robot manipulation evaluator. "
            "You will be given a video of a robot performing a task.\n\n"
            "Evaluate the trajectory as follows:\n"
            + "\n".join(steps)
            + "\n\n"
            "Output valid JSON only. No prose, no markdown fences, no additional keys."
        )

    lines = [f"Task: {task_description}", ""]
    fmt = _build_evolved_return_format(rubric_config, with_explanation=with_explanation)
    object_lines = _format_object_visuals(rubric_config)
    if object_lines:
        lines.append("Scene objects (use these descriptions to identify items in the trajectory):")
        lines.extend(object_lines)
        lines.append("")

    lines.append("--- Scoring criteria ---")
    lines.append("")
    for dim_name, dim_cfg in ordered_dimension_items(rubric_config):
        if "anchors" in dim_cfg:
            lines.append(f"{dim_name} — {dim_cfg.get('description', '')}")
            for score_val, anchor_desc in sorted(
                dim_cfg.get("anchors", {}).items(), key=lambda x: float(x[0])
            ):
                lines.append(f"  {score_val}: {anchor_desc}")
        elif dim_cfg.get("points"):
            lines.append(f"{dim_name} (report triggered error IDs only):")
            for pt in dim_cfg.get("points", []):
                lines.append(f"  {pt['id']}: {pt['description']}")
        lines.append("")

    lines.append("--- Output ---")
    if error_dims:
        lines.append(
            "Include only error IDs that are directly visible in the trajectory. "
            "Use empty lists for enabled dimensions with no observed errors. "
            f"{scoring_instruction}"
        )
    lines.append(f"Required JSON: {json.dumps(fmt)}")
    return system_prompt, "\n".join(lines)


def build_prompt(
    task_description: str,
    rubric_config: dict,
    with_explanation: bool = False,
    describe_only: bool = False,
    error_point_scoring: dict | None = None,
) -> tuple[str, str]:
    if describe_only:
        system_prompt = "You are a helpful video understanding assistant."
        return system_prompt, "Please describe the behavior of the robotic arm in this video."

    if is_evolved_format(rubric_config):
        return build_prompt_evolved(
            task_description,
            rubric_config,
            with_explanation=with_explanation,
            error_point_scoring=error_point_scoring,
        )

    if with_explanation:
        system_prompt = (
            "You are an expert robot manipulation evaluator. "
            "You will be given a video of a robot performing a task.\n\n"
            "Evaluation steps:\n"
            "1. Observe the full video to understand the overall trajectory before scoring.\n"
            "2. For each dimension, use the provided anchors as reference points only — assign any "
            "continuous float in [0.0, 1.0] that best reflects observed behavior; do not round to anchor values.\n"
            "3. Output one JSON object with two keys: \"scores\" (float per dimension) "
            "and \"explanations\" (one sentence per dimension explaining your score).\n\n"
            "Output: valid JSON only. No prose, no markdown fences, no explanation."
        )
    else:
        system_prompt = (
            "You are an expert robot manipulation evaluator. "
            "You will be given a video of a robot performing a task.\n\n"
            "Evaluation steps:\n"
            "1. Observe the full video to understand the overall trajectory before scoring.\n"
            "2. For each dimension, use the provided anchors as reference points only — assign any "
            "continuous float in [0.0, 1.0] that best reflects observed behavior; do not round to anchor values.\n"
            "3. Output one JSON object with a float score per dimension.\n\n"
            "Output: valid JSON only. No prose, no markdown fences, no explanation."
        )

    lines = [f"Task: {task_description}", "", "Score each dimension with a continuous float in [0.0, 1.0]:"]
    dimensions = rubric_config.get("dimensions", {})
    score_keys = score_keys_for_config(rubric_config)
    for dim_name in score_keys:
        dim = dimensions[dim_name]
        lines.append(f"\n{dim_name}")
        lines.append(f"  Description: {dim.get('description', '')}")
        lines.append("  Anchors (reference points only):")
        for score_val, anchor_desc in sorted(
            dim.get("anchors", {}).items(), key=lambda x: float(x[0])
        ):
            lines.append(f"    {score_val}: {anchor_desc}")

    if with_explanation:
        empty_scores = {k: 0.0 for k in score_keys}
        empty_expls = {k: "..." for k in score_keys}
        fmt: dict = {"scores": empty_scores, "explanations": empty_expls}
    else:
        fmt = {k: 0.0 for k in score_keys}
    lines += ["", "All keys must be present in your output.", f"Required JSON: {json.dumps(fmt)}"]
    return system_prompt, "\n".join(lines)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _try_parse_json(text: str) -> dict | None:
    stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text.strip())
    stripped = re.sub(r"\s*```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(stripped[stripped.index("{"):stripped.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        pass
    kv = re.findall(r'"(\w+)"\s*:\s*([\d.]+)', stripped)
    if kv:
        return {k: float(v) for k, v in kv}
    return None


def compute_quality_scores_from_errors(
    rubric_config: dict,
    errors: dict,
    scoring_config: dict | None = None,
) -> dict:
    scoring = normalize_error_point_scoring(scoring_config)
    scores = {}
    dimensions = rubric_config.get("dimensions", {})
    for dim_name in evolved_error_dimensions_for_config(rubric_config):
        allowed_ids = {
            pt.get("id")
            for pt in dimensions.get(dim_name, {}).get("points", [])
            if isinstance(pt.get("id"), str)
        }
        triggered_ids = {
            pid
            for pid in errors.get(dim_name, [])
            if isinstance(pid, str) and pid in allowed_ids
        }
        triggered_count = len(triggered_ids)
        if triggered_count <= 0:
            scores[dim_name] = 1.0
            continue
        if scoring["mode"] == ERROR_POINT_SCORING_ZERO_ON_ANY:
            scores[dim_name] = 0.0
        elif scoring["mode"] == ERROR_POINT_SCORING_FIXED_DEDUCT:
            scores[dim_name] = max(
                0.0,
                1.0 - triggered_count * scoring["deduct_per_error"],
            )
        else:
            total_points = len(dimensions.get(dim_name, {}).get("points", []))
            if total_points <= 0:
                scores[dim_name] = 1.0
            else:
                scores[dim_name] = max(0.0, 1.0 - triggered_count / total_points)
    return scores


def _compute_quality_scores_from_errors(rubric_config: dict, errors: dict) -> dict:
    return compute_quality_scores_from_errors(rubric_config, errors)


def parse_evolved_response(
    raw: str,
    rubric_config: dict,
    with_explanation: bool = False,
    error_point_scoring: dict | None = None,
) -> tuple[dict | None, dict | None, dict | None, str | None]:
    """Returns (scores, errors, explanations, arm_summary)."""
    try:
        parsed = _parse_json_object(raw)
    except ValueError:
        return None, None, None, None
    score_keys = score_keys_for_config(rubric_config)
    error_dims = evolved_error_dimensions_for_config(rubric_config)

    arm_summary = parsed.get("arm_summary")
    if not isinstance(arm_summary, str) or not arm_summary.strip():
        return None, None, None, None

    scores = {}
    if EVOLVED_PROGRESS_DIM in score_keys:
        if type(parsed.get(EVOLVED_PROGRESS_DIM)) not in (int, float):
            return None, None, None, None
        subgoal_progress = normalize_anchor_score(parsed.get(EVOLVED_PROGRESS_DIM), rubric_config)
        if subgoal_progress is None:
            return None, None, None, None
        scores[EVOLVED_PROGRESS_DIM] = subgoal_progress

    raw_errors = parsed.get("errors", {})
    if error_dims:
        if "errors" not in parsed or not isinstance(raw_errors, dict):
            return None, None, None, None

    errors: dict = {}
    dimensions = rubric_config.get("dimensions", {})
    for dim_name in error_dims:
        dim_cfg = dimensions.get(dim_name, {})
        allowed_ids = {pt["id"] for pt in dim_cfg.get("points", [])}
        raw_ids = raw_errors.get(dim_name)
        if not isinstance(raw_ids, list):
            return None, None, None, None
        cleaned = []
        for pid in raw_ids:
            if isinstance(pid, str) and pid in allowed_ids and pid not in cleaned:
                cleaned.append(pid)
        errors[dim_name] = cleaned

    scores.update(
        compute_quality_scores_from_errors(
            rubric_config,
            errors,
            scoring_config=error_point_scoring,
        )
    )

    explanations = None
    if with_explanation and EVOLVED_PROGRESS_DIM in score_keys:
        explanations = {
            EVOLVED_PROGRESS_DIM: parsed.get(f"{EVOLVED_PROGRESS_DIM}_explanation", "")
        }
    return scores, errors, explanations, arm_summary


def parse_classic_response(
    raw: str,
    rubric_config: dict,
    with_explanation: bool = False,
) -> tuple[dict | None, dict | None, str | None]:
    """Returns (scores, explanations, error_reason)."""
    parsed = _try_parse_json(raw)
    if parsed is None:
        return None, None, f"json_parse_error: {raw[:200]!r}"

    if with_explanation:
        scores_raw = parsed.get("scores", {})
        score_keys = score_keys_for_config(rubric_config)
        if not scores_raw and any(k in parsed for k in score_keys):
            scores_raw = parsed
        explanations = parsed.get("explanations", {})
    else:
        scores_raw = parsed.get("scores", parsed)
        explanations = None

    score_keys = score_keys_for_config(rubric_config)
    if not score_keys:
        return None, None, "no_score_dimensions"
    if not isinstance(scores_raw, dict):
        return None, None, f"scores_not_object: {raw[:200]!r}"

    scores: dict = {}
    for key in score_keys:
        if key not in scores_raw:
            return None, None, f"missing_key: {key!r} in response {raw[:200]!r}"
        val = scores_raw[key]
        if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            return None, None, f"score_out_of_range: {key}={val!r}"
        scores[key] = float(val)
    return scores, explanations, None


# ---------------------------------------------------------------------------
# Reward fusion
# ---------------------------------------------------------------------------

def fuse_reward(scores: dict, success: float) -> float:
    if any(k in scores for k in SCORE_KEYS):
        weighted = 1.0 * success
        normalizer = 1.0
        for dim, weight in DEFAULT_EVOLVED_SCORE_WEIGHTS.items():
            if dim not in scores:
                continue
            weighted += weight * scores[dim]
            normalizer += weight
        return weighted / normalizer

    if not scores:
        return float(success)

    classic_scores = list(scores.values())
    if "task_progress" in scores and len(scores) > 1:
        other_keys = [k for k in scores if k != "task_progress"]
        other_weight = 0.6 / len(other_keys)
        weighted_dims = 0.4 * scores["task_progress"] + sum(
            other_weight * scores[k] for k in other_keys
        )
    else:
        weighted_dims = sum(classic_scores) / len(classic_scores)
    return (float(success) + weighted_dims) / 2.0


def format_error_ids(errors: dict | None, dim_name: str) -> str:
    ids = (errors or {}).get(dim_name, [])
    return ", ".join(ids) if ids else "none"
