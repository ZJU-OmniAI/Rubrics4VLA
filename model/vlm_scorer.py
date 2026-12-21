"""
VLMScorer: wraps a VLM API to score robot trajectories against rubric dimensions.

Supports API modes:
  "openai"      — OpenAI-compatible chat completions (image sequence or video)
  "openai_batch_chat" — OpenAI-compatible Batch Chat completions
  "gemini_rest" — Native Gemini REST API (/v1beta/models/{model}:generateContent),
                  supports both image sequence and inline base64 video.
"""

import asyncio
import base64
import glob
import io
import json
import logging
import os
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Optional

import imageio
import numpy as np
from PIL import Image

from model.rubrics import (
    DIMENSION_DESCRIPTIONS, _parse_json_object, paper_judge_prompt,
    render_prompt, validate_direct_scores,
)

logger = logging.getLogger(__name__)

try:
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover - exercised in minimal unit-test envs.
    AsyncOpenAI = None

EVOLVED_PROGRESS_DIM = "subgoal_progress"
EVOLVED_ERROR_DIMS = (
    "environmental_constraints",
    "motion_specification",
    "interaction_quality",
)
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
_OPENAI_CHAT_CREATE_KWARGS = {
    "model",
    "messages",
    "temperature",
    "max_tokens",
    "top_p",
    "stream",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "user",
    "response_format",
    "seed",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "extra_body",
}


def body_for_openai_sdk(body: dict) -> dict:
    """Move provider-specific top-level body fields into SDK extra_body."""
    sdk_body = {}
    extra_body = dict(body.get("extra_body") or {})
    for key, value in body.items():
        if key == "extra_body":
            continue
        if key in _OPENAI_CHAT_CREATE_KWARGS:
            sdk_body[key] = value
        else:
            extra_body[key] = value
    if extra_body:
        sdk_body["extra_body"] = extra_body
    return sdk_body


def _trim_frames_for_evolution(frames: list, limit: Optional[int]) -> list:
    if limit is None:
        return frames[:]
    return frames[:limit]


def _dimension_name_list(value) -> Optional[list[str]]:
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
    """
    Return dimension names selected by the rubric config.

    Selection can be declared either as a top-level
    ``enabled_dimensions`` whitelist or per-dimension ``enabled: false``.
    With neither field present, all configured dimensions stay active.
    """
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
    """Return active score keys in canonical order for classic or evolved configs."""
    dimensions = rubric_config.get("dimensions", {})
    active_names = enabled_dimension_names(rubric_config)
    if not is_evolved_format(rubric_config):
        return active_names

    active = set(active_names)
    ordered = [k for k in (EVOLVED_PROGRESS_DIM, *EVOLVED_ERROR_DIMS) if k in active]
    ordered.extend(k for k in active_names if k not in ordered and k in dimensions)
    return ordered


def ordered_dimension_items(rubric_config: dict) -> list[tuple[str, dict]]:
    dimensions = rubric_config.get("dimensions", {})
    return [(name, dimensions[name]) for name in score_keys_for_config(rubric_config)]


def evolved_error_dimensions_for_config(rubric_config: dict) -> list[str]:
    dimensions = rubric_config.get("dimensions", {})
    return [
        name
        for name in score_keys_for_config(rubric_config)
        if name != EVOLVED_PROGRESS_DIM
        and isinstance(dimensions.get(name), dict)
        and "points" in dimensions[name]
    ]


def is_evolved_format(rubric_config: dict) -> bool:
    """Return True if rubric_config uses the evolved rubric format."""
    dims = rubric_config.get("dimensions", {})
    return any(
        "points" in dim_cfg
        for dim_name, dim_cfg in dims.items()
        if dim_name != EVOLVED_PROGRESS_DIM
    )


def _normalize_error_point_scoring(config: Optional[dict]) -> dict:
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


def _error_point_scoring_instruction(scoring_config: dict) -> str:
    mode = scoring_config["mode"]
    if mode == ERROR_POINT_SCORING_FIXED_DEDUCT:
        return (
            "Each valid reported error ID deducts "
            f"{scoring_config['deduct_per_error']:.3g} from that quality dimension "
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


def _compute_quality_scores_from_errors(
    rubric_config: dict,
    errors: dict,
    scoring_config: Optional[dict] = None,
) -> dict[str, float]:
    scoring = _normalize_error_point_scoring(scoring_config)
    scores: dict[str, float] = {}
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


class VLMScorer:
    """
    Scores a trajectory (key-frame sequence) on rubric dimensions using a VLM.

    Rubric JSON format:
        {
            "task": "put the cream cheese in the bowl",
            "task_id": 6,
            "dimensions": {
                "subgoal_progress": {
                    "scale": [0, 1],
                    "description": "...",
                    "anchors": {"0.0": "...", "0.5": "...", "1.0": "..."}
                },
                ...
            }
        }
    """

    SCORE_KEYS = [
        "subgoal_progress",
        "environmental_constraints",
        "motion_specification",
        "interaction_quality",
    ]
    _RETRYABLE = (
        "timeout",
        "http_error 429",
        "http_error 502",
        "http_error 503",
        "http_error 504",
        "json_parse_error",
        "evolved_parse_error",
    )

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        api_mode: str = "openai",
        max_retries: int = 2,
        retry_delay: float = 5.0,
        total_timeout: float = 300.0,
        evolve_max_frames_per_video: Optional[int] = 4,
        video_support: bool = True,
        video_content_type: str = "video_url",
        video_field_direct: bool = False,
        video_b64_raw: bool = False,
        error_point_scoring: Optional[dict] = None,
        batch_chat_base_url: str = "https://batch.dashscope.aliyuncs.com/compatible-mode/v1",
        batch_chat_timeout: float = 1800.0,
        batch_chat_max_retries: int = 0,
        vlm_extra_body: Optional[dict] = None,
        enabled_dimensions: Optional[list[str] | str] = None,
        disabled_dimensions: Optional[list[str] | str] = None,
    ):
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_mode = api_mode
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.total_timeout = total_timeout
        self.evolve_max_frames_per_video = evolve_max_frames_per_video
        self.video_support = video_support
        self.video_content_type = video_content_type
        self.video_field_direct = video_field_direct
        self.video_b64_raw = video_b64_raw
        self.error_point_scoring = _normalize_error_point_scoring(error_point_scoring)
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.batch_chat_base_url = batch_chat_base_url.rstrip("/")
        self.batch_chat_timeout = min(3600.0, max(60.0, float(batch_chat_timeout)))
        self.batch_chat_max_retries = int(batch_chat_max_retries)
        self.vlm_extra_body = dict(vlm_extra_body or {})
        self.enabled_dimensions = _dimension_name_list(enabled_dimensions)
        self.disabled_dimensions = _dimension_name_list(disabled_dimensions)
        # OpenAI-compatible client. Created lazily so tests that only exercise
        # prompt/parsing helpers do not require the OpenAI SDK.
        self.client = (
            AsyncOpenAI(base_url=api_base, api_key=api_key)
            if AsyncOpenAI is not None
            else None
        )
        self.batch_chat_client = None
        # task_description -> rubric_config dict, populated by load_rubric_configs
        self.rubric_configs: dict[str, dict] = {}
        # stable task_key -> rubric_config dict, populated alongside rubric_configs.
        self.rubric_configs_by_key: dict[str, dict] = {}
        self.rubric_config_key_sources: dict[str, str] = {}

    def _apply_global_dimension_selection(self, config: dict) -> dict:
        if (
            self.enabled_dimensions is not None
            and DIMENSION_SELECTION_KEY not in config
        ):
            config[DIMENSION_SELECTION_KEY] = list(self.enabled_dimensions)
        if (
            self.disabled_dimensions is not None
            and DIMENSION_DISABLED_KEY not in config
        ):
            config[DIMENSION_DISABLED_KEY] = list(self.disabled_dimensions)
        return config

    def _infer_task_key_from_path(self, path: str) -> Optional[str]:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.endswith("_evolved"):
            stem = stem[: -len("_evolved")]
        return self._canonical_task_key(stem)

    def _canonical_task_key(self, task_key: Optional[str]) -> Optional[str]:
        if task_key is None:
            return None
        value = str(task_key).strip().replace("-", "_")
        return value or None

    def load_rubric_configs(self, rubrics_dir: str) -> None:
        """
        Scan rubrics_dir for JSON files and build rubric lookup indexes.

        Legacy LIBERO/CALVIN code uses {task_description: rubric_config}.
        Newer envs such as RoboTwin can also use stable task_key lookup.

        File naming convention: {suite}_{task_id}.json, e.g. libero_goal_task_6.json
        The JSON's "task" field is used as the dict key.
        """
        pattern = os.path.join(rubrics_dir, "*.json")
        json_files = sorted(glob.glob(pattern))
        if not json_files:
            logger.warning(f"No rubric JSON files found in {rubrics_dir}")
        for path in json_files:
            if path.endswith("_trace.json"):
                continue
            source_path = os.path.abspath(path)
            with open(path, "r") as f:
                config = json.load(f)
            config = self._apply_global_dimension_selection(config)
            task_desc = config.get("task")
            if task_desc is None:
                logger.warning(f"Rubric file {path} missing 'task' field, skipping")
                continue
            self.rubric_configs[task_desc] = config
            task_key = self._canonical_task_key(config.get("task_key")) or self._infer_task_key_from_path(path)
            if task_key:
                config["task_key"] = task_key
            if task_key:
                existing_source = self.rubric_config_key_sources.get(task_key)
                if existing_source is not None and existing_source != source_path:
                    logger.warning(
                        "Duplicate rubric task_key=%r from %s; keeping existing "
                        "config from %s and skipping duplicate by-key registration",
                        task_key,
                        source_path,
                        existing_source,
                    )
                else:
                    self.rubric_configs_by_key[task_key] = config
                    self.rubric_config_key_sources[task_key] = source_path
            logger.info(
                f"Loaded rubric config: '{task_desc}' "
                f"task_key={task_key!r} from {path}"
            )

    def get_rubric_config(
        self,
        *,
        task_key: Optional[str] = None,
        task_description: Optional[str] = None,
    ) -> Optional[dict]:
        if task_key:
            rubric_config = self.rubric_configs_by_key.get(self._canonical_task_key(task_key))
            if rubric_config is not None:
                return rubric_config
        if task_description:
            return self.rubric_configs.get(task_description)
        return None

    def build_prompt(
        self, task_description: str, rubric_config: dict
    ) -> tuple[str, str]:
        """Build (system_prompt, user_prompt) for the VLM."""
        system_prompt = (
            "You are an expert robot manipulation evaluator. "
            "You will be given a video of a robot performing a task.\n\n"
            "Evaluation steps:\n"
            "1. Observe the full video to understand the overall trajectory before scoring.\n"
            "2. Write a brief description showing that you understand what happens in the video (arm_summary).\n"
            "3. For each dimension, use the provided anchors as reference points only — assign any "
            "continuous float in [0.0, 1.0] that best reflects observed behavior; do not round to anchor values.\n"
            "4. Output exactly one JSON object containing arm_summary plus a float score per dimension.\n\n"
            "Output: valid JSON only. No prose, no markdown fences, no explanation."
        )

        lines = [f"Task: {task_description}", "", "Score each dimension with a continuous float in [0.0, 1.0]:"]
        dimensions = rubric_config.get("dimensions", {})
        score_keys = self._score_keys_for_config(rubric_config)
        for dim_name in score_keys:
            if dim_name not in dimensions:
                continue
            dim = dimensions[dim_name]
            desc = dim.get("description", "")
            anchors = dim.get("anchors", {})
            lines.append(f"\n{dim_name}")
            lines.append(f"  Description: {desc}")
            lines.append(f"  Anchors (reference points only):")
            for score_val, anchor_desc in sorted(anchors.items(), key=lambda x: float(x[0])):
                lines.append(f"    {score_val}: {anchor_desc}")

        empty = {"arm_summary": "..."}
        empty.update({k: 0.0 for k in score_keys})
        lines.append("")
        lines.append("All keys must be present in your output.")
        lines.append(f"Required JSON: {json.dumps(empty)}")

        user_prompt = "\n".join(lines)
        return system_prompt, user_prompt

    def _encode_image(self, image: Image.Image) -> str:
        """Encode PIL image to base64 JPEG string."""
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _frames_to_video_b64(self, frames: list, fps: int = 4) -> str:
        """Stitch PIL images into an in-memory mp4 and return base64 string."""
        buf = io.BytesIO()
        writer = imageio.get_writer(
            buf, format="mp4", fps=fps, codec="libx264",
            output_params=["-movflags", "frag_keyframe+empty_moov"],
        )
        for frame in frames:
            writer.append_data(np.array(frame))
        writer.close()
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _build_openai_content(
        self,
        frames: list,
        user_prompt: str,
        send_as_video: bool,
        video_fps: int,
    ) -> list:
        """Build OpenAI-compatible multimodal content for image sequence or video."""
        content = []
        if send_as_video and self.video_support:
            video_b64 = self._frames_to_video_b64(frames, fps=video_fps)
            video_content_type = self.video_content_type
            if self.video_field_direct:
                content.append(
                    {
                        "type": video_content_type,
                        video_content_type: f"data:video/mp4;base64,{video_b64}",
                        "fps": video_fps,
                    }
                )
            elif self.video_b64_raw:
                content.append(
                    {
                        "type": video_content_type,
                        video_content_type: {"url": video_b64},
                    }
                )
            else:
                content.append(
                    {
                        "type": video_content_type,
                        video_content_type: {
                            "url": f"data:video/mp4;base64,{video_b64}"
                        },
                    }
                )
        else:
            if send_as_video and not self.video_support:
                logger.warning(
                    "send_as_video=true but video_support=false for model %r; "
                    "falling back to image sequence",
                    self.model,
                )
            for frame in frames:
                b64 = self._encode_image(frame)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "low",
                        },
                    }
                )
        content.append({"type": "text", "text": user_prompt})
        return content

    def _ensure_openai_client(self):
        if self.client is not None:
            return self.client
        if AsyncOpenAI is None:
            raise ImportError("openai package is required for OpenAI-compatible APIs")
        self.client = AsyncOpenAI(base_url=self.api_base, api_key=self.api_key)
        return self.client

    def _ensure_batch_chat_client(self):
        if self.batch_chat_client is not None:
            return self.batch_chat_client
        if AsyncOpenAI is None:
            raise ImportError("openai package is required for OpenAI-compatible APIs")
        self.batch_chat_client = AsyncOpenAI(
            base_url=self.batch_chat_base_url,
            api_key=self.api_key,
            timeout=self.batch_chat_timeout,
            max_retries=self.batch_chat_max_retries,
        )
        return self.batch_chat_client

    def _openai_client_and_timeout(self):
        if self.api_mode == "openai_batch_chat":
            return self._ensure_batch_chat_client(), self.batch_chat_timeout
        return self._ensure_openai_client(), self.timeout

    def build_openai_chat_body(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        frames: list,
        send_as_video: bool,
        video_fps: int,
    ) -> dict:
        """Build the OpenAI-compatible chat completion body for direct or batch use."""
        content = self._build_openai_content(
            frames, user_prompt, send_as_video, video_fps
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body.update(self.vlm_extra_body)
        return body

    def build_openai_classic_body(
        self,
        frames: list,
        task_description: str,
        rubric_config: dict,
        send_as_video: bool,
        video_fps: int,
    ) -> dict:
        system_prompt, user_prompt = self.build_prompt(task_description, rubric_config)
        return self.build_openai_chat_body(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            frames=frames,
            send_as_video=send_as_video,
            video_fps=video_fps,
        )

    def build_openai_evolved_body(
        self,
        frames: list,
        task_description: str,
        rubric_config: dict,
        send_as_video: bool,
        video_fps: int,
    ) -> dict:
        system_prompt, user_prompt = self.build_prompt_evolved(
            task_description, rubric_config
        )
        return self.build_openai_chat_body(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            frames=frames,
            send_as_video=send_as_video,
            video_fps=video_fps,
        )

    @staticmethod
    def openai_response_to_text(response) -> tuple[Optional[str], str]:
        """Extract assistant text from SDK objects or batch response bodies."""
        if isinstance(response, str):
            return None, f"api_error (non-standard response): {response[:200]!r}"

        try:
            if isinstance(response, dict):
                choices = response.get("choices") or []
                if not choices:
                    return None, f"api_error (no choices): {str(response)[:200]}"
                message = choices[0].get("message") or {}
                raw = (message.get("content") or "").strip()
            else:
                if not hasattr(response, "choices") or not response.choices:
                    return None, f"api_error (no choices): {str(response)[:200]}"
                raw = (response.choices[0].message.content or "").strip()
        except Exception as exc:
            return None, f"response_parse_error: {exc}"

        if not raw:
            return None, "empty_response"
        return raw, ""

    def _try_parse_scores(self, text: str) -> Optional[dict]:
        """
        Robustly extract a JSON dict from VLM response text.
        Handles: markdown fences, truncated JSON, leading/trailing garbage.
        Falls back to regex key-value extraction on truncated responses.
        """
        # 1. Strip markdown fences
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
        stripped = re.sub(r"\s*```$", "", stripped).strip()

        # 2. Direct JSON parse
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        # 3. Extract largest {...} block
        try:
            return json.loads(stripped[stripped.index("{") : stripped.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            pass

        # 4. Truncated JSON fallback: regex extract "key": <number>
        kv = re.findall(r'"(\w+)"\s*:\s*([\d.]+)', stripped)
        if kv:
            return {k: float(v) for k, v in kv}

        return None

    def _score_keys_for_config(self, rubric_config: dict) -> list[str]:
        """Return score keys in rubric order for classic or evolved configs."""
        return score_keys_for_config(rubric_config)

    def _validate_scores(self, parsed: dict, rubric_config: dict) -> tuple[Optional[dict], str]:
        """
        Validate parsed dict against configured score keys and [0,1] range.
        Returns (scores, reason). reason is "" on success, error string on failure.
        """
        scores = {}
        for key in self._score_keys_for_config(rubric_config):
            if key not in parsed:
                return None, f"missing_key: {key!r}"
            val = parsed[key]
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                return None, f"score_out_of_range: {key}={val!r}"
            scores[key] = float(val)
        return scores, ""

    def _parse_classic_response(
        self, raw: str, rubric_config: dict
    ) -> tuple[Optional[dict], Optional[str], str]:
        """Parse classic-format response into scores plus optional arm_summary."""
        parsed = self._try_parse_scores(raw)
        if parsed is None:
            return None, None, f"json_parse_error: {raw[:200]!r}"

        arm_summary = parsed.get("arm_summary")
        if not isinstance(arm_summary, str) or not arm_summary.strip():
            arm_summary = None

        scores, reason = self._validate_scores(parsed, rubric_config)
        return scores, arm_summary, reason

    async def _call_once_openai(
        self,
        frames: list,
        task_description: str,
        rubric_config: dict,
        send_as_video: bool,
        video_fps: int,
    ) -> tuple[Optional[dict], Optional[str], str]:
        """Single OpenAI-compatible API call. Returns (scores, arm_summary, reason)."""
        body = self.build_openai_classic_body(
            frames, task_description, rubric_config, send_as_video, video_fps
        )

        try:
            client, timeout = self._openai_client_and_timeout()
            response = await asyncio.wait_for(
                client.chat.completions.create(**body_for_openai_sdk(body)),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            timeout = (
                self.batch_chat_timeout
                if self.api_mode == "openai_batch_chat"
                else self.timeout
            )
            return None, None, f"timeout after {timeout}s"
        except Exception as e:
            status = getattr(e, "status_code", None) or getattr(
                getattr(e, "response", None), "status_code", None
            )
            if status in (429, 502, 503, 504):
                return None, None, f"http_error {status}: {str(e)[:200]}"
            return None, None, f"api_error: {e}"

        raw, reason = self.openai_response_to_text(response)
        if raw is None:
            return None, None, reason

        return self._parse_classic_response(raw, rubric_config)

    async def _call_once_gemini_rest(
        self,
        frames: list,
        task_description: str,
        rubric_config: dict,
        send_as_video: bool,
        video_fps: int,
    ) -> tuple[Optional[dict], Optional[str], str]:
        """Single native Gemini REST API call. Returns (scores, arm_summary, reason)."""
        try:
            import httpx
        except ImportError:
            return None, None, "httpx not installed (pip install httpx)"

        system_prompt, user_prompt = self.build_prompt(task_description, rubric_config)
        parts = []
        if send_as_video:
            video_b64 = self._frames_to_video_b64(frames, fps=video_fps)
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": video_b64}})
        else:
            for frame in frames:
                parts.append({"inline_data": {"mime_type": "image/jpeg",
                                              "data": self._encode_image(frame)}})
        parts.append({"text": user_prompt})

        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": parts}],
            "generation_config": {
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            },
        }
        url = f"{self.api_base}/v1beta/models/{self.model}:generateContent"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException:
            return None, None, f"timeout after {self.timeout}s"
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            return None, None, f"http_error {code}: {e.response.text[:300]}"
        except Exception as e:
            return None, None, f"api_error: {e}"

        try:
            raw = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError) as e:
            return None, None, f"response_parse_error: {e} — {str(data)[:300]}"

        if not raw:
            return None, None, "empty_response"

        return self._parse_classic_response(raw, rubric_config)

    async def score_async(
        self,
        frames: list,
        task_description: str,
        rubric_config: dict,
        send_as_video: bool = False,
        video_fps: int = 4,
        return_reason: bool = False,
    ) -> Optional[dict[str, float]] | tuple[Optional[dict[str, float]], str]:
        """
        Call VLM API to score the given key frames, with retry on transient errors.

        Args:
            frames: list of PIL.Image, in temporal order
            task_description: natural language task description
            rubric_config: rubric JSON config dict
            send_as_video: stitch frames into mp4 and send as video (gemini_rest only)
            video_fps: fps for stitched video

        Returns:
            dict with SCORE_KEYS -> float in [0, 1], or None on failure (triggers fallback).
            When return_reason=True, returns
            (scores_or_none, failure_reason_or_empty_string, arm_summary_or_none).
        """
        t0 = time.perf_counter()
        scores = None
        reason = ""
        arm_summary = None

        for attempt in range(self.max_retries + 1):
            if self.api_mode == "gemini_rest":
                scores, arm_summary, reason = await self._call_once_gemini_rest(
                    frames, task_description, rubric_config, send_as_video, video_fps
                )
            else:
                scores, arm_summary, reason = await self._call_once_openai(
                    frames, task_description, rubric_config, send_as_video, video_fps
                )

            if scores is not None:
                break
            if not any(reason.startswith(r) for r in self._RETRYABLE):
                break

            if attempt < self.max_retries:
                elapsed = time.perf_counter() - t0
                wait = self.retry_delay * (attempt + 1)
                if elapsed + wait >= self.total_timeout:
                    logger.warning(
                        f"VLM total_timeout {self.total_timeout}s reached, skip retry"
                    )
                    break
                logger.warning(
                    f"VLM attempt {attempt + 1} failed ({reason[:80]}), "
                    f"retrying in {wait:.0f}s..."
                )
                await asyncio.sleep(wait)

        if scores is None:
            logger.warning(
                f"VLM scoring failed for task '{task_description}': {reason}"
            )
        if return_reason:
            return scores, reason, arm_summary
        return scores

    def fuse_reward(
        self,
        scores: dict[str, float],
        success: float,
        weights: Optional[dict] = None,
    ) -> float:
        """
        Fuse VLM dimension scores + binary success into a single rubric reward.

        Evolved rubrics use the paper's equal-weight mean of binary success,
        progress, safety, motion quality, and interaction quality. Disabled
        only configured dimensions contribute to the numerator and denominator.
        Explicit weights and classic anchor rubrics remain legacy alternatives.
        """
        if weights is None:
            if any(k in scores for k in DEFAULT_EVOLVED_SCORE_WEIGHTS):
                weighted_sum = 1.0 * success
                normalizer = 1.0
                for dim, weight in DEFAULT_EVOLVED_SCORE_WEIGHTS.items():
                    if dim not in scores:
                        continue
                    weighted_sum += weight * scores[dim]
                    normalizer += weight
                return weighted_sum / normalizer
            if not scores:
                return float(success)
            if "task_progress" in scores and len(scores) > 1:
                other_keys = [k for k in scores if k != "task_progress"]
                other_weight = 0.6 / len(other_keys)
                weighted_dims = 0.4 * scores["task_progress"] + sum(
                    other_weight * scores[k] for k in other_keys
                )
            else:
                weighted_dims = sum(scores.values()) / len(scores)
            return (float(success) + weighted_dims) / 2.0
        success_weight = float(weights.get("success", 1.0))
        weighted_sum = success_weight * success
        active_dim_weight_sum = 0.0
        configured_dims = []
        for dim, raw_weight in weights.items():
            if dim in {"success", "normalizer"}:
                continue
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                continue
            if weight == 0.0:
                continue
            configured_dims.append(dim)
            if dim in scores:
                weighted_sum += weight * scores[dim]
                active_dim_weight_sum += weight
        if configured_dims and all(dim in scores for dim in configured_dims):
            normalizer = float(weights.get("normalizer", success_weight + active_dim_weight_sum))
        else:
            normalizer = success_weight + active_dim_weight_sum
        if normalizer <= 0.0:
            return float(success)
        return weighted_sum / normalizer

    # ------------------------------------------------------------------
    # Evolved-rubric format support (subgoal_progress anchors + error points)
    # ------------------------------------------------------------------

    @staticmethod
    def is_evolved_format(rubric_config: dict) -> bool:
        """Return True if rubric_config uses the evolved rubric format."""
        return is_evolved_format(rubric_config)

    @staticmethod
    def _ordered_dimension_items(rubric_config: dict) -> list[tuple[str, dict]]:
        return ordered_dimension_items(rubric_config)

    @staticmethod
    def _to_decimal(value) -> Decimal | None:
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None

    @staticmethod
    def _progress_anchor_items(rubric_config: dict) -> list[tuple[str, float, str]]:
        anchors = (
            rubric_config.get("dimensions", {})
            .get(EVOLVED_PROGRESS_DIM, {})
            .get("anchors", {})
        )
        items = []
        for raw_value, desc in anchors.items():
            dec_value = VLMScorer._to_decimal(raw_value)
            if dec_value is None:
                continue
            items.append((str(raw_value), float(dec_value), str(desc)))
        return sorted(items, key=lambda item: item[1])

    @staticmethod
    def _normalize_progress_anchor(value, rubric_config: dict) -> float | None:
        value_dec = VLMScorer._to_decimal(value)
        if value_dec is None:
            return None
        for anchor_raw, anchor_value, _ in VLMScorer._progress_anchor_items(rubric_config):
            anchor_dec = VLMScorer._to_decimal(anchor_raw)
            if anchor_dec is not None and value_dec == anchor_dec:
                return anchor_value
        return None

    def _build_evolved_return_format(self, rubric_config: dict) -> dict:
        """Build the expected JSON schema example for evolved-rubric scoring."""
        score_keys = self._score_keys_for_config(rubric_config)
        error_dims = evolved_error_dimensions_for_config(rubric_config)
        anchor_keys = [raw for raw, _, _ in self._progress_anchor_items(rubric_config)]
        anchor_hint = ", ".join(anchor_keys) or "provided anchors"
        fmt = {"arm_summary": "..."}
        if EVOLVED_PROGRESS_DIM in score_keys:
            fmt[EVOLVED_PROGRESS_DIM] = f"<one of: {anchor_hint}>"
        if error_dims:
            fmt["errors"] = {}
        dimensions = rubric_config.get("dimensions", {})
        for dim_name in error_dims:
            dim_cfg = dimensions.get(dim_name, {})
            ids = [pt["id"] for pt in dim_cfg.get("points", [])]
            fmt["errors"][dim_name] = ids[:1]
        return fmt

    def _format_object_visuals(self, rubric_config: dict) -> list[str]:
        """Format object visual descriptions for prompt context."""
        lines = []
        for obj in rubric_config.get("objects", []):
            name = obj.get("name", "")
            obj_type = obj.get("type", "")
            visual = obj.get("visual_description")
            if visual:
                lines.append(f"- {name} ({obj_type}): {visual}")
            else:
                lines.append(f"- {name} ({obj_type})")
        return lines

    def _compute_quality_scores_from_errors(
        self,
        rubric_config: dict,
        errors: dict,
    ) -> dict[str, float]:
        """Map triggered error IDs to quality scores using configured policy."""
        return _compute_quality_scores_from_errors(
            rubric_config,
            errors,
            self.error_point_scoring,
        )

    def _build_triggered_from_errors(self, rubric_config: dict, errors: dict) -> dict:
        """Convert error-id lists into bool-per-point triggered dicts for the evolver."""
        triggered: dict = {}
        for dim_name, dim_cfg in self._ordered_dimension_items(rubric_config):
            if dim_name == EVOLVED_PROGRESS_DIM:
                triggered[dim_name] = {}
                continue
            if "points" not in dim_cfg:
                continue
            triggered[dim_name] = {}
            fired_ids = set(errors.get(dim_name, []))
            for pt in dim_cfg.get("points", []):
                triggered[dim_name][pt["id"]] = pt["id"] in fired_ids
        return triggered

    def build_prompt_evolved(self, task_description: str, rubric_config: dict) -> tuple[str, str]:
        """
        Build (system_prompt, user_prompt) for evolved rubric format.
        Asks VLM to output subgoal_progress plus error ids for the quality dimensions.
        """
        # Appendix H.6 is shared with the standalone judge. Other dimension
        # subsets and deduction schemes have their own ablation prompt below.
        if (self.error_point_scoring["mode"] == ERROR_POINT_SCORING_ZERO_ON_ANY
                and set(self._score_keys_for_config(rubric_config))
                == {EVOLVED_PROGRESS_DIM, *EVOLVED_ERROR_DIMS}):
            return paper_judge_prompt(task_description, rubric_config)

        anchor_keys = [raw for raw, _, _ in self._progress_anchor_items(rubric_config)]
        anchor_hint = ", ".join(anchor_keys) or "the provided anchor values"
        scoring_instruction = _error_point_scoring_instruction(self.error_point_scoring)
        score_keys = self._score_keys_for_config(rubric_config)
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
        if error_dims:
            dims_text = ", ".join(error_dims)
            steps.append(
                f"{step_idx}. For each enabled quality dimension ({dims_text}), identify which "
                "listed error IDs are directly visible in the trajectory. "
                "Only include IDs you can observe — do not infer or guess. "
                f"{scoring_instruction}"
            )
        system_prompt = (
            "You are an expert robot manipulation evaluator. "
            "You will be given a video of a robot performing a task.\n\n"
            "Evaluate the trajectory as follows:\n"
            + "\n".join(steps)
            + "\n\n"
            "Output valid JSON only. No prose, no markdown fences, no additional keys."
        )

        lines = [f"Task: {task_description}", ""]
        object_lines = self._format_object_visuals(rubric_config)
        if object_lines:
            lines.append("Scene objects (use these descriptions to identify items in the trajectory):")
            lines.extend(object_lines)
            lines.append("")

        lines.append("--- Scoring criteria ---")
        lines.append("")
        for dim_name, dim_cfg in self._ordered_dimension_items(rubric_config):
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

        fmt = self._build_evolved_return_format(rubric_config)
        lines.append("--- Output ---")
        if error_dims:
            lines.append(
                "Include only error IDs that are directly visible in the trajectory. "
                "Use empty lists for enabled dimensions with no observed errors. "
                f"{scoring_instruction}"
            )
        lines.append(f"Required JSON: {json.dumps(fmt)}")
        return system_prompt, "\n".join(lines)

    def _parse_evolved_response(
        self, raw: str, rubric_config: dict
    ) -> tuple[Optional[dict], Optional[dict]]:
        """
        Parse VLM response for evolved format.
        Returns (scores, triggered) or (None, None) on failure.
        """
        try:
            parsed = _parse_json_object(raw)
        except (ValueError, TypeError, AttributeError):
            return None, None

        score_keys = self._score_keys_for_config(rubric_config)
        error_dims = evolved_error_dimensions_for_config(rubric_config)

        arm_summary = parsed.get("arm_summary")
        if not isinstance(arm_summary, str) or not arm_summary.strip():
            return None, None

        scores: dict[str, float] = {}
        if EVOLVED_PROGRESS_DIM in score_keys:
            if type(parsed.get(EVOLVED_PROGRESS_DIM)) not in (int, float):
                return None, None
            subgoal_progress = self._normalize_progress_anchor(
                parsed.get(EVOLVED_PROGRESS_DIM), rubric_config
            )
            if subgoal_progress is None:
                return None, None
            scores[EVOLVED_PROGRESS_DIM] = subgoal_progress

        raw_errors = parsed.get("errors", {})
        if error_dims:
            if "errors" not in parsed or not isinstance(raw_errors, dict):
                return None, None

        errors: dict = {}
        dimensions = rubric_config.get("dimensions", {})
        for dim_name in error_dims:
            dim_cfg = dimensions.get(dim_name, {})
            allowed_ids = {pt["id"] for pt in dim_cfg.get("points", [])}
            raw_ids = raw_errors.get(dim_name)
            if not isinstance(raw_ids, list):
                return None, None
            cleaned = []
            for pid in raw_ids:
                if isinstance(pid, str) and pid in allowed_ids and pid not in cleaned:
                    cleaned.append(pid)
            errors[dim_name] = cleaned

        scores.update(self._compute_quality_scores_from_errors(rubric_config, errors))
        triggered = self._build_triggered_from_errors(rubric_config, errors)
        return scores, triggered

    async def score_async_evolved(
        self,
        frames: list,
        task_description: str,
        rubric_config: dict,
        send_as_video: bool = False,
        video_fps: int = 4,
        return_reason: bool = False,
        *, direct: bool = False,
    ) -> (
        tuple[Optional[dict], Optional[dict]]
        | tuple[Optional[dict], Optional[dict], str, Optional[str]]
    ):
        """
        Score using evolved rubric format.
        Returns (scores, triggered) or (None, None) on failure (triggers fallback).
        When return_reason=True, appends failure_reason_or_empty_string and arm_summary_or_none.
        """
        if direct:
            system_prompt, user_prompt = render_prompt(
                "direct_score", TASK_DESCRIPTION=task_description,
                TRAJECTORY_VIDEO="See the trajectory supplied with this request.",
            )
        else:
            system_prompt, user_prompt = self.build_prompt_evolved(task_description, rubric_config)

        t0 = time.perf_counter()
        scores, triggered = None, None
        reason = ""
        arm_summary = None

        for attempt in range(self.max_retries + 1):
            if self.api_mode == "gemini_rest":
                raw_scores, raw_reason = await self._call_evolved_gemini_rest(
                    frames, system_prompt, user_prompt, send_as_video, video_fps
                )
            else:
                raw_scores, raw_reason = await self._call_evolved_openai(
                    frames, system_prompt, user_prompt, send_as_video, video_fps
                )

            if raw_scores is not None:
                if direct:
                    try:
                        scores = validate_direct_scores(_parse_json_object(raw_scores))
                    except ValueError:
                        scores = None
                else:
                    scores, triggered = self._parse_evolved_response(raw_scores, rubric_config)
                if scores is not None:
                    parsed = self._try_parse_scores(raw_scores)
                    raw_summary = parsed.get("arm_summary") if isinstance(parsed, dict) else None
                    if isinstance(raw_summary, str) and raw_summary.strip():
                        arm_summary = raw_summary
                    break
                raw_reason = "evolved_parse_error"

            reason = raw_reason or "unknown"
            if not any(reason.startswith(r) for r in self._RETRYABLE):
                break
            elapsed = time.perf_counter() - t0
            wait = self.retry_delay * (attempt + 1)
            if elapsed + wait >= self.total_timeout:
                break
            if attempt < self.max_retries:
                logger.warning(f"VLMScorer evolved attempt {attempt+1} failed ({reason[:60]}), retrying...")
                await asyncio.sleep(wait)

        if scores is None:
            logger.warning(f"VLMScorer evolved scoring failed: {reason}")
        if return_reason:
            return scores, triggered, reason, arm_summary
        return scores, triggered

    async def _call_evolved_openai(
        self, frames: list, system_prompt: str, user_prompt: str,
        send_as_video: bool, video_fps: int,
    ) -> tuple[Optional[str], str]:
        """OpenAI-compatible call with pre-built prompts; returns (raw_text, reason)."""
        body = self.build_openai_chat_body(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            frames=frames,
            send_as_video=send_as_video,
            video_fps=video_fps,
        )
        try:
            client, timeout = self._openai_client_and_timeout()
            response = await asyncio.wait_for(
                client.chat.completions.create(**body_for_openai_sdk(body)),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            timeout = (
                self.batch_chat_timeout
                if self.api_mode == "openai_batch_chat"
                else self.timeout
            )
            return None, f"timeout after {timeout}s"
        except Exception as e:
            status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
            if status in (429, 502, 503, 504):
                return None, f"http_error {status}: {str(e)[:200]}"
            return None, f"api_error: {e}"
        return self.openai_response_to_text(response)

    async def _call_evolved_gemini_rest(
        self, frames: list, system_prompt: str, user_prompt: str,
        send_as_video: bool, video_fps: int,
    ) -> tuple[Optional[str], str]:
        """Gemini REST call with pre-built prompts; returns (raw_text, reason)."""
        try:
            import httpx
        except ImportError:
            return None, "httpx not installed"
        parts = []
        if send_as_video:
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": self._frames_to_video_b64(frames, fps=video_fps)}})
        else:
            for frame in frames:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": self._encode_image(frame)}})
        parts.append({"text": user_prompt})
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": parts}],
            "generation_config": {"temperature": self.temperature, "max_output_tokens": self.max_tokens},
        }
        url = f"{self.api_base}/v1beta/models/{self.model}:generateContent"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            raw = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return (raw if raw else None), ("empty_response" if not raw else "")
        except httpx.TimeoutException:
            return None, f"timeout after {self.timeout}s"
        except httpx.HTTPStatusError as e:
            return None, f"http_error {e.response.status_code}: {e.response.text[:300]}"
        except Exception as e:
            return None, f"api_error: {e}"

    async def _generate_evolution_point(
        self,
        task_description: str,
        dim: str,
        all_points: list,
        fail_frames: list,
        succ_frames: list,
        candidate: Optional[dict] = None,
        send_as_video: bool = False,
        video_fps: int = 4,
        max_frames_per_video: Optional[int] = None,
    ) -> Optional[dict]:
        """
        Call VLM with one failed/successful trajectory pair to generate one point.

        Args:
            task_description: task language description
            dim: dimension name (e.g. "motion_specification")
            all_points: current points list for this dim
            fail_frames: key frames from one failure episode
            succ_frames: key frames from one success episode
            candidate: point dict to replace; if None, generate an additional point

        Returns:
            One new point dict, or None on failure.
        """
        if not fail_frames or not succ_frames:
            return None
        if max_frames_per_video is None:
            max_frames_per_video = self.evolve_max_frames_per_video
        if candidate is not None:
            system_prompt, user_prompt = render_prompt(
                "pairwise", TASK_DESCRIPTION=task_description, DIMENSION=dim,
                DIMENSION_DESCRIPTION=DIMENSION_DESCRIPTIONS[dim],
                REMAINING_POINTS_JSON=all_points, CANDIDATE_POINT_JSON=candidate,
            )
        else:
            # Optional legacy fill mode has no retiring item.
            system_prompt = "Return one directly observable new error as a JSON object with a description, or {}."
            user_prompt = (
                f"Task: {task_description}\nDimension: {dim}\n"
                f"Do not duplicate: {json.dumps(all_points)}\n"
                "Compare the failure first with the success second."
            )
        failed = _trim_frames_for_evolution(fail_frames, max_frames_per_video)
        successful = _trim_frames_for_evolution(succ_frames, max_frames_per_video)
        combined_frames = failed + successful
        # Preserve the boundary between the two ordered image sequences.
        if not send_as_video:
            user_prompt += f"\nFirst {len(failed)} frames: failed trajectory. Next {len(successful)} frames: successful trajectory."

        raw, reason = None, ""
        for attempt in range(self.max_retries + 1):
            if self.api_mode == "gemini_rest":
                raw, reason = await self._call_evolved_gemini_rest(
                    combined_frames, system_prompt, user_prompt, send_as_video, video_fps
                )
            else:
                raw, reason = await self._call_evolved_openai(
                    combined_frames, system_prompt, user_prompt, send_as_video, video_fps
                )
            if raw is not None:
                break
            if not any(reason.startswith(r) for r in self._RETRYABLE):
                break
            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_delay * (attempt + 1))

        if raw is None:
            logger.warning(f"[VLMScorer] generate_replacement_point failed: {reason}")
            return None

        try:
            parsed = _parse_json_object(raw)
        except (ValueError, TypeError):
            return None
        description = parsed.get("description")
        if not isinstance(description, str) or not description.strip():
            return None
        return {"description": description.strip()}

    async def select_replacement_point(
        self, task_description: str, dim: str, all_points: list,
        proposals: list[dict],
    ) -> Optional[dict]:
        """H.7 aggregates pair evidence once. An empty answer keeps the item."""
        if not proposals:
            return None
        pair_ids = {item["pair_id"] for item in proposals}
        if len(pair_ids) != len(proposals):
            raise ValueError("duplicate trajectory pair ID")
        system, user = render_prompt(
            "aggregate", TASK_DESCRIPTION=task_description, DIMENSION=dim,
            DIMENSION_DESCRIPTION=DIMENSION_DESCRIPTIONS[dim],
            POINTS_TO_KEEP_JSON=all_points, PAIRWISE_CANDIDATES_JSON=proposals,
        )
        call = (self._call_evolved_gemini_rest if self.api_mode == "gemini_rest"
                else self._call_evolved_openai)
        for attempt in range(self.max_retries + 1):
            raw, reason = await call([], system, user, False, 4)
            if raw is None and not any(reason.startswith(r) for r in self._RETRYABLE):
                return None
            if raw is not None:
                try:
                    result = _parse_json_object(raw)
                except (ValueError, TypeError):
                    result = None
                if result == {}:
                    return None
                if result:
                    description = result.get("description")
                    count = result.get("support_count")
                    ids = result.get("supporting_pair_ids")
                    if (isinstance(description, str) and description.strip()
                            and type(count) is int and count >= 1
                            and isinstance(ids, list) and all(isinstance(x, str) for x in ids)
                            and count == len(ids) == len(set(ids)) and set(ids) <= pair_ids):
                        text = " ".join(description.casefold().split())
                        if any(text == " ".join(p["description"].casefold().split())
                               for p in all_points):
                            return None
                        return {"description": description.strip(), "support_count": count,
                                "supporting_pair_ids": ids}
            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_delay * (attempt + 1))
        return None

    async def generate_additional_point(
        self,
        task_description: str,
        dim: str,
        all_points: list,
        fail_frames: list,
        succ_frames: list,
        send_as_video: bool = False,
        video_fps: int = 4,
        max_frames_per_video: Optional[int] = None,
    ) -> Optional[dict]:
        return await self._generate_evolution_point(
            task_description=task_description,
            dim=dim,
            all_points=all_points,
            fail_frames=fail_frames,
            succ_frames=succ_frames,
            candidate=None,
            send_as_video=send_as_video,
            video_fps=video_fps,
            max_frames_per_video=max_frames_per_video,
        )

    async def generate_replacement_point(
        self,
        task_description: str,
        dim: str,
        all_points: list,
        candidate: dict,
        fail_frames: list,
        succ_frames: list,
        send_as_video: bool = False,
        video_fps: int = 4,
        max_frames_per_video: Optional[int] = None,
    ) -> Optional[dict]:
        return await self._generate_evolution_point(
            task_description=task_description,
            dim=dim,
            all_points=all_points,
            fail_frames=fail_frames,
            succ_frames=succ_frames,
            candidate=candidate,
            send_as_video=send_as_video,
            video_fps=video_fps,
            max_frames_per_video=max_frames_per_video,
        )
