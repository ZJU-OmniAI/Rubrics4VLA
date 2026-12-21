"""
Unified VLM API client supporting GPT (OpenAI), Gemini REST, Qwen VL, and GLM-4V.

Entry point: call_vlm(cfg, frames, system_prompt, user_prompt, send_as_video)

Routing is determined by cfg["api_mode"]:
  "gemini_rest" — native Gemini REST (/v1beta/models/...:generateContent); supports inline video
  "openai"      — OpenAI-compatible chat completions; video via "video_url" content type
                  when cfg["video_support"] = True (Qwen VL, GLM-4V)

For video input:
  Gemini   : inline_data with mime_type "video/mp4"
  Qwen VL  : content item {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}
  GLM-4V   : same "video_url" format
  GPT-4o   : no reliable inline video → falls back to image sequence and logs a warning
"""

import asyncio
import json
import importlib.util
import sys
from typing import Any, Optional

from openai import AsyncOpenAI

from utils.video_utils import encode_image_b64, encode_video_file_b64, frames_to_video_b64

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


def extract_usage(response) -> dict | None:
    """Extract token usage from SDK objects or response dictionaries."""
    if response is None:
        return None
    if hasattr(response, "model_dump"):
        response = response.model_dump()
    usage = response.get("usage") if isinstance(response, dict) else None
    if usage is None and hasattr(response, "usage"):
        usage = response.usage
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif not isinstance(usage, dict):
        usage = {
            name: getattr(usage, name)
            for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            if hasattr(usage, name)
        }
    if not isinstance(usage, dict):
        return None
    normalized = {}
    for key, value in usage.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            normalized[key] = value
        elif isinstance(value, dict):
            normalized[key] = value
    return normalized or None


# ---------------------------------------------------------------------------
# Repair helper (re-asks model to format malformed JSON)
# ---------------------------------------------------------------------------

async def _repair_json_gemini_rest(
    cfg: dict,
    schema: dict,
    raw_text: str,
) -> str | None:
    """Ask Gemini REST to rewrite malformed output as valid JSON."""
    try:
        import httpx
    except ImportError:
        return None

    system_prompt = (
        "You are a JSON formatter. "
        "Rewrite the provided evaluation content into one valid JSON object only. "
        "Do not add any explanation, markdown, or surrounding text."
    )
    user_prompt = (
        "Convert the following model output into valid JSON matching this exact schema.\n"
        "Keep the same meaning. If the text is descriptive rather than structured, infer the "
        "most conservative JSON that is consistent with the text.\n\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        f"Malformed output:\n{raw_text}"
    )
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generation_config": {
            "temperature": 0.0,
            "max_output_tokens": cfg["max_tokens"],
        },
    }
    url = f"{cfg['vlm_api_base'].rstrip('/')}/v1beta/models/{cfg['vlm_model']}:generateContent"
    headers = {
        "Authorization": f"Bearer {cfg['vlm_api_key']}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
            resp = await client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None


async def _repair_json_openai(
    cfg: dict,
    client: AsyncOpenAI,
    schema: dict,
    raw_text: str,
) -> str | None:
    """Ask the OpenAI-compatible model to rewrite malformed output as valid JSON."""
    system_prompt = (
        "You are a JSON formatter. "
        "Rewrite the provided evaluation content into one valid JSON object only. "
        "Do not add any explanation, markdown, or surrounding text."
    )
    user_prompt = (
        "Convert the following model output into valid JSON matching this exact schema.\n"
        "Keep the same meaning. If the text is descriptive rather than structured, infer the "
        "most conservative JSON that is consistent with the text.\n\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        f"Malformed output:\n{raw_text}"
    )
    try:
        response = await asyncio.wait_for(
            client.chat.completions.create(
                model=cfg["vlm_model"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=1024,
            ),
            timeout=cfg["timeout"],
        )
        return (response.choices[0].message.content or "").strip() or None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Gemini REST backend
# ---------------------------------------------------------------------------

async def _call_gemini_rest(
    cfg: dict,
    frames: list,
    system_prompt: str,
    user_prompt: str,
    send_as_video: bool,
    max_tokens: int,
) -> tuple[Optional[str], Optional[str]]:
    """Returns (raw_text, error_reason)."""
    try:
        import httpx
    except ImportError:
        return None, "httpx not installed (pip install httpx)"

    parts = []
    if send_as_video:
        video_b64 = frames_to_video_b64(frames, fps=cfg.get("video_fps", 4))
        parts.append({"inline_data": {"mime_type": "video/mp4", "data": video_b64}})
    else:
        for frame in frames:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": encode_image_b64(frame)}})
    parts.append({"text": user_prompt})

    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": parts}],
        "generation_config": {
            "temperature": cfg["temperature"],
            "max_output_tokens": max_tokens,
        },
    }
    url = f"{cfg['vlm_api_base'].rstrip('/')}/v1beta/models/{cfg['vlm_model']}:generateContent"
    headers = {
        "Authorization": f"Bearer {cfg['vlm_api_key']}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
            resp = await client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    except httpx.TimeoutException:
        return None, f"timeout after {cfg['timeout']}s"
    except httpx.HTTPStatusError as e:
        return None, f"http_error {e.response.status_code}: {e.response.text[:300]}"
    except Exception as e:
        return None, f"api_error: {e}"

    try:
        raw = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError) as e:
        return None, f"response_parse_error: {e} — {str(data)[:300]}"

    return (raw if raw else None), (None if raw else "empty_response")


# ---------------------------------------------------------------------------
# OpenAI-compatible backend (GPT, Qwen VL, GLM-4V)
# ---------------------------------------------------------------------------

def build_openai_chat_body(
    cfg: dict,
    frames: list,
    system_prompt: str,
    user_prompt: str,
    send_as_video: bool,
    max_tokens: int,
    video_path: str | None = None,
) -> dict:
    """Build an OpenAI-compatible chat completion body for direct or batch use."""
    content = []

    if send_as_video and cfg.get("video_support", False):
        video_b64 = (
            encode_video_file_b64(video_path)
            if video_path and not cfg.get("send_keyframes_as_video", False)
            else frames_to_video_b64(frames, fps=cfg.get("video_fps", 4))
        )
        video_content_type = cfg.get("video_content_type", "video_url")

        if cfg.get("video_field_direct", False):
            # Qwen 格式: {"type": "video", "video": "data:video/mp4;base64,...", "fps": N}
            content.append({
                "type": video_content_type,
                video_content_type: f"data:video/mp4;base64,{video_b64}",
                "fps": cfg.get("video_fps", 4),
            })
        elif cfg.get("video_b64_raw", False):
            # GLM 格式: {"type": "video_url", "video_url": {"url": <裸base64>}}
            content.append({
                "type": video_content_type,
                video_content_type: {"url": video_b64},
            })
        else:
            # 通用 data URI 格式（保留给未来其他模型）
            content.append({
                "type": video_content_type,
                video_content_type: {"url": f"data:video/mp4;base64,{video_b64}"},
            })
    else:
        # Image sequence fallback (also used for GPT which lacks video support)
        for frame in frames:
            b64 = encode_image_b64(frame)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
            })

    content.append({"type": "text", "text": user_prompt})

    body = {
        "model": cfg["vlm_model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": cfg.get("temperature", 0.0),
        "max_tokens": max_tokens,
    }
    body.update(cfg.get("vlm_extra_body", {}))
    return body


async def _call_openai(
    cfg: dict,
    client: AsyncOpenAI,
    frames: list,
    system_prompt: str,
    user_prompt: str,
    send_as_video: bool,
    max_tokens: int,
    video_path: str | None = None,
) -> tuple[Optional[str], Optional[str]]:
    """Returns (raw_text, error_reason)."""
    body = build_openai_chat_body(
        cfg,
        frames,
        system_prompt,
        user_prompt,
        send_as_video,
        max_tokens,
        video_path=video_path,
    )

    try:
        response = await asyncio.wait_for(
            client.chat.completions.create(**body_for_openai_sdk(body)),
            timeout=cfg["timeout"],
        )
    except asyncio.TimeoutError:
        return None, f"timeout after {cfg['timeout']}s"
    except Exception as e:
        status = getattr(e, "status_code", None) or getattr(
            getattr(e, "response", None), "status_code", None
        )
        if status in (429, 502, 503, 504):
            return None, f"http_error {status}: {str(e)[:200]}"
        return None, f"api_error: {e}"

    if isinstance(response, str):
        return None, f"api_error (non-standard response): {response[:300]!r}"
    if not hasattr(response, "choices") or not response.choices:
        return None, f"api_error (no choices): {response!r}"

    raw = (response.choices[0].message.content or "").strip()
    return (raw if raw else None), (None if raw else "empty_response")


async def _call_openai_with_usage(
    cfg: dict,
    client: AsyncOpenAI,
    frames: list,
    system_prompt: str,
    user_prompt: str,
    send_as_video: bool,
    max_tokens: int,
    video_path: str | None = None,
) -> tuple[Optional[str], Optional[str], dict | None]:
    """Returns (raw_text, error_reason, usage)."""
    body = build_openai_chat_body(
        cfg,
        frames,
        system_prompt,
        user_prompt,
        send_as_video,
        max_tokens,
        video_path=video_path,
    )

    try:
        response = await asyncio.wait_for(
            client.chat.completions.create(**body_for_openai_sdk(body)),
            timeout=cfg["timeout"],
        )
    except asyncio.TimeoutError:
        return None, f"timeout after {cfg['timeout']}s", None
    except Exception as e:
        status = getattr(e, "status_code", None) or getattr(
            getattr(e, "response", None), "status_code", None
        )
        if status in (429, 502, 503, 504):
            return None, f"http_error {status}: {str(e)[:200]}", None
        return None, f"api_error: {e}", None

    usage = extract_usage(response)
    if isinstance(response, str):
        return None, f"api_error (non-standard response): {response[:300]!r}", usage
    if not hasattr(response, "choices") or not response.choices:
        return None, f"api_error (no choices): {response!r}", usage

    raw = (response.choices[0].message.content or "").strip()
    return (raw if raw else None), (None if raw else "empty_response"), usage


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

async def call_vlm(
    cfg: dict,
    frames: list,
    system_prompt: str,
    user_prompt: str,
    send_as_video: bool = False,
    max_tokens: int | None = None,
    video_path: str | None = None,
) -> tuple[Optional[str], Optional[str]]:
    """
    Call the configured VLM and return (raw_text, error_reason).

    One of the two returned values is always None:
      - on success : (raw_text, None)
      - on failure : (None, error_reason)
    """
    if max_tokens is None:
        max_tokens = cfg["max_tokens"]

    if cfg["api_mode"] == "gemini_rest":
        return await _call_gemini_rest(
            cfg, frames, system_prompt, user_prompt, send_as_video, max_tokens
        )
    else:
        client = AsyncOpenAI(base_url=cfg["vlm_api_base"], api_key=cfg["vlm_api_key"])
        return await _call_openai(
            cfg,
            client,
            frames,
            system_prompt,
            user_prompt,
            send_as_video,
            max_tokens,
            video_path=video_path,
        )


async def call_vlm_with_usage(
    cfg: dict,
    frames: list,
    system_prompt: str,
    user_prompt: str,
    send_as_video: bool = False,
    max_tokens: int | None = None,
    video_path: str | None = None,
) -> tuple[Optional[str], Optional[str], dict | None]:
    """
    Call the configured VLM and return (raw_text, error_reason, usage).

    Usage is currently populated for OpenAI-compatible responses when the
    provider includes it. Gemini REST keeps returning None for usage.
    """
    if max_tokens is None:
        max_tokens = cfg["max_tokens"]

    if cfg["api_mode"] == "gemini_rest":
        raw, reason = await _call_gemini_rest(
            cfg, frames, system_prompt, user_prompt, send_as_video, max_tokens
        )
        return raw, reason, None

    client = AsyncOpenAI(base_url=cfg["vlm_api_base"], api_key=cfg["vlm_api_key"])
    return await _call_openai_with_usage(
        cfg,
        client,
        frames,
        system_prompt,
        user_prompt,
        send_as_video,
        max_tokens,
        video_path=video_path,
    )


async def call_vlm_repair_json(
    cfg: dict,
    schema: dict,
    raw_text: str,
) -> Optional[str]:
    """Ask the model to repair malformed JSON output. Returns repaired text or None."""
    if cfg["api_mode"] == "gemini_rest":
        return await _repair_json_gemini_rest(cfg, schema, raw_text)
    else:
        client = AsyncOpenAI(base_url=cfg["vlm_api_base"], api_key=cfg["vlm_api_key"])
        return await _repair_json_openai(cfg, client, schema, raw_text)


def _load_batch_file_client_module(path: str):
    spec = importlib.util.spec_from_file_location("rubrics_batch_file_client", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Batch File client from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module



def _openai_response_to_text(response: dict[str, Any]) -> tuple[str | None, str | None]:
    choices = response.get("choices") or []
    if not choices:
        return None, f"api_error_no_choices: {str(response)[:300]}"
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        raw = content.strip()
    elif isinstance(content, list):
        raw = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ).strip()
    else:
        raw = ""
    if not raw:
        return None, "empty_response"
    return raw, None

