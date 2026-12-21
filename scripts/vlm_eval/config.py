"""
Model configurations for GPT, Gemini, Qwen, and GLM.

Each config dict contains:
  api_mode        : "openai" | "gemini_rest"
  vlm_api_base    : API base URL
  vlm_api_key     : API key (can be overridden by env var)
  vlm_model       : model identifier
  timeout         : per-request timeout (seconds)
  total_timeout   : wall-clock budget across retries (seconds)
  max_retries     : number of retry attempts on transient errors
  temperature     : sampling temperature (0.0 = deterministic)
  max_tokens      : max output tokens
  frame_interval  : extract one frame every N frames for image-sequence mode
  max_frames      : cap on key frames sent to the model
  video_fps       : fps used when stitching frames into mp4 for video mode
  video_support   : True if the model accepts native video input
"""

import os

# ---------------------------------------------------------------------------
# GPT (OpenAI)
# ---------------------------------------------------------------------------
GPT4O_CONFIG = {
    "api_mode": "openai",
    "vlm_api_base": os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
    "vlm_api_key": os.environ.get("OPENAI_API_KEY", ""),
    "vlm_model": "gpt-4o",
    "timeout": 60.0,
    "total_timeout": 300.0,
    "max_retries": 2,
    "temperature": 0.0,
    "max_tokens": 1024,
    "frame_interval": 10,
    "max_frames": 20,
    "video_fps": 4,
    "video_support": False,  # GPT-4o inline video not reliably supported via standard API
}

GPT4O_MINI_CONFIG = {
    **GPT4O_CONFIG,
    "vlm_model": "gpt-4o-mini",
    "max_tokens": 1024,
}

# ---------------------------------------------------------------------------
# Gemini (native REST via proxy, supports inline video)
# ---------------------------------------------------------------------------
GEMINI_FLASH_CONFIG = {
    "api_mode": "gemini_rest",
    "vlm_api_base": os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com"),
    "vlm_api_key": os.environ.get("GEMINI_API_KEY", ""),
    "vlm_model": "gemini-3.1-flash-lite-preview",
    "timeout": 60.0,
    "total_timeout": 200.0,
    "max_retries": 3,
    "temperature": 0.0,
    "max_tokens": 2048,
    "frame_interval": 10,
    "max_frames": 25,
    "video_fps": 6,
    "video_support": True,
}

GEMINI_FLASH_LITE_CONFIG = {
    **GEMINI_FLASH_CONFIG,
    "vlm_model": "gemini-3-flash-preview",
    "max_tokens": 2048,
}

GEMINI_PRO_CONFIG = {
    **GEMINI_FLASH_CONFIG,
    "vlm_model": "gemini-3.1-pro-preview",
    "timeout": 120.0,
    "total_timeout": 400.0,
    "max_tokens": 4096,
}

# ---------------------------------------------------------------------------
# Qwen VL (DashScope OpenAI-compatible)
#
# 视频格式（官方文档）：
#   {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}
# ---------------------------------------------------------------------------
QWEN_VL_CONFIG = {
    "api_mode": "openai",
    "vlm_api_base": os.environ.get("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    "vlm_api_key": os.environ.get("QWEN_API_KEY", ""),
    "vlm_model": "qwen3.6-flash",
    "timeout": 120.0,
    "total_timeout": 400.0,
    "max_retries": 3,
    "temperature": 0.0,
    "max_tokens": 2048,
    "frame_interval": 10,
    "max_frames": 20,
    "video_fps": 4,
    "video_support": True,
    "video_content_type": "video_url",
}

QWEN3_5_PLUS_CONFIG = {
    **QWEN_VL_CONFIG,
    "vlm_model": "qwen3.5-plus",
    "max_tokens": 4096,
    "timeout": 120.0,
}

QWEN3_6_CONFIG = {
    **QWEN_VL_CONFIG,
    "vlm_model": "qwen3.6-plus",
    "max_tokens": 4096,
    "timeout": 120.0,
}

QWEN3_6_PLUS_NO_THINKING_CONFIG = {
    **QWEN3_6_CONFIG,
    "vlm_extra_body": {"enable_thinking": False},
}

QWEN3_7_PLUS_CONFIG = {
    **QWEN_VL_CONFIG,
    "vlm_model": "qwen3.7-plus",
    "max_tokens": 4096,
    "timeout": 120.0,
}

QWEN3_7_PLUS_NO_THINKING_CONFIG = {
    **QWEN3_7_PLUS_CONFIG,
    "vlm_extra_body": {"enable_thinking": False},
}

# ---------------------------------------------------------------------------
# GLM-4V / GLM-4.6V / GLM-5V (ZhipuAI OpenAI-compatible, supports video_url inline)
#
# 官方文档：video_url.url 字段直接传裸 base64 字符串，不加 data URI 前缀。
# ---------------------------------------------------------------------------
GLM_4V_CONFIG = {
    "api_mode": "openai",
    "vlm_api_base": os.environ.get("GLM_API_BASE", "https://open.bigmodel.cn/api/paas/v4"),
    "vlm_api_key": os.environ.get("GLM_API_KEY", ""),
    "vlm_model": "glm-4v-flash",
    "timeout": 60.0,
    "total_timeout": 300.0,
    "max_retries": 2,
    "temperature": 0.0,
    "max_tokens": 1024,
    "frame_interval": 10,
    "max_frames": 20,
    "video_fps": 4,
    "video_support": True,
    "video_content_type": "video_url",
    "video_b64_raw": True,  # GLM 要求裸 base64，不加 "data:video/mp4;base64," 前缀
}

GLM_4V_PLUS_CONFIG = {
    **GLM_4V_CONFIG,
    "vlm_model": "glm-4v-plus-0111",
    "max_tokens": 2048,
}

GLM_4_6V_CONFIG = {
    **GLM_4V_CONFIG,
    "vlm_model": "glm-4.6v",
    "max_tokens": 4096,
    "timeout": 90.0,
    "total_timeout": 400.0,
}

GLM_5V_TURBO_CONFIG = {
    **GLM_4V_CONFIG,
    "vlm_model": "glm-5v-turbo",
    "max_tokens": 4096,
    "timeout": 120.0,
    "total_timeout": 500.0,
}

# ---------------------------------------------------------------------------
# Registry: --model CLI alias → config
# ---------------------------------------------------------------------------
MODEL_REGISTRY: dict[str, dict] = {
    "gpt4o": GPT4O_CONFIG,
    "gpt4o-mini": GPT4O_MINI_CONFIG,
    "gpt": GPT4O_CONFIG,
    "gemini3.1flash": GEMINI_FLASH_CONFIG,
    "gemini3flash": GEMINI_FLASH_LITE_CONFIG,
    "gemini3.1pro": GEMINI_PRO_CONFIG,
    "qwen": QWEN_VL_CONFIG,
    "qwen3.5-plus": QWEN3_5_PLUS_CONFIG,
    "qwen3.6": QWEN3_6_CONFIG,
    "qwen3.6-plus-no-thinking": QWEN3_6_PLUS_NO_THINKING_CONFIG,
    "qwen3.7": QWEN3_7_PLUS_CONFIG,
    "qwen3.7-plus": QWEN3_7_PLUS_CONFIG,
    "qwen3.7-plus-no-thinking": QWEN3_7_PLUS_NO_THINKING_CONFIG,
    "glm": GLM_4V_CONFIG,
    "glm-4v": GLM_4V_CONFIG,
    "glm-4v-plus": GLM_4V_PLUS_CONFIG,
    "glm-4.6v": GLM_4_6V_CONFIG,
    "glm-5v": GLM_5V_TURBO_CONFIG,
    "glm-5v-turbo": GLM_5V_TURBO_CONFIG,
}


def get_model_config(alias: str) -> dict:
    """Return a copy of the model config dict for the given alias."""
    key = alias.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model alias {alias!r}. Available: {sorted(MODEL_REGISTRY)}"
        )
    return dict(MODEL_REGISTRY[key])


def list_models() -> list[str]:
    return sorted(MODEL_REGISTRY.keys())
