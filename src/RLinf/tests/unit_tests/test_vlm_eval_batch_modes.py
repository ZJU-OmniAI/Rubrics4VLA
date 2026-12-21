import argparse
import asyncio
import json

from PIL import Image

from vlm_eval import eval_libero_goal as eval_mod


def test_eval_batch_file_scores_and_restores_task_order(tmp_path, monkeypatch):
    class FakeRequest:
        def __init__(self, custom_id, body, method="POST", url="/v1/chat/completions"):
            self.custom_id = custom_id
            self.body = body
            self.method = method
            self.url = url

        def to_jsonl_line(self):
            return json.dumps(
                {
                    "custom_id": self.custom_id,
                    "method": self.method,
                    "url": self.url,
                    "body": self.body,
                }
            )

    class FakeResult:
        status = "completed"
        error_reason = ""
        job_seconds = 0.1
        errors = {}

        def __init__(self, requests):
            self.outputs = {
                request.custom_id: {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"task_progress": 0.5, "smoothness": 0.5, '
                                    '"manipulation_quality": 0.5, "safety": 1.0}'
                                )
                            }
                        }
                    ]
                }
                for request in requests
            }

    class FakeBatchFileClient:
        def __init__(self, *args, **kwargs):
            pass

        async def submit_and_collect(self, requests, artifact_dir=None):
            return FakeResult(requests)

    monkeypatch.setattr(
        eval_mod,
        "_load_batch_file_client_module",
        lambda _path: argparse.Namespace(
            BatchFileClient=FakeBatchFileClient,
            BatchFileRequest=FakeRequest,
        ),
    )
    monkeypatch.setattr(
        eval_mod,
        "load_video_frames",
        lambda _path: [Image.new("RGB", (8, 8), "white") for _ in range(3)],
    )

    rubric = {
        "task": "test task",
        "dimensions": {
            "task_progress": {"anchors": {"0.0": "none", "1.0": "done"}},
            "smoothness": {"anchors": {"0.0": "bad", "1.0": "good"}},
            "manipulation_quality": {"anchors": {"0.0": "bad", "1.0": "good"}},
            "safety": {"anchors": {"0.0": "bad", "1.0": "good"}},
        },
    }
    eval_items = [
        {
            "task_key": "task_a",
            "legacy_task_id": 0,
            "task_description": "test task",
            "rubric_config": rubric,
            "video_meta": {
                "path": "missing.mp4",
                "fname": "a.mp4",
                "short": "a",
                "success": False,
                "task_key": "task_a",
            },
            "index_in_task": 0,
            "task_video_count": 1,
        }
    ]
    cfg = {
        "api_mode": "openai",
        "vlm_model": "fake-model",
        "vlm_api_base": "https://example.invalid/v1",
        "vlm_api_key": "unused",
        "temperature": 0.0,
        "max_tokens": 128,
        "frame_interval": 1,
        "max_frames": 2,
        "video_support": False,
        "error_point_scoring": {},
    }
    args = argparse.Namespace(
        batch_file_client="unused",
        batch_file_endpoint="/v1/chat/completions",
        batch_file_completion_window="24h",
        batch_file_poll_interval=0.01,
        batch_file_timeout=10,
    )
    results_by_task = asyncio.run(
        eval_mod._score_all_batch_file(
            cfg,
            eval_items,
            send_as_video=False,
            with_explanation=False,
            describe_only=False,
            artifact_dir=str(tmp_path / "batch"),
            args=args,
        )
    )

    result = results_by_task["task_a"][0]
    assert result["api_mode"] == "openai_batch_file"
    assert result["scores"]["task_progress"] == 0.5
    assert result["fallback"] is False


def test_batch_chat_preserves_alias_for_same_underlying_model(monkeypatch):
    from vlm_eval.api_client import body_for_openai_sdk
    from vlm_eval.config import get_model_config

    cfg_thinking = get_model_config("qwen3.7-plus")
    cfg_thinking["model_label"] = "qwen3.7-plus"
    cfg_no_thinking = get_model_config("qwen3.7-plus-no-thinking")
    cfg_no_thinking["model_label"] = "qwen3.7-plus-no-thinking"

    assert cfg_thinking["vlm_model"] == cfg_no_thinking["vlm_model"]
    assert "vlm_extra_body" not in cfg_thinking
    assert cfg_no_thinking["vlm_extra_body"]["enable_thinking"] is False

    results_by_task = {
        "task_a": [
            {
                "video_meta": {
                    "path": "missing.mp4",
                    "fname": "a.mp4",
                    "short": "a",
                    "success": False,
                    "task_key": "task_a",
                },
                "task_key": "task_a",
                "index_in_task": 0,
                "task_video_count": 1,
            }
        ]
    }

    labels = [cfg_thinking["model_label"], cfg_no_thinking["model_label"]]
    assert len(set(labels)) == 2

    sdk_body = body_for_openai_sdk(
        {
            "model": "qwen3.7-plus",
            "messages": [],
            "temperature": 0.0,
            "enable_thinking": False,
        }
    )
    assert "enable_thinking" not in sdk_body
    assert sdk_body["extra_body"]["enable_thinking"] is False


def test_extract_usage_from_sdk_like_response():
    from vlm_eval.api_client import extract_usage

    class Usage:
        prompt_tokens = 11
        completion_tokens = 7
        total_tokens = 18

    class Response:
        usage = Usage()

    assert extract_usage(Response()) == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }
    assert extract_usage(
        {"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
    ) == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
