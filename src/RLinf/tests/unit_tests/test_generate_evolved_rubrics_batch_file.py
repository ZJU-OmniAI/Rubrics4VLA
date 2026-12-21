import argparse
import asyncio
import json
from pathlib import Path

from vlm_eval.generate_evolved_rubrics import BatchFileCallRunner


def test_batch_file_call_runner_returns_content_and_writes_summary(tmp_path, monkeypatch):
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
        batch_id = "batch_fake"
        error_reason = ""
        job_seconds = 0.1
        output_jsonl = ""
        errors = {}

        def __init__(self, requests):
            self.outputs = {
                request.custom_id: {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "hidden",
                                "content": '{"ok": true}',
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

    fake_mod_path = tmp_path / "fake_batch_client.py"
    fake_mod_path.write_text("class Placeholder: pass\n")
    import vlm_eval.generate_evolved_rubrics as gen

    monkeypatch.setattr(
        gen,
        "_load_batch_file_client_module",
        lambda _path: argparse.Namespace(
            BatchFileClient=FakeBatchFileClient,
            BatchFileRequest=FakeRequest,
            requests_to_jsonl=lambda requests: "\n".join(r.to_jsonl_line() for r in requests),
        ),
    )
    args = argparse.Namespace(
        api_base="https://example.invalid/v1",
        api_key="unused",
        model="fake-model",
        extra_body={},
        temperature=0.0,
        max_tokens=32,
        batch_file_client=str(fake_mod_path),
        batch_file_endpoint="/v1/chat/completions",
        batch_file_completion_window="24h",
        batch_file_poll_interval=0.01,
        batch_file_timeout=10,
        batch_file_batch_size=2,
        batch_file_flush_interval=0.01,
        batch_file_redact_reasoning=True,
    )
    runner = BatchFileCallRunner(args, str(tmp_path / "artifacts"))

    async def run():
        first = asyncio.create_task(
            runner.call("sys", "user1", [], stage="stage_a")
        )
        second = asyncio.create_task(
            runner.call("sys", "user2", [], stage="stage_b")
        )
        values = await asyncio.gather(first, second)
        await runner.flush()
        return values

    assert asyncio.run(run()) == ['{"ok": true}', '{"ok": true}']
    assert len(runner.batch_logs) == 1
    assert runner.batch_logs[0]["request_count"] == 2
    assert runner.batch_logs[0]["status"] == "completed"
