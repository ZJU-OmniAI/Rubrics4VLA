"""OpenAI-compatible Batch File client helpers for rubrics scoring."""

import asyncio
import io
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional


TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}


@dataclass
class BatchFileRequest:
    custom_id: str
    body: dict[str, Any]
    method: str = "POST"
    url: str = "/v1/chat/completions"

    def to_jsonl_line(self) -> str:
        return json.dumps(
            {
                "custom_id": self.custom_id,
                "method": self.method,
                "url": self.url,
                "body": self.body,
            },
            ensure_ascii=False,
        )


@dataclass
class BatchFileResult:
    status: str
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: dict[str, dict[str, Any]] = field(default_factory=dict)
    batch_id: Optional[str] = None
    input_file_id: Optional[str] = None
    output_file_id: Optional[str] = None
    error_file_id: Optional[str] = None
    input_jsonl: str = ""
    output_jsonl: str = ""
    error_jsonl: str = ""
    error_reason: str = ""
    queue_wait_seconds: float = 0.0
    job_seconds: float = 0.0


async def _maybe_await(value):
    if hasattr(value, "__await__"):
        return await value
    return value


def _object_get(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def requests_to_jsonl(requests: list[BatchFileRequest]) -> str:
    return "\n".join(request.to_jsonl_line() for request in requests) + "\n"


def parse_batch_output_jsonl(text: str) -> tuple[dict[str, dict], dict[str, dict]]:
    outputs: dict[str, dict] = {}
    errors: dict[str, dict] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors[f"__line_{line_no}__"] = {
                "error": f"json_decode_error: {exc}",
                "raw": raw_line[:500],
            }
            continue
        custom_id = item.get("custom_id")
        if not custom_id:
            errors[f"__line_{line_no}__"] = {
                "error": "missing_custom_id",
                "raw": item,
            }
            continue
        if item.get("error") is not None:
            errors[custom_id] = item
            continue
        response = item.get("response")
        if isinstance(response, dict) and response.get("body") is not None:
            status_code = response.get("status_code", response.get("status"))
            try:
                failed_status = (
                    status_code is not None and int(status_code) >= 400
                )
            except (TypeError, ValueError):
                failed_status = status_code not in (None, "completed", "success")
            if failed_status:
                errors[custom_id] = item
            else:
                outputs[custom_id] = response["body"]
        else:
            errors[custom_id] = {
                "error": "missing_response_body",
                "raw": item,
            }
    return outputs, errors


class BatchFileClient:
    """Small wrapper around OpenAI-compatible files/batches APIs."""

    def __init__(
        self,
        client,
        *,
        endpoint: str = "/v1/chat/completions",
        completion_window: str = "24h",
        poll_interval_seconds: float = 60.0,
        timeout_seconds: float = 1800.0,
    ):
        self.client = client
        self.endpoint = endpoint
        self.completion_window = completion_window
        self.poll_interval_seconds = max(0.0, float(poll_interval_seconds))
        self.timeout_seconds = max(0.0, float(timeout_seconds))

    async def submit_and_collect(
        self,
        requests: list[BatchFileRequest],
        *,
        artifact_dir: Optional[str] = None,
        queue_wait_seconds: float = 0.0,
    ) -> BatchFileResult:
        input_jsonl = requests_to_jsonl(requests)
        result = BatchFileResult(
            status="created",
            input_jsonl=input_jsonl,
            queue_wait_seconds=float(queue_wait_seconds),
        )
        started = time.monotonic()

        if artifact_dir:
            os.makedirs(artifact_dir, exist_ok=True)
            with open(os.path.join(artifact_dir, "input.jsonl"), "w") as f:
                f.write(input_jsonl)

        try:
            input_file = await self._upload_input_file(input_jsonl)
            result.input_file_id = _object_get(input_file, "id")
            batch = await _maybe_await(
                self.client.batches.create(
                    input_file_id=result.input_file_id,
                    endpoint=self.endpoint,
                    completion_window=self.completion_window,
                )
            )
            result.batch_id = _object_get(batch, "id")
            batch = await self._poll_batch(result.batch_id)
            result.status = str(_object_get(batch, "status", "unknown"))
            result.output_file_id = _object_get(batch, "output_file_id")
            result.error_file_id = _object_get(batch, "error_file_id")

            if result.output_file_id:
                result.output_jsonl = await self._download_file_text(
                    result.output_file_id
                )
                result.outputs, output_errors = parse_batch_output_jsonl(
                    result.output_jsonl
                )
                result.errors.update(output_errors)

            if result.error_file_id:
                result.error_jsonl = await self._download_file_text(
                    result.error_file_id
                )
                _, file_errors = parse_batch_output_jsonl(result.error_jsonl)
                result.errors.update(file_errors)

            if result.status != "completed" and not result.error_reason:
                result.error_reason = f"batch_status_{result.status}"
        except asyncio.TimeoutError:
            result.status = "timeout"
            result.error_reason = f"batch_file_timeout after {self.timeout_seconds}s"
        except Exception as exc:
            result.status = "exception"
            result.error_reason = f"batch_file_exception: {exc}"
        finally:
            result.job_seconds = time.monotonic() - started
            if artifact_dir:
                self._write_artifacts(artifact_dir, result)

        return result

    async def _upload_input_file(self, input_jsonl: str):
        payload = input_jsonl.encode("utf-8")
        buffer = io.BytesIO(payload)
        buffer.name = "rubrics_batch_input.jsonl"
        return await _maybe_await(
            self.client.files.create(file=buffer, purpose="batch")
        )

    async def _poll_batch(self, batch_id: str):
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            batch = await _maybe_await(self.client.batches.retrieve(batch_id))
            status = str(_object_get(batch, "status", "unknown"))
            if status in TERMINAL_BATCH_STATUSES:
                return batch
            if time.monotonic() >= deadline:
                raise asyncio.TimeoutError
            await asyncio.sleep(self.poll_interval_seconds)

    async def _download_file_text(self, file_id: str) -> str:
        content = await _maybe_await(self.client.files.content(file_id))
        if isinstance(content, bytes):
            return content.decode("utf-8")
        if isinstance(content, str):
            return content

        text = _object_get(content, "text")
        if isinstance(text, str):
            return text

        read = _object_get(content, "read")
        if callable(read):
            data = await _maybe_await(read())
            if isinstance(data, bytes):
                return data.decode("utf-8")
            return str(data)

        return str(content)

    def _write_artifacts(self, artifact_dir: str, result: BatchFileResult) -> None:
        with open(os.path.join(artifact_dir, "meta.json"), "w") as f:
            json.dump(
                {
                    "status": result.status,
                    "batch_id": result.batch_id,
                    "input_file_id": result.input_file_id,
                    "output_file_id": result.output_file_id,
                    "error_file_id": result.error_file_id,
                    "error_reason": result.error_reason,
                    "request_count": len(result.input_jsonl.splitlines()),
                    "output_count": len(result.outputs),
                    "error_count": len(result.errors),
                    "queue_wait_seconds": result.queue_wait_seconds,
                    "job_seconds": result.job_seconds,
                },
                f,
                indent=2,
            )
        if result.output_jsonl:
            with open(os.path.join(artifact_dir, "output.jsonl"), "w") as f:
                f.write(result.output_jsonl)
        if result.error_jsonl:
            with open(os.path.join(artifact_dir, "error.jsonl"), "w") as f:
                f.write(result.error_jsonl)
