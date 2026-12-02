"""Claude adapter over the Messages API, standard library only; key from ANTHROPIC_API_KEY.

JSON comes back as one forced tool call: structured outputs refuse schemas with more than 16
nullable fields (ours has 27). Responses are streamed, as dense pages exceed 16K output tokens.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from typing import Any

from soil_report_extraction.extract.client import (
    ImagePart,
    LLMError,
    LLMRequest,
    LLMResponse,
    PdfPart,
    TextPart,
)

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
OUTPUT_TOKENS = 64_000  # required by the API; Haiku 5.5 allows 128K
RETRY_STATUS = frozenset({429, 500, 502, 503, 504, 529})
RETRIES = 3

TOOL = "record_report"


def _block(part: TextPart | ImagePart | PdfPart) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    data = base64.b64encode(part.data).decode()
    kind = "document" if isinstance(part, PdfPart) else "image"
    return {"type": kind, "source": {"type": "base64", "media_type": part.mime_type, "data": data}}


class AnthropicClient:
    """Claude over the Messages API."""

    provider = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, *, timeout_s: float = 300.0) -> None:
        self.model = model
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set (put it in the environment or in .env)")
        self._key = key
        self.timeout_s = timeout_s

    def payload(self, request: LLMRequest) -> dict[str, Any]:
        """The request body for one call."""
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_output_tokens or OUTPUT_TOKENS,
            "system": request.system,
            "messages": [{"role": "user", "content": [_block(p) for p in request.parts]}],
            "tools": [
                {
                    "name": TOOL,
                    "description": "Record everything extracted from the report.",
                    "input_schema": dict(request.response_schema),
                }
            ],
            "tool_choice": {"type": "tool", "name": TOOL},
            "stream": True,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        return body

    def generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        body = self._post(self.payload(request))
        stop = body.get("stop_reason")
        if stop == "refusal":
            raise LLMError("Claude declined this request (stop_reason: refusal)")
        calls = [b for b in body.get("content", []) if b.get("type") == "tool_use"]
        if not calls:
            raise LLMError(f"Claude returned no {TOOL} call (stop_reason: {stop})")
        text = calls[0].get("input_json") or "{}"
        usage = body.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(body.get("model") or self.model),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            latency_s=time.perf_counter() - started,
            finish_reason=stop,
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode()
        headers = {
            "content-type": "application/json",
            "x-api-key": self._key,
            "anthropic-version": API_VERSION,
        }
        for attempt in range(RETRIES + 1):
            http = urllib.request.Request(API_URL, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(http, timeout=self.timeout_s) as response:
                    return _read_stream(response)
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                try:
                    message = json.loads(detail)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    message = detail[:300]
                if error.code in RETRY_STATUS and attempt < RETRIES:
                    wait = float(error.headers.get("retry-after") or 2 ** (attempt + 1))
                    time.sleep(min(wait, 30.0))
                    continue
                raise LLMError(f"Claude API error {error.code}: {message}") from error
            except _StreamError as error:
                if error.kind == "overloaded_error" and attempt < RETRIES:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise LLMError(f"Claude API error ({error.kind}): {error}") from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt < RETRIES:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise LLMError(
                    f"cannot reach the Claude API ({error}); check the network, DNS or proxy "
                    "(api.anthropic.com)"
                ) from error
        raise LLMError("Claude API: retries exhausted")  # pragma: no cover


class _StreamError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _read_stream(lines: Iterable[bytes]) -> dict[str, Any]:
    """Server-sent events -> the message a non-streamed call returns. Tool input is kept as the
    JSON text it streamed as (`input_json`), so a cut-off answer reaches the parser as is."""
    message: dict[str, Any] = {"content": [], "usage": {}}
    for raw in lines:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        event = json.loads(line[5:])
        kind = event.get("type")
        if kind == "message_start":
            start = event["message"]
            message["model"] = start.get("model")
            message["usage"].update(start.get("usage") or {})
        elif kind == "content_block_start":
            message["content"].append({**event["content_block"], "input_json": ""})
        elif kind == "content_block_delta" and event["delta"].get("type") == "input_json_delta":
            message["content"][event["index"]]["input_json"] += event["delta"]["partial_json"]
        elif kind == "message_delta":
            message["stop_reason"] = event["delta"].get("stop_reason")
            message["usage"].update(event.get("usage") or {})
        elif kind == "error":
            error = event.get("error") or {}
            raise _StreamError(str(error.get("type")), str(error.get("message")))
    return message
