import io
import json
import urllib.error
import urllib.request
from email.message import Message
from typing import Any

import pytest

from soil_report_extraction.extract import ImagePart, LLMError, LLMRequest, PdfPart, TextPart
from soil_report_extraction.extract.anthropic import TOOL, AnthropicClient
from soil_report_extraction.extract.client import make_client
from soil_report_extraction.extract.llm_schema import ReadReport, response_schema
from soil_report_extraction.extract.pricing import price

SCHEMA = response_schema(ReadReport)


class _Reply:
    """A streamed response: server-sent events, one line each."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.lines = [
            line.encode()
            for e in events
            for line in (f"event: {e['type']}\n", f"data: {json.dumps(e)}\n", "\n")
        ]

    def __enter__(self) -> "_Reply":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __iter__(self) -> Any:
        return iter(self.lines)


def _ok(answer: str = '{"languages": ["en"]}', stop: str = "tool_use") -> _Reply:
    start = {"model": "claude-haiku-5-5", "usage": {"input_tokens": 1200, "output_tokens": 1}}
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": start},
        {"type": "ping"},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        {"type": "content_block_stop", "index": 0},
    ]
    if stop != "refusal":
        block = {"type": "tool_use", "id": "t1", "name": TOOL, "input": {}}
        half = len(answer) // 2
        events += [
            {"type": "content_block_start", "index": 1, "content_block": block},
            *(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": piece},
                }
                for piece in (answer[:half], answer[half:])
            ),
            {"type": "content_block_stop", "index": 1},
        ]
    events += [
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 80}},
        {"type": "message_stop"},
    ]
    return _Reply(events)


def _stream_error(kind: str) -> _Reply:
    return _Reply([{"type": "error", "error": {"type": kind, "message": "Overloaded"}}])


def _http_error(code: int, message: str) -> urllib.error.HTTPError:
    body = json.dumps({"type": "error", "error": {"type": "x", "message": message}}).encode()
    return urllib.error.HTTPError("https://x", code, "err", Message(), io.BytesIO(body))


def _request() -> LLMRequest:
    return LLMRequest(
        system="Rules.",
        parts=(TextPart("[1]pH"), ImagePart(b"\x89PNG..."), PdfPart(b"%PDF-1.7")),
        response_schema=SCHEMA,
    )


def test_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def urlopen(request: urllib.request.Request, timeout: float) -> _Reply:
        sent["headers"] = {k.lower(): v for k, v in request.header_items()}
        assert isinstance(request.data, bytes)
        sent["body"] = json.loads(request.data)
        return _ok()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    client = make_client("anthropic:claude-haiku-5-5")
    assert isinstance(client, AnthropicClient)
    response = client.generate(_request())

    assert sent["headers"]["x-api-key"] == "sk-test" and sent["headers"]["anthropic-version"]
    body = sent["body"]
    assert body["system"] == "Rules." and body["model"] == "claude-haiku-5-5"
    text, image, pdf = body["messages"][0]["content"]
    assert text == {"type": "text", "text": "[1]pH"}
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert pdf["type"] == "document" and pdf["source"]["media_type"] == "application/pdf"
    assert "output_config" not in body  # structured outputs refuse >16 nullable fields
    assert body["stream"] is True and body["max_tokens"] == 64_000
    (tool,) = body["tools"]
    assert tool["input_schema"] == SCHEMA and body["tool_choice"] == {"type": "tool", "name": TOOL}
    assert json.loads(response.text) == {"languages": ["en"]}
    assert (response.input_tokens, response.output_tokens) == (1200, 80)
    assert response.finish_reason == "tool_use"
    assert price("claude-haiku-5-5") == (0.10, 0.50)


def test_overloaded_is_retried_then_errors_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    replies: list[Any] = [_http_error(529, "Overloaded"), _stream_error("overloaded_error"), _ok()]

    def urlopen(request: urllib.request.Request, timeout: float) -> _Reply:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, _Reply)
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = AnthropicClient("claude-haiku-5-5", api_key="k")
    assert client.generate(_request()).text  # 529, overloaded mid-stream, then success

    replies[:] = [_http_error(400, "max_tokens: too large")]
    with pytest.raises(LLMError, match="400: max_tokens: too large"):
        client.generate(_request())

    replies[:] = [_ok('{"languages": ["e', stop="max_tokens")]
    cut = client.generate(_request())
    assert (cut.text, cut.finish_reason) == ('{"languages": ["e', "max_tokens")

    replies[:] = [_ok(stop="refusal")]
    with pytest.raises(LLMError, match="refusal"):
        client.generate(_request())

    def offline(request: urllib.request.Request, timeout: float) -> _Reply:
        raise urllib.error.URLError("[Errno -3] Temporary failure in name resolution")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(LLMError, match="cannot reach the Claude API"):
        client.generate(_request())


def test_missing_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY is not set"):
        AnthropicClient("claude-haiku-5-5")
