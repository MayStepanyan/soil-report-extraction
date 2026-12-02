"""Provider-agnostic model interface: text + images in, JSON (matching a schema) out."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_MODEL = "anthropic:claude-haiku-5-5"


class LLMError(RuntimeError):
    """The provider failed or returned nothing usable."""


@dataclass(frozen=True)
class TextPart:
    text: str


@dataclass(frozen=True)
class ImagePart:
    data: bytes
    mime_type: str = "image/png"
    label: str = ""  # e.g. "page 1"; shown in the prompt dump, not sent


@dataclass(frozen=True)
class PdfPart:
    """A whole PDF; both providers read PDFs natively."""

    data: bytes
    label: str = ""
    mime_type: str = "application/pdf"


Part = TextPart | ImagePart | PdfPart


@dataclass(frozen=True)
class LLMRequest:
    """System prompt, user parts and the JSON Schema the answer must follow."""

    system: str
    parts: tuple[Part, ...]
    response_schema: Mapping[str, Any]
    temperature: float | None = None
    max_output_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    """The answer's JSON text with usage."""

    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    finish_reason: str | None = None
    cached: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Anything that answers an `LLMRequest`."""

    provider: str
    model: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...


def make_client(spec: str) -> LLMClient:
    """`provider:model`, e.g. `gemini:gemini-3.1-flash-lite` or `anthropic:claude-haiku-5-5`.
    SDKs are imported only when used."""
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"model spec must be 'provider:model', got {spec!r}")
    if provider == "gemini":
        from soil_report_extraction.extract.gemini import GeminiClient

        return GeminiClient(model)
    if provider == "anthropic":
        from soil_report_extraction.extract.anthropic import AnthropicClient

        return AnthropicClient(model)
    raise ValueError(f"unknown provider {provider!r} (available: gemini, anthropic)")
