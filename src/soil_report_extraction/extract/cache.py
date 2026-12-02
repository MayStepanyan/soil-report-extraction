"""Live-call budget around any client, with an optional response cache: an identical request is
answered from disk."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from soil_report_extraction.extract.client import (
    ImagePart,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    PdfPart,
    TextPart,
)


class CallBudgetExceeded(LLMError):
    """More live calls than allowed in this process."""


def request_key(provider: str, model: str, request: LLMRequest) -> str:
    """Hash of everything that determines the answer."""
    parts: list[dict[str, str]] = []
    for part in request.parts:
        if isinstance(part, TextPart):
            parts.append({"text": part.text})
        elif isinstance(part, ImagePart | PdfPart):
            digest = hashlib.sha256(part.data).hexdigest()
            parts.append({"image": digest, "mime": part.mime_type})
    payload: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "system": request.system,
        "parts": parts,
        "schema": request.response_schema,
        "temperature": request.temperature,
        "max_output_tokens": request.max_output_tokens,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class CachedClient:
    """Caps live calls; with a `cache_dir`, answers repeated requests from disk."""

    def __init__(self, cache_dir: Path | None, inner: LLMClient, *, max_calls: int = 1) -> None:
        self.cache_dir = cache_dir
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.max_calls = max_calls
        self.live_calls = 0
        self._lock = threading.Lock()  # calls run on worker threads (one per page)

    def generate(self, request: LLMRequest) -> LLMResponse:
        path = None
        if self.cache_dir is not None:
            path = self.cache_dir / f"{request_key(self.provider, self.model, request)}.json"
            if path.exists():
                stored = json.loads(path.read_text(encoding="utf-8"))
                return replace(LLMResponse(**stored["response"]), cached=True)
        with self._lock:
            if self.live_calls >= self.max_calls:
                raise CallBudgetExceeded(
                    f"call budget of {self.max_calls} live call(s) used up; "
                    "raise --max-calls to allow more"
                )
            self.live_calls += 1
        response = self.inner.generate(request)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"provider": self.provider, "model": self.model, "response": asdict(response)}
            path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return response
