"""Gemini adapter (`gemini` extra); key from GEMINI_API_KEY or GOOGLE_API_KEY. Uses v1beta,
where system instructions and JSON-schema output are enabled."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from soil_report_extraction.extract.client import (
    ImagePart,
    LLMError,
    LLMRequest,
    LLMResponse,
    PdfPart,
    TextPart,
)

API_VERSION = "v1beta"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRIES = 3
MAX_WAIT_S = 65.0  # free tier asks for up to a minute after a 429
_RETRY_IN = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)


class GeminiClient:
    """Gemini over the google-genai SDK."""

    provider = "gemini"

    def __init__(self, model: str, api_key: str | None = None, client: Any = None) -> None:
        self.model = model
        if client is not None:  # tests inject a fake
            self._client = client
            return
        from google import genai
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set (put it in the environment or in .env)")
        self._client = genai.Client(
            api_key=key, http_options=types.HttpOptions(api_version=API_VERSION)
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        from google.genai import errors, types

        parts: list[types.Part] = []
        for part in request.parts:
            if isinstance(part, TextPart):
                parts.append(types.Part.from_text(text=part.text))
            elif isinstance(part, ImagePart | PdfPart):
                parts.append(types.Part.from_bytes(data=part.data, mime_type=part.mime_type))
        config = types.GenerateContentConfig(
            system_instruction=request.system,
            response_mime_type="application/json",
            response_json_schema=dict(request.response_schema),
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
        )
        started = time.perf_counter()
        for attempt in range(RETRIES + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=[types.Content(role="user", parts=parts)],
                    config=config,
                )
                break
            except errors.APIError as error:
                if error.code in RETRY_STATUS and attempt < RETRIES:
                    asked = _RETRY_IN.search(str(error.message))
                    time.sleep(
                        min(float(asked.group(1)) + 1 if asked else 2 ** (attempt + 1), MAX_WAIT_S)
                    )
                    continue
                raise LLMError(f"Gemini API error {error.code}: {error.message}") from error
            except Exception as error:  # network errors; httpx types vary by version
                if attempt < RETRIES:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise LLMError(
                    f"cannot reach Gemini ({type(error).__name__}: {error}); check the network, "
                    "DNS or proxy (generativelanguage.googleapis.com)"
                ) from error
        latency = time.perf_counter() - started

        candidates = response.candidates or []
        finish = candidates[0].finish_reason if candidates else None
        text = response.text or ""
        if not text:
            raise LLMError(f"Gemini returned no text (finish reason: {finish})")
        usage = response.usage_metadata
        output_tokens = None
        if usage is not None:
            output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        return LLMResponse(
            text=text,
            model=response.model_version or self.model,
            input_tokens=usage.prompt_token_count if usage else None,
            output_tokens=output_tokens,
            latency_s=latency,
            finish_reason=str(finish) if finish is not None else None,
        )
