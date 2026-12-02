"""Model calls: provider-agnostic client, response cache, prompts, read and locate."""

from soil_report_extraction.extract.cache import CachedClient, CallBudgetExceeded
from soil_report_extraction.extract.client import (
    DEFAULT_MODEL,
    ImagePart,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    PdfPart,
    TextPart,
    make_client,
)
from soil_report_extraction.extract.extractor import (
    CallResult,
    ResponseParseError,
    merge_drafts,
    parse_response,
    read_then_locate,
)
from soil_report_extraction.extract.prompt import (
    PROMPT_VERSION,
    ExtractionCall,
    build_locate_calls,
    build_read_calls,
    render_calls,
    render_request,
)

__all__ = [
    "DEFAULT_MODEL",
    "PROMPT_VERSION",
    "CachedClient",
    "CallBudgetExceeded",
    "CallResult",
    "ExtractionCall",
    "ImagePart",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "ResponseParseError",
    "PdfPart",
    "TextPart",
    "build_locate_calls",
    "build_read_calls",
    "merge_drafts",
    "render_calls",
    "make_client",
    "parse_response",
    "read_then_locate",
    "render_request",
]
