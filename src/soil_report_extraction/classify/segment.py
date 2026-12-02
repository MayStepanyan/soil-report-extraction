"""One small call over the whole file: which documents it holds, on which pages, and the context
each page needs (lab, report id, sample codes, table header)."""

from __future__ import annotations

from pydantic import ValidationError

from soil_report_extraction.extract.client import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    PdfPart,
    TextPart,
)
from soil_report_extraction.extract.llm_schema import Segmentation, response_schema
from soil_report_extraction.ingest import Ingested

SEGMENT_PROMPT_VERSION = "s2"

SYSTEM = """\
You split a file of laboratory documents into its documents. A file may hold one report or \
several (e.g. two soil reports, or a soil report followed by an invoice).
For each document give its first and last page, its type, and what is printed on it:
- soil_lab_report: results of a soil analysis (pH, nutrients, texture, CEC, organic matter, ...).
- plant_tissue_report: analysis of leaves, fruit or other plant material.
- water_report: analysis of irrigation, drinking or waste water.
- manure_report: analysis of manure, compost, slurry or other fertiliser material.
- other: anything else (invoice, letter, form, unrelated document).
Every page belongs to exactly one document. A report printed one page per sample, or with its \
table continued over several pages, is one document. Copy names, ids, sample codes and table headings \
exactly as printed; never translate them.
"""


def build_request(ingested: Ingested, pdf: bytes) -> LLMRequest:
    """The whole PDF, with its page count."""
    pages = len(ingested.index.pages)
    parts = (
        TextPart(f"The file has {pages} page(s)."),
        PdfPart(pdf, label="report.pdf"),
        TextPart("List the documents in this file."),
    )
    return LLMRequest(system=SYSTEM, parts=parts, response_schema=response_schema(Segmentation))


def segment_with_model(
    ingested: Ingested, client: LLMClient, pdf: bytes
) -> tuple[Segmentation | None, LLMResponse | None, str | None]:
    """(segmentation, response, error). A failed or unreadable answer gives None."""
    try:
        response = client.generate(build_request(ingested, pdf))
    except LLMError as error:
        return None, None, str(error)
    try:
        answer = Segmentation.model_validate_json(response.text)
    except ValidationError as error:
        return None, response, f"unreadable segmentation answer: {error.errors()[0]['msg']}"
    if not any(d.first_page <= d.last_page for d in answer.documents):
        return None, response, "the segmentation lists no documents"
    return answer, response, None
