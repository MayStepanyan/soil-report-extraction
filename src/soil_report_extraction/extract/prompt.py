"""Prompts and calls: read each page, then locate its values. English only, with no label
synonyms in other languages. Bump PROMPT_VERSION on every change."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from soil_report_extraction.extract.client import ImagePart, LLMRequest, Part, PdfPart, TextPart
from soil_report_extraction.extract.llm_schema import (
    LocateItem,
    ReadReport,
    SegmentDocument,
    locate_items,
    locate_schema,
    response_schema,
)
from soil_report_extraction.ingest import DocumentIndex, Ingested, Page
from soil_report_extraction.schema import FIELDS, ReportDraft

PROMPT_VERSION = "c10"
HEADER_LINES = 25  # lines of page 1 given to later pages when there is no other context

_RULES = """\
You read soil laboratory reports and return their content as JSON matching the given schema.
Reports come from any lab and any language; labels may be abbreviated.

Measurements
- A measurement is a soil property the lab measured or calculated for a sample.
- Copy raw_label, raw_value and raw_unit exactly as printed. Never convert units, never change \
decimal separators, never round. Keep "<" or ">" in raw_value (e.g. "< 140").
- If the unit is printed inside the label (e.g. "Sand %", "K ppm"), put it in raw_unit too.
- Map each measurement to one parameter key from the list below. Organic carbon and organic \
matter are different keys. If nothing fits, use "other" and keep the raw label.
- method: the extraction or analysis method if the report states it (row, column, footer or a \
methods section), e.g. "Olsen", "Mehlich-3", "CaCl2 0.01 M", "water 1:2", "Kjeldahl"; else null.
- basis: "measured" for lab measurements, "calculated" for values derived by the lab (e.g. \
nutrient stocks per hectare), "unknown" if unclear.
- chemical_form: only when the lab states the form, e.g. "P2O5", "K2O"; else null.
- Per-area values (kg/ha, g/ha, lb/A) are measurements with basis "calculated". When the same \
nutrient is also given as a concentration (mg/kg, ppm, mmol/kg), extract both.
- The *_stock keys are area-based amounts only (kg/ha, g/ha). A value labelled "stock" but given \
per mass of soil (mg/kg, mmol+/kg, mg/100 g) is not a *_stock key: map it by what was measured \
(total nitrogen in mg/kg is total_nitrogen, an exchangeable cation in mmol+/kg is its \
*_exchangeable key), or "other" if no key fits.
- Extract each printed value once: the same value printed twice in the same unit on this page \
is one entry.

Lab interpretation (never a measurement)
- Target or optimum ranges, ratings (low / optimum / high, deficient / exceeds, letter grades), \
fertilizer or lime recommendations and free-text advice go to interpretations, with \
related_ref pointing to the measurement they belong to.
- Numbers inside recommendations or target ranges are never measurements.

Samples and metadata
- One sample per lab sample. If the report has no sample code, use sample_id "S1".
- Dates: raw as printed, normalized as "YYYY-MM-DD". Read day/month order from the lab's \
country and other dates in the report.
- Depth: raw as printed, normalized as "top-bottom" in cm (e.g. "0-30").

Parameter keys (key: meaning, canonical unit)
"""

_READ_RULES = """\
One page at a time
- You see one page of the report. Extract only what is printed on this page. Do not give \
locations.
- If this page does not print the sample code, take it from the report context (sample codes in \
the order the results list them, and the table header); if there is none, use "S1".
- Report metadata (lab, report id, dates) only if it is printed on this page.
- Extract every value on the page: every sample, every parameter, however many. The answer has \
no length limit; never stop early or leave values out.
"""


def _field_table() -> str:
    lines = [
        f"- {spec.key}: {spec.description} ({spec.canonical_unit or 'as printed'})"
        for spec in FIELDS.values()
    ]
    lines.append("- other: anything else (keep raw_label)")
    return "\n".join(lines)


def system_prompt() -> str:
    """The read prompt."""
    return f"{_RULES}{_field_table()}\n\n{_READ_RULES}"


LOCATE_SYSTEM = """\
You locate values that were already read from one page of a soil laboratory report.
The values are final: do not re-read, correct, add or skip any.

Word numbers
- The text lists every word with a number: [12]8,24 means the word "8,24" is word 12. Lines \
follow the visual rows of the page.
- Use the page image to see which row, column and sample each value belongs to, and the text \
to cite its words. Use only numbers from the text.

Answer every listed key, once, in the listed order. For each, give
- value_word_ids: the numbers of the value only (including a separate "<" word), never the \
label or unit. Usually 1 to 3 numbers.
- label_word_ids: for measurements, the numbers of the row or column label; else [].
- When the same text is printed more than once, take the copy in this item's own row and \
sample column.
- If the value's words are not in the text, return [].
"""


@dataclass(frozen=True)
class ExtractionCall:
    """One model request and what is needed to read its answer back."""

    pages: tuple[int, ...]
    request: LLMRequest
    word_ids: Mapping[int, str]  # number shown to the model -> page-index word ID
    step: str  # "read" or "locate"
    items: tuple[LocateItem, ...] = ()  # locate calls: what to find


def _numbered(pages: Sequence[Page]) -> tuple[str, dict[int, str]]:
    """Pages as numbered lines; numbers start at 1 and run across the given pages."""
    table: dict[int, str] = {}
    blocks: list[str] = []
    for page in pages:
        source = {"pdf_text": "text layer", "ocr": "OCR", "none": "no text"}[page.text_source]
        words = {w.id: w.text for w in page.words}
        lines = [f"=== Page {page.number} ({source}) ==="]
        for line in page.lines:
            shown = []
            for word_id in line.word_ids:
                number = len(table) + 1
                table[number] = word_id
                shown.append(f"[{number}]{words[word_id]}")
            lines.append(" ".join(shown))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), table


def _plain(page: Page) -> str:
    source = {"pdf_text": "text layer", "ocr": "OCR", "none": "no text"}[page.text_source]
    words = {w.id: w.text for w in page.words}
    lines = [" ".join(words[i] for i in line.word_ids) for line in page.lines]
    return "\n".join([f"=== Page {page.number} ({source}) ===", *lines])


def _header(index: DocumentIndex) -> str:
    first = index.pages[0]
    words = {w.id: w.text for w in first.words}
    lines = [" ".join(words[i] for i in line.word_ids) for line in first.lines[:HEADER_LINES]]
    return "\n".join(lines)


def _image(ingested: Ingested, page: int) -> list[Part]:
    for image in ingested.images:
        if image.page == page:
            return [
                TextPart(f"Image of page {page}:"),
                ImagePart(image.png, "image/png", label=f"page {page}"),
            ]
    return []


def _context(document: SegmentDocument, total: int) -> str:
    lines = [f"Report context: pages {document.first_page}-{document.last_page} of {total}."]
    if document.lab_name:
        lines.append(f"Lab: {document.lab_name}")
    if document.report_id:
        lines.append(f"Report id: {document.report_id}")
    if document.sample_ids:
        lines.append("Sample codes, in order: " + ", ".join(document.sample_ids))
    if document.table_header:
        lines.append(f"Results table header: {document.table_header}")
    return "\n".join(lines)


def build_read_calls(
    ingested: Ingested, pages: Sequence[int], documents: Mapping[int, SegmentDocument]
) -> list[ExtractionCall]:
    """Read step: one call per page, with its document's context when there is one
    (else the first lines of page 1)."""
    index = ingested.index
    total = len(index.pages)
    by_number = {page.number: page for page in index.pages}
    calls: list[ExtractionCall] = []
    for number in pages:
        page = by_number[number]
        parts: list[Part] = []
        if number in documents:
            parts.append(TextPart(_context(documents[number], total)))
        elif number != 1 and index.pages[0].words:
            parts.append(TextPart("Context, first lines of page 1:\n" + _header(index)))
        if page.words:
            parts.append(TextPart(_plain(page)))
        parts += _image(ingested, number)
        parts.append(TextPart(f"Return the JSON for page {number} of {total}."))
        request = LLMRequest(
            system=system_prompt(),
            parts=tuple(parts),
            response_schema=response_schema(ReadReport),
        )
        calls.append(ExtractionCall(pages=(number,), request=request, word_ids={}, step="read"))
    return calls


def build_locate_calls(ingested: Ingested, draft: ReportDraft) -> list[ExtractionCall]:
    """Locate step: one call per page that has read items and words."""
    by_page: dict[int, list[LocateItem]] = {}
    for item in locate_items(draft):
        by_page.setdefault(item.page, []).append(item)
    calls: list[ExtractionCall] = []
    for page in ingested.index.pages:
        items = by_page.get(page.number)
        if not items or not page.words:
            continue
        text, table = _numbered([page])
        parts: list[Part] = [
            TextPart("Text with word numbers:\n\n" + text),
            *_image(ingested, page.number),
            TextPart("Items to locate:\n" + "\n".join(item.line for item in items)),
            TextPart("Return the word numbers for every item."),
        ]
        request = LLMRequest(
            system=LOCATE_SYSTEM,
            parts=tuple(parts),
            response_schema=locate_schema([item.key for item in items]),
        )
        calls.append(
            ExtractionCall(
                pages=(page.number,),
                request=request,
                word_ids=table,
                step="locate",
                items=tuple(items),
            )
        )
    return calls


def render_request(request: LLMRequest) -> str:
    """Human-readable dump of a request (images shown as placeholders) for the run folder."""
    chunks: Sequence[str] = [
        "##### SYSTEM",
        request.system,
        "##### USER",
        *(
            part.text
            if isinstance(part, TextPart)
            else f"<{'pdf' if isinstance(part, PdfPart) else 'image'}: {part.label}, "
            f"{len(part.data)} bytes>"
            for part in request.parts
        ),
    ]
    return "\n\n".join(chunks)


def render_calls(calls: Sequence[ExtractionCall]) -> str:
    """Dump of several calls for the run folder."""
    if len(calls) == 1:
        return render_request(calls[0].request)
    return "\n\n".join(
        f"########## CALL {i} ({c.step}, page {', '.join(map(str, c.pages))})\n\n"
        + render_request(c.request)
        for i, c in enumerate(calls, start=1)
    )
