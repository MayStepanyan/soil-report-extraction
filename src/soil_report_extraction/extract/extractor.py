"""Run the model calls and turn the answers into one `ReportDraft`."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TypeVar

from pydantic import ValidationError

from soil_report_extraction.extract.client import LLMClient, LLMError, LLMResponse, TextPart
from soil_report_extraction.extract.llm_schema import (
    LocateAnswer,
    Locations,
    ReadReport,
    SegmentDocument,
    apply_locations,
    read_locations,
    read_to_draft,
)
from soil_report_extraction.extract.prompt import (
    ExtractionCall,
    build_locate_calls,
    build_read_calls,
)
from soil_report_extraction.extract.refine import search
from soil_report_extraction.ingest import Ingested, words_by_id
from soil_report_extraction.schema import (
    InterpretationDraft,
    MeasurementDraft,
    Parameter,
    ReportDraft,
    SampleDraft,
)

log = logging.getLogger(__name__)


class ResponseParseError(LLMError):
    """The model answered, but not with JSON matching the schema."""


@dataclass(frozen=True)
class CallResult:
    """One call: its response, the parsed draft or the error."""

    call: ExtractionCall
    response: LLMResponse | None = None
    draft: ReportDraft | None = None
    error: str | None = None


def _unknown_parameters_to_other(text: str) -> tuple[str, list[str]]:
    """A parameter key outside the list becomes "other" instead of failing the whole page."""
    try:
        answer = json.loads(text)
        measurements = answer["measurements"]
    except (ValueError, TypeError, KeyError):
        return text, []
    if not isinstance(measurements, list):
        return text, []
    known = {p.value for p in Parameter}
    warnings = []
    for m in measurements:
        parameter = m.get("parameter") if isinstance(m, dict) else None
        if isinstance(parameter, str) and parameter not in known:
            warnings.append(
                f"unknown parameter {parameter!r} for {m.get('raw_label')!r} read as other"
            )
            m["parameter"] = Parameter.OTHER.value
    return (json.dumps(answer), warnings) if warnings else (text, [])


def parse_response(text: str, page: int) -> ReportDraft:
    """One page's read answer, with no locations yet."""
    text, warnings = _unknown_parameters_to_other(text)
    try:
        draft = read_to_draft(ReadReport.model_validate_json(text), page)
    except ValidationError as error:
        raise ResponseParseError(f"response does not match the schema: {error}") from error
    return draft.model_copy(update={"warnings": (*draft.warnings, *warnings)})


def _cut_off(response: LLMResponse) -> bool:
    reason = (response.finish_reason or "").lower()
    return reason in {"length", "max_tokens"} or reason.endswith("max_tokens")


def _parse_error(response: LLMResponse, error: Exception) -> str:
    if _cut_off(response):
        return (
            f"the model's answer was cut off at {response.output_tokens} output tokens "
            "(often a repetition loop in small models; see response.json in Debug)"
        )
    return str(error)


def _call(call: ExtractionCall, client: LLMClient) -> CallResult:
    pages = ",".join(map(str, call.pages))
    try:
        response = client.generate(call.request)
    except LLMError as error:
        log.warning(
            "%s pages=%s %s:%s failed: %s", call.step, pages, client.provider, client.model, error
        )
        return CallResult(call=call, error=str(error))
    log.info(
        "%s pages=%s %s:%s %s tokens=%s/%s %.1fs finish=%s",
        call.step,
        pages,
        client.provider,
        client.model,
        "cached" if response.cached else "live",
        response.input_tokens,
        response.output_tokens,
        response.latency_s or 0.0,
        response.finish_reason,
    )
    return CallResult(call=call, response=response)


LAZY_SHARE = 0.2  # fewer values than this share of the page's numbers: read the page again
LAZY_MIN_NUMBERS = 12


def _read_once(call: ExtractionCall, client: LLMClient) -> CallResult:
    result = _call(call, client)
    if result.response is None:
        return result
    try:
        draft = parse_response(result.response.text, call.pages[0])
    except ResponseParseError as error:
        return replace(result, error=_parse_error(result.response, error))
    return replace(result, draft=draft)


def _retry_note(result: CallResult, numbers: int) -> str | None:
    """Why this page should be read again, as a note to the model; None when it should not."""
    if result.error is not None:
        if "call budget" in result.error or "is not set" in result.error:
            return None
        return (
            f"A previous answer for this page could not be used ({result.error[:200]}). "
            "Answer again with the complete JSON."
        )
    assert result.draft is not None
    found = len(result.draft.measurements)
    if numbers >= LAZY_MIN_NUMBERS and found < LAZY_SHARE * numbers:
        return (
            f"A previous answer listed {found} values, but this page prints {numbers} numbers. "
            "Read the page again and list every measured value; numbers in ranges, ratings or "
            "recommendations are not values."
        )
    return None


def _read(call: ExtractionCall, client: LLMClient, numbers: int) -> list[CallResult]:
    """One page's read, asked once more when the answer failed, was cut off or looks lazy.
    The kept answer carries the draft; a replaced one keeps only its response."""
    first = _read_once(call, client)
    note = _retry_note(first, numbers)
    if note is None:
        return [first]
    request = replace(call.request, parts=(*call.request.parts, TextPart(note)))
    second = _read_once(replace(call, request=request), client)
    page = call.pages[0]
    if second.draft is None:
        if first.draft is not None:
            return [first, replace(second, error=None)]
        return [replace(first, error=None), second]
    if first.draft is not None and len(first.draft.measurements) >= len(second.draft.measurements):
        return [first, replace(second, draft=None)]
    why = first.error or f"{len(first.draft.measurements) if first.draft else 0} values"
    warning = f"read again ({why[:120]}); kept the second answer"
    kept = second.draft.model_copy(update={"warnings": (*second.draft.warnings, warning)})
    log.info("read pages=%s: %s", page, warning)
    return [replace(first, draft=None, error=None), replace(second, draft=kept)]


T = TypeVar("T")


def _in_parallel(
    run: Callable[[ExtractionCall], T], calls: Sequence[ExtractionCall], concurrency: int
) -> list[T]:
    """Results in call order; synchronous clients run on a thread pool."""
    if len(calls) <= 1 or concurrency <= 1:
        return [run(call) for call in calls]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(run, calls))


@dataclass(frozen=True)
class TwoStepResult:
    """The read result, then one per locate call. `draft` is None when the read failed."""

    results: list[CallResult]
    draft: ReportDraft | None = None
    error: str | None = None


def read_then_locate(
    ingested: Ingested,
    client: LLMClient,
    *,
    pages: Sequence[int],
    documents: Mapping[int, SegmentDocument],
    concurrency: int = 1,
) -> TwoStepResult:
    """Read each page with its document's context, merge, then locate page by page. A page whose
    call fails keeps no values (read) or no locations (locate); the others go on."""
    calls = build_read_calls(ingested, pages, documents)
    numbers = {
        p.number: sum(any(ch.isdigit() for ch in w.text) for w in p.words)
        for p in ingested.index.pages
    }
    groups = _in_parallel(
        lambda call: _read(call, client, numbers.get(call.pages[0], 0)), calls, concurrency
    )
    reads = [result for group in groups for result in group]
    drafts = [(r.call.pages, r.draft) for r in reads if r.draft is not None]
    if not drafts:
        return TwoStepResult(results=reads, error="; ".join(_errors(reads)) or "no answer")
    tags = _report_tags(documents, pages)
    if tags:
        drafts = [(p, _tag_samples(d, tags[p[0]])) for p, d in drafts]
    merged = merge_drafts(drafts)
    merged = merged.model_copy(update={"warnings": (*merged.warnings, *_errors(reads))})

    blank = [p.number for p in ingested.index.pages if p.number in pages and not p.words]
    if blank:
        note = f"page(s) {', '.join(map(str, blank))} have no words (no text layer or OCR)"
        merged = merged.model_copy(update={"warnings": (*merged.warnings, f"{note}: not located")})
    located = _in_parallel(
        lambda call: _call(call, client), build_locate_calls(ingested, merged), concurrency
    )
    words = words_by_id(ingested.index)
    found: Locations = {}
    results: list[CallResult] = list(reads)
    warnings: list[str] = []
    for result in located:
        call = result.call
        if result.response is not None:
            try:
                answer = LocateAnswer.model_validate_json(result.response.text)
            except ValidationError as error:
                result = replace(result, error=_parse_error(result.response, error))
            else:
                texts = {n: words[i].text for n, i in call.word_ids.items()}
                found.update(read_locations(answer, list(call.items), call.word_ids, texts))
        if result.error is not None:
            warnings.append(f"page {call.pages[0]}: values not located: {result.error}")
        results.append(result)
    searched = _search_uncited(ingested, merged, found)
    if searched:
        warnings.append(f"{searched} value(s) the model did not cite were found by text search")
    draft = apply_locations(merged, found)
    draft = draft.model_copy(update={"warnings": (*draft.warnings, *warnings)})
    return TwoStepResult(results=results, draft=draft)


def _search_uncited(ingested: Ingested, draft: ReportDraft, found: Locations) -> int:
    """Cite in code the values the locate call left without words; `found` is updated."""
    pages = {p.number: p for p in ingested.index.pages}
    lines_of: dict[int, list[list[tuple[str, str]]]] = {}
    count = 0
    for n, m in enumerate(draft.measurements, start=1):
        key = f"m{n}"
        if (key in found and found[key][0]) or m.page not in pages:
            continue
        if m.page not in lines_of:
            page = pages[m.page]
            text = {w.id: w.text for w in page.words}
            lines_of[m.page] = [[(i, text[i]) for i in line.word_ids] for line in page.lines]
        ids = search(lines_of[m.page], m.raw_value, m.raw_label)
        if ids:
            found[key] = (tuple(ids), found[key][1] if key in found else ())
            count += 1
    return count


def _errors(results: Sequence[CallResult]) -> list[str]:
    return [f"page {', '.join(map(str, r.call.pages))}: {r.error}" for r in results if r.error]


def _report_tags(documents: Mapping[int, SegmentDocument], pages: Sequence[int]) -> dict[int, str]:
    """Page -> report tag when the pages span several reports, so their sample codes stay apart."""
    reports = list(dict.fromkeys(id(documents[p]) for p in pages if p in documents))
    found = [documents[p] for p in pages if p in documents]
    ids = {d.report_id.strip() for d in found if d.report_id and d.report_id.strip()}
    labs = {" ".join(d.lab_name.lower().split()) for d in found if d.lab_name}
    # a report printed one page per sample comes back as several documents of one lab
    if len(reports) < 2 or (len(ids) < 2 and len(labs) < 2):
        return {}
    tags: dict[int, str] = {}
    for page in pages:
        document = documents.get(page)
        if document is None:
            continue
        n = reports.index(id(document)) + 1
        tags[page] = document.report_id or f"report {n}"
    return tags


def _rename_samples(draft: ReportDraft, rename: Callable[[str], str]) -> ReportDraft:
    def new(sample_id: str | None) -> str | None:
        return rename(sample_id) if sample_id else sample_id

    return draft.model_copy(
        update={
            "samples": tuple(
                s.model_copy(update={"sample_id": new(s.sample_id)}) for s in draft.samples
            ),
            "measurements": tuple(
                m.model_copy(update={"sample_id": new(m.sample_id)}) for m in draft.measurements
            ),
            "interpretations": tuple(
                i.model_copy(update={"sample_id": new(i.sample_id)}) for i in draft.interpretations
            ),
        }
    )


def _tag_samples(draft: ReportDraft, tag: str) -> ReportDraft:
    return _rename_samples(draft, lambda sample_id: f"{tag} / {sample_id}")


def _tokens(sample_id: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", sample_id.casefold()))


def _within(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    n = len(short)
    return 0 < n < len(long) and any(long[i : i + n] == short for i in range(len(long) - n + 1))


def _sample_aliases(drafts: Sequence[ReportDraft]) -> dict[str, str]:
    """Short sample ids read on one page ("A6") mapped to the one longer id they are part of on
    another page ("N4: A6"). Ids listed together on one page are distinct samples, never merged."""
    ids: dict[str, set[int]] = {}
    for n, draft in enumerate(drafts):
        for sample_id in (
            *(s.sample_id for s in draft.samples),
            *(m.sample_id for m in draft.measurements),
        ):
            ids.setdefault(sample_id, set()).add(n)
    aliases: dict[str, str] = {}
    for short, short_pages in ids.items():
        longer = [
            long
            for long, pages in ids.items()
            if _within(_tokens(short), _tokens(long)) and not pages & short_pages
        ]
        widest = [a for a in longer if not any(_within(_tokens(a), _tokens(b)) for b in longer)]
        if len(widest) == 1:
            aliases[short] = widest[0]
    return aliases


def merge_drafts(parts: Sequence[tuple[tuple[int, ...], ReportDraft]]) -> ReportDraft:
    """One draft from per-page drafts: metadata from the first page that has it, samples merged
    by id, refs made unique per page ("p2.m1") so interpretations still point to their value."""
    if len(parts) == 1:
        return parts[0][1]
    aliases = _sample_aliases([draft for _, draft in parts])
    parts = [(pages, _rename_samples(d, lambda s: aliases.get(s, s))) for pages, d in parts]
    samples: dict[str, SampleDraft] = {}
    measurements: list[MeasurementDraft] = []
    interpretations: list[InterpretationDraft] = []
    languages: list[str] = []
    warnings = [f"sample {short!r} read as {long!r}" for short, long in aliases.items()]
    lab = report_id = report_date = None
    for pages, draft in parts:
        tag = "p" + "-".join(map(str, pages))
        lab = lab or draft.lab_name
        report_id = report_id or draft.report_id
        report_date = report_date or draft.report_date
        languages += [lang for lang in draft.languages if lang not in languages]
        warnings += [f"page {tag[1:]}: {w}" for w in draft.warnings]
        for sample in draft.samples:
            known = samples.get(sample.sample_id)
            if known is None:
                samples[sample.sample_id] = sample
                continue
            located = bool(known.grounding.word_ids)
            samples[sample.sample_id] = known.model_copy(
                update={
                    "depth_cm": known.depth_cm or sample.depth_cm,
                    "sampling_date": known.sampling_date or sample.sampling_date,
                    "field_or_plot": known.field_or_plot or sample.field_or_plot,
                    "grounding": known.grounding if located else sample.grounding,
                    "page": known.page or sample.page,
                }
            )
        measurements += [m.model_copy(update={"ref": f"{tag}.{m.ref}"}) for m in draft.measurements]
        interpretations += [
            i.model_copy(
                update={"related_ref": f"{tag}.{i.related_ref}" if i.related_ref else None}
            )
            for i in draft.interpretations
        ]
    return ReportDraft(
        lab_name=lab,
        report_id=report_id,
        report_date=report_date,
        languages=tuple(languages),
        samples=tuple(samples.values()),
        measurements=tuple(measurements),
        interpretations=tuple(interpretations),
        warnings=tuple(warnings),
    )
