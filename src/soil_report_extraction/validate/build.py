"""Turn an extractor's `ReportDraft` into a checked `ReportExtraction`.

Model mistakes never crash a run: unknown word IDs, samples or references become checks or
document warnings, and the affected values go to review.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

from soil_report_extraction.extract.refine import search
from soil_report_extraction.ingest import DocumentIndex, words_by_id
from soil_report_extraction.schema import (
    FIELDS,
    BBox,
    CheckResult,
    DepthRange,
    Evidence,
    Grounding,
    LabInterpretation,
    Located,
    Measurement,
    MeasurementDraft,
    MetadataDraft,
    ReportDraft,
    ReportExtraction,
    RunInfo,
    Sample,
)
from soil_report_extraction.validate import rules
from soil_report_extraction.validate.numbers import (
    DecimalStyle,
    NumberError,
    ParsedNumber,
    detect_decimal_style,
    parse_number,
)
from soil_report_extraction.validate.reread import ValueReader
from soil_report_extraction.validate.scoring import score
from soil_report_extraction.validate.units import (
    CleanUnit,
    clean_unit,
    conversion_factor,
    is_unitless,
)

NO_BOX = (0.0, 0.0, 0.0, 0.0)
_NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\s*$")
_US_ADDRESS = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b|\bUSA\b|\bUnited States\b")
_NOT_REPORTED = frozenset({"", "-", "–", "—", "--", "/"})  # a cell the lab left without a result
_DEPTH = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*$")


class _Index:
    def __init__(self, index: DocumentIndex) -> None:
        self.words = words_by_id(index)
        self.pages = {page.number: page for page in index.pages}
        self.lines = {
            word_id: [(i, self.words[i].text) for i in line.word_ids]
            for page in index.pages
            for line in page.lines
            for word_id in line.word_ids
        }

    def locate(self, word_ids: Sequence[str]) -> rules.Located:
        found = tuple(self.words[i] for i in word_ids if i in self.words)
        unknown = tuple(i for i in word_ids if i not in self.words)
        return rules.Located(words=found, unknown_ids=unknown)

    def evidence(self, grounding: Grounding) -> Evidence | None:
        """Evidence from word IDs, on the first page they are on."""
        located = self.locate(grounding.word_ids).words
        if located:
            page = _page_number(located[0].id)
            on_page = [w for w in located if _page_number(w.id) == page]
            return Evidence(
                page=page,
                bbox=rules.union_box(on_page),
                word_ids=tuple(w.id for w in on_page),
                source_text=" ".join(w.text for w in on_page),
            )
        return None

    def unit_evidence(self, raw_unit: str | None, *anchors: Grounding) -> Evidence | None:
        """The printed unit on the value's line, else on the label's line."""
        if not raw_unit:
            return None
        for anchor in anchors:
            if anchor.word_ids and anchor.word_ids[0] in self.lines:
                ids = search([self.lines[anchor.word_ids[0]]], raw_unit, "")
                if ids:
                    return self.evidence(Grounding(word_ids=tuple(ids)))
        return None


def _page_number(word_id: str) -> int:
    return int(word_id.split("_", 1)[0].removeprefix("p"))


def _parse(raw: str, style: DecimalStyle | None) -> tuple[ParsedNumber | None, str | None]:
    try:
        return parse_number(raw, style), None
    except NumberError as error:
        return None, str(error)


def _value_box(located: rules.Located) -> tuple[int, BBox] | None:
    if not located.words:
        return None
    page = _page_number(located.words[0].id)
    return page, rules.union_box([w for w in located.words if _page_number(w.id) == page])


def _measurement_facts(
    draft: MeasurementDraft,
    index: _Index,
    style: DecimalStyle | None,
    advice_word_ids: frozenset[str],
    reader: ValueReader | None = None,
) -> rules.MeasurementFacts:
    parsed, parse_error = _parse(draft.raw_value, style)
    unit: CleanUnit | None = None
    if draft.raw_unit and not is_unitless(draft.raw_unit):
        unit = clean_unit(draft.raw_unit)
    spec = FIELDS.get(draft.parameter)
    unit_out: str | None = None
    value_in_unit: float | None = None
    if spec is not None and spec.canonical_unit is not None:
        if unit is None and spec.canonical_unit == "pH":
            factor: float | None = 1.0
        elif unit is not None:
            factor = conversion_factor(unit, spec.canonical_unit)
        else:
            factor = None
        if factor is not None:
            unit_out = spec.canonical_unit
            if parsed is not None and parsed.value is not None:
                value_in_unit = parsed.value * factor
    value = index.locate(draft.value.word_ids)
    reread = None
    where = _value_box(value) if reader is not None else None
    if reader is not None and where is not None and parsed is not None and parsed.value is not None:
        reread = reader(*where)
    return rules.MeasurementFacts(
        draft=draft,
        value=value,
        label=index.locate(draft.label.word_ids),
        unit_words=index.locate(draft.unit.word_ids),
        parsed=parsed,
        parse_error=parse_error,
        unit=unit,
        unit_out=unit_out,
        value_in_unit=value_in_unit,
        advice_word_ids=advice_word_ids,
        reread=reread,
    )


def _located_str(draft: MetadataDraft | None, index: _Index) -> Located[str] | None:
    if draft is None:
        return None
    value = (draft.normalized or draft.raw).strip()
    return Located[str](raw=draft.raw, value=value, evidence=index.evidence(draft.grounding))


def _date_order(raws: Sequence[str], document: DocumentIndex) -> str | None:
    """ "dmy" or "mdy" for numeric dates: from a date whose day cannot be a month, else "mdy" when
    the page prints a US address (state and ZIP code). A heuristic; None when it cannot tell."""
    orders = set()
    for raw in raws:
        match = _NUMERIC_DATE.match(raw)
        if match is not None:
            first, second = int(match.group(1)), int(match.group(2))
            if first > 12 >= second:
                orders.add("dmy")
            elif second > 12 >= first:
                orders.add("mdy")
    if len(orders) == 1:
        return orders.pop()
    if orders:
        return None
    text = " ".join(w.text for page in document.pages for w in page.words)
    return "mdy" if _US_ADDRESS.search(text) else None


def _numeric_date(raw: str, order: str | None) -> date | None:
    match = _NUMERIC_DATE.match(raw)
    if match is None or order is None:
        return None
    first, second, year = (int(g) for g in match.groups())
    year += 2000 if year < 100 else 0
    day, month = (first, second) if order == "dmy" else (second, first)
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _located_date(
    draft: MetadataDraft | None,
    index: _Index,
    warnings: list[str],
    what: str,
    order: str | None = None,
) -> Located[date] | None:
    if draft is None:
        return None
    value: date | None = None
    if draft.normalized:
        try:
            value = date.fromisoformat(draft.normalized.strip())
        except ValueError:
            warnings.append(f"{what}: {draft.normalized!r} is not an ISO date")
    from_text = _numeric_date(draft.raw, order)
    if from_text is not None and from_text != value:
        warnings.append(f"{what}: {draft.raw!r} read as {from_text.isoformat()} ({order} order)")
        value = from_text
    return Located[date](raw=draft.raw, value=value, evidence=index.evidence(draft.grounding))


def _located_depth(
    draft: MetadataDraft | None, index: _Index, warnings: list[str]
) -> Located[DepthRange] | None:
    if draft is None:
        return None
    value: DepthRange | None = None
    match = _DEPTH.match(draft.normalized or "")
    if match is not None:
        top, bottom = (float(g.replace(",", ".")) for g in match.groups())
        if top <= bottom:
            value = DepthRange(top_cm=top, bottom_cm=bottom)
    if value is None and draft.normalized:
        warnings.append(f"depth: {draft.normalized!r} is not 'top-bottom' in cm")
    return Located[DepthRange](raw=draft.raw, value=value, evidence=index.evidence(draft.grounding))


def assemble(
    draft: ReportDraft,
    document: DocumentIndex,
    run: RunInfo,
    *,
    reader: ValueReader | None = None,
) -> ReportExtraction:
    """`reader` re-reads each value from its crop (see `reread.py`); None skips that check."""
    index = _Index(document)
    warnings = list(draft.warnings)
    empty = [m for m in draft.measurements if m.raw_value.strip() in _NOT_REPORTED]
    if empty:
        kept = tuple(m for m in draft.measurements if m not in empty)
        draft = draft.model_copy(update={"measurements": kept})
        labels = ", ".join(repr(m.raw_label) for m in empty)
        warnings.append(f"{len(empty)} cell(s) with no result left out: {labels}")
    style = detect_decimal_style(m.raw_value for m in draft.measurements)
    dates = [d.raw for d in (draft.report_date, *(s.sampling_date for s in draft.samples)) if d]
    order = _date_order(dates, document)

    samples: dict[str, Sample] = {}
    for s in draft.samples:
        if s.sample_id in samples:
            warnings.append(f"sample {s.sample_id!r} listed twice; the first is kept")
            continue
        samples[s.sample_id] = Sample(
            sample_id=s.sample_id,
            evidence=index.evidence(s.grounding),
            depth_cm=_located_depth(s.depth_cm, index, warnings),
            sampling_date=_located_date(s.sampling_date, index, warnings, "sampling date", order),
            field_or_plot=_located_str(s.field_or_plot, index),
        )
    referenced = [m.sample_id for m in draft.measurements] + [
        i.sample_id for i in draft.interpretations if i.sample_id
    ]
    for sample_id in referenced:
        if sample_id not in samples:
            warnings.append(f"sample {sample_id!r} is used but was not listed; added")
            samples[sample_id] = Sample(sample_id=sample_id)

    advice_ids = frozenset(w for i in draft.interpretations for w in i.grounding.word_ids)
    ref_to_id: dict[str, str] = {}
    measurements: list[Measurement] = []
    area_ids: set[str] = set()
    for number, m in enumerate(draft.measurements, start=1):
        measurement_id = f"m{number}"
        if m.ref in ref_to_id:
            warnings.append(f"measurement ref {m.ref!r} used twice; links go to the first")
        else:
            ref_to_id[m.ref] = measurement_id
        facts = _measurement_facts(m, index, style, advice_ids, reader)
        checks = rules.check_measurement(facts, style)
        if facts.unit is not None and facts.unit.is_area:
            area_ids.add(measurement_id)
        parsed = facts.parsed
        measurements.append(
            Measurement(
                id=measurement_id,
                sample_id=m.sample_id,
                parameter=m.parameter,
                raw_label=m.raw_label,
                operator=parsed.operator if parsed else "=",
                raw_value=m.raw_value,
                value=parsed.value if parsed else None,
                raw_unit=m.raw_unit,
                unit=facts.unit_out,
                value_in_unit=facts.value_in_unit,
                method=m.method,
                basis=m.basis,
                chemical_form=m.chemical_form or (facts.unit.element if facts.unit else None),
                evidence=index.evidence(m.value) or Evidence(page=m.page or 1, bbox=NO_BOX),
                label_evidence=index.evidence(m.label),
                unit_evidence=index.unit_evidence(m.raw_unit, m.value, m.label),
                checks=tuple(checks),
            )
        )

    extra: dict[str, list[CheckResult]] = {}
    for found in (
        rules.check_duplicates(measurements),
        rules.check_area_with_concentration(measurements, frozenset(area_ids)),
        rules.check_texture_sum(measurements),
    ):
        for measurement_id, found_checks in found.items():
            extra.setdefault(measurement_id, []).extend(found_checks)
    scored: list[Measurement] = []
    for measurement in measurements:
        all_checks = measurement.checks + tuple(extra.get(measurement.id, ()))
        status, confidence = score(all_checks)
        update = {"checks": all_checks, "status": status, "confidence": confidence}
        scored.append(measurement.model_copy(update=update))

    interpretations: list[LabInterpretation] = []
    for number, item in enumerate(draft.interpretations, start=1):
        related = None
        if item.related_ref is not None:
            related = ref_to_id.get(item.related_ref)
            if related is None:
                warnings.append(
                    f"interpretation i{number} points to unknown ref {item.related_ref!r}"
                )
        evidence = index.evidence(item.grounding)
        if evidence is None:
            warnings.append(f"interpretation i{number} has no location")
        interpretations.append(
            LabInterpretation(
                id=f"i{number}",
                kind=item.kind,
                sample_id=item.sample_id,
                related_measurement_id=related,
                text=item.text,
                crop=item.crop,
                evidence=evidence or Evidence(page=item.page or 1, bbox=NO_BOX),
            )
        )

    return ReportExtraction(
        run=run,
        lab_name=_located_str(draft.lab_name, index),
        report_id=_located_str(draft.report_id, index),
        report_date=_located_date(draft.report_date, index, warnings, "report date", order),
        languages=draft.languages,
        samples=tuple(samples.values()),
        measurements=tuple(scored),
        lab_interpretation=tuple(interpretations),
        warnings=tuple(warnings),
    )
