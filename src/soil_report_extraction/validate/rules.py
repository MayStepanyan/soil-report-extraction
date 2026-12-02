"""Deterministic checks. Errors mean provably wrong or ungrounded; warnings mean unusual."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from soil_report_extraction.ingest import Word
from soil_report_extraction.schema import (
    FIELDS,
    BBox,
    CheckResult,
    Measurement,
    MeasurementDraft,
    Parameter,
    Severity,
)
from soil_report_extraction.validate.numbers import (
    DecimalStyle,
    NumberError,
    ParsedNumber,
    parse_number,
)
from soil_report_extraction.validate.units import CleanUnit

MIN_OCR_CONFIDENCE = 0.6
BAND_OVERLAP = 0.5
TEXTURE_SUM_RANGE = (90.0, 110.0)


class Rule(StrEnum):
    """Check names, as they appear in `review.reasons`."""

    UNKNOWN_WORD_ID = "unknown_word_id"
    UNGROUNDED = "ungrounded"
    VALUE_TEXT_MISMATCH = "value_text_mismatch"
    UNPARSEABLE = "unparseable"
    NOT_A_NUMBER = "not_a_number"
    AMBIGUOUS_NUMBER = "ambiguous_number"
    OUT_OF_PHYSICAL_BOUNDS = "out_of_physical_bounds"
    IMPLAUSIBLE = "implausible"
    UNKNOWN_UNIT = "unknown_unit"
    MISSING_UNIT = "missing_unit"
    UNIT_MISMATCH = "unit_mismatch"
    AREA_BASED = "area_based"
    AREA_WITH_CONCENTRATION = "area_with_concentration"
    LABEL_VALUE_MISALIGNED = "label_value_misaligned"
    LOW_OCR_CONFIDENCE = "low_ocr_confidence"
    VALUE_IN_ADVICE = "value_in_advice"
    DUPLICATE_VALUE = "duplicate_value"
    TEXTURE_SUM = "texture_sum"
    OTHER_PARAMETER = "other_parameter"
    LABEL_TEXT_MISMATCH = "label_text_mismatch"
    DUPLICATE_SAME_VALUE = "duplicate_same_value"
    REREAD_AGREES = "reread_agrees"
    REREAD_MISMATCH = "reread_mismatch"


@dataclass(frozen=True)
class Located:
    words: tuple[Word, ...]
    unknown_ids: tuple[str, ...]


@dataclass(frozen=True)
class MeasurementFacts:
    """Everything the per-measurement checks need, computed once in `build`."""

    draft: MeasurementDraft
    value: Located
    label: Located
    unit_words: Located
    parsed: ParsedNumber | None
    parse_error: str | None
    unit: CleanUnit | None
    unit_out: str | None
    value_in_unit: float | None
    advice_word_ids: frozenset[str]
    reread: str | None = None  # OCR of the value's crop, when a reader ran


def _check(rule: Rule, severity: Severity, message: str, ids: Sequence[str] = ()) -> CheckResult:
    return CheckResult(rule=rule, severity=severity, message=message, word_ids=tuple(ids))


def squash(text: str) -> str:
    """Compare printed text ignoring whitespace, Unicode variants and case."""
    text = unicodedata.normalize("NFKC", text).replace("≤", "<=").replace("≥", ">=")
    return re.sub(r"\s+", "", text).lower()


def _band_overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    shortest = min(a[1] - a[0], b[1] - b[0])
    if shortest <= 0:
        return 1.0 if overlap >= 0 else 0.0
    return max(overlap, 0.0) / shortest


def union_box(words: Sequence[Word]) -> BBox:
    return (
        min(w.bbox[0] for w in words),
        min(w.bbox[1] for w in words),
        max(w.bbox[2] for w in words),
        max(w.bbox[3] for w in words),
    )


def _page_of(word_id: str) -> str:
    return word_id.split("_", 1)[0]


def check_grounding(facts: MeasurementFacts) -> list[CheckResult]:
    checks: list[CheckResult] = []
    unknown = facts.value.unknown_ids + facts.label.unknown_ids + facts.unit_words.unknown_ids
    if unknown:
        checks.append(
            _check(
                Rule.UNKNOWN_WORD_ID,
                Severity.ERROR,
                f"word IDs not on the page: {', '.join(unknown)}",
                unknown,
            )
        )
    raw = facts.draft.raw_value
    if facts.value.words:
        printed = "".join(w.text for w in facts.value.words)
        if squash(printed) != squash(raw):
            checks.append(
                _check(
                    Rule.VALUE_TEXT_MISMATCH,
                    Severity.ERROR,
                    f"value {raw!r} but the page says {printed!r}",
                    [w.id for w in facts.value.words],
                )
            )
    elif not facts.value.unknown_ids:
        checks.append(_check(Rule.UNGROUNDED, Severity.ERROR, "no location given for the value"))
    return checks


def check_number(facts: MeasurementFacts, style_known: bool) -> list[CheckResult]:
    if facts.parse_error is not None:
        return [_check(Rule.UNPARSEABLE, Severity.ERROR, facts.parse_error)]
    parsed = facts.parsed
    if parsed is None:
        return []
    if parsed.missing:
        return [
            _check(
                Rule.NOT_A_NUMBER,
                Severity.WARN,
                f"{facts.draft.raw_value!r} is not a number (below detection or not determined)",
            )
        ]
    if parsed.ambiguous and not style_known:
        return [
            _check(
                Rule.AMBIGUOUS_NUMBER,
                Severity.WARN,
                f"{facts.draft.raw_value!r}: decimal or thousands separator is unclear",
            )
        ]
    return []


def check_unit(facts: MeasurementFacts) -> list[CheckResult]:
    spec = FIELDS.get(facts.draft.parameter)
    unit = facts.unit
    if spec is None or spec.canonical_unit is None:
        return []
    if unit is None:
        if spec.canonical_unit == "pH":
            return []
        return [_check(Rule.MISSING_UNIT, Severity.WARN, "no unit given")]
    if unit.key is None:
        return [
            _check(Rule.UNKNOWN_UNIT, Severity.WARN, f"unit {unit.text!r} is not in the unit table")
        ]
    if unit.is_area and spec.canonical_unit != unit.key:
        return [
            _check(
                Rule.AREA_BASED,
                Severity.INFO,
                f"area-based value in {unit.text}; not converted (needs bulk density and depth)",
            )
        ]
    if facts.unit_out is None:
        return [
            _check(
                Rule.UNIT_MISMATCH,
                Severity.WARN,
                f"unit {unit.text!r} cannot be converted to {spec.canonical_unit} "
                "by a pure unit change",
            )
        ]
    return []


def check_bounds(facts: MeasurementFacts) -> list[CheckResult]:
    spec = FIELDS.get(facts.draft.parameter)
    value = facts.value_in_unit
    if spec is None or value is None or facts.unit_out != spec.canonical_unit:
        return []
    unit = spec.canonical_unit or ""
    if spec.physical_bounds is not None:
        low, high = spec.physical_bounds
        if not low <= value <= high:
            return [
                _check(
                    Rule.OUT_OF_PHYSICAL_BOUNDS,
                    Severity.ERROR,
                    f"{value:g} {unit} is outside the physical range {low:g}-{high:g}",
                )
            ]
    if spec.plausible_range is not None:
        low, high = spec.plausible_range
        if not low <= value <= high:
            return [
                _check(
                    Rule.IMPLAUSIBLE,
                    Severity.WARN,
                    f"{value:g} {unit} is outside the usual range {low:g}-{high:g}",
                )
            ]
    return []


def check_alignment(facts: MeasurementFacts) -> list[CheckResult]:
    label, value = facts.label.words, facts.value.words
    if not label or not value:
        return []
    ids = [w.id for w in label + value]
    if _page_of(label[0].id) != _page_of(value[0].id):
        return [
            _check(
                Rule.LABEL_VALUE_MISALIGNED,
                Severity.WARN,
                "label and value on different pages",
                ids,
            )
        ]
    lb, vb = union_box(label), union_box(value)
    same_row = _band_overlap((lb[1], lb[3]), (vb[1], vb[3])) >= BAND_OVERLAP
    same_column = _band_overlap((lb[0], lb[2]), (vb[0], vb[2])) >= BAND_OVERLAP
    if same_row or same_column:
        return []
    return [
        _check(
            Rule.LABEL_VALUE_MISALIGNED,
            Severity.WARN,
            "label and value share neither a row nor a column",
            ids,
        )
    ]


def check_ocr_confidence(facts: MeasurementFacts) -> list[CheckResult]:
    low = [w for w in facts.value.words if w.conf is not None and w.conf < MIN_OCR_CONFIDENCE]
    if not low:
        return []
    return [
        _check(
            Rule.LOW_OCR_CONFIDENCE,
            Severity.WARN,
            f"OCR confidence below {MIN_OCR_CONFIDENCE:g} on the value",
            [w.id for w in low],
        )
    ]


def check_advice_overlap(facts: MeasurementFacts) -> list[CheckResult]:
    shared = [w.id for w in facts.value.words if w.id in facts.advice_word_ids]
    if not shared:
        return []
    return [
        _check(
            Rule.VALUE_IN_ADVICE,
            Severity.ERROR,
            "value is part of a target range, rating or recommendation",
            shared,
        )
    ]


def check_other(facts: MeasurementFacts) -> list[CheckResult]:
    if facts.draft.parameter is not Parameter.OTHER:
        return []
    return [_check(Rule.OTHER_PARAMETER, Severity.INFO, "not in the field list; kept, not scored")]


def check_label(facts: MeasurementFacts) -> list[CheckResult]:
    """The cited label words should read like the label the model reported."""
    if not facts.label.words:
        return []
    printed = " ".join(w.text for w in facts.label.words)
    reported, seen = squash(facts.draft.raw_label), squash(printed)
    if not reported or not seen or reported in seen or seen in reported:
        return []
    return [
        _check(
            Rule.LABEL_TEXT_MISMATCH,
            Severity.WARN,
            f"label {facts.draft.raw_label!r} but the cited words say {printed!r}",
            [w.id for w in facts.label.words],
        )
    ]


def _close(a: float, b: float) -> bool:
    return a == b or abs(a - b) <= 0.005 * max(abs(a), abs(b))


def check_reread(facts: MeasurementFacts, style: DecimalStyle | None) -> list[CheckResult]:
    """Compare the value with an independent OCR of its crop. Unreadable crops give no signal."""
    parsed = facts.parsed
    if facts.reread is None or parsed is None or parsed.value is None:
        return []
    try:
        seen = parse_number(facts.reread, style)
    except NumberError:
        return []
    if seen.value is None:
        return []
    if _close(seen.value, parsed.value):
        return [_check(Rule.REREAD_AGREES, Severity.INFO, f"page re-read gives {facts.reread!r}")]
    return [
        _check(
            Rule.REREAD_MISMATCH,
            Severity.WARN,
            f"page re-read gives {facts.reread!r}, extracted {facts.draft.raw_value!r}",
        )
    ]


def check_measurement(facts: MeasurementFacts, style: DecimalStyle | None) -> list[CheckResult]:
    """Every per-value check."""
    return [
        *check_grounding(facts),
        *check_number(facts, style is not None),
        *check_reread(facts, style),
        *check_label(facts),
        *check_unit(facts),
        *check_bounds(facts),
        *check_alignment(facts),
        *check_ocr_confidence(facts),
        *check_advice_overlap(facts),
        *check_other(facts),
    ]


# document-level checks: they look across measurements


def _method_key(method: str | None) -> str:
    return squash(method or "")


def _value_key(m: Measurement) -> tuple[object, str]:
    if m.unit and m.value_in_unit is not None:
        return (round(m.value_in_unit, 9), m.operator)
    if m.value is not None:
        return (round(m.value, 9), m.operator)
    return (squash(m.raw_value), m.operator)


def check_duplicates(measurements: Sequence[Measurement]) -> dict[str, list[CheckResult]]:
    """Same sample and parameter twice: with different values (same method) both are flagged;
    the same value again (e.g. a header copy) flags the repeat."""
    found: dict[str, list[CheckResult]] = defaultdict(list)
    by_method: dict[tuple[str, str, str, str], list[Measurement]] = defaultdict(list)
    by_value: dict[tuple[str, str, str, tuple[object, str]], list[Measurement]] = defaultdict(list)
    for m in measurements:
        if m.parameter is Parameter.OTHER:
            continue
        by_method[(m.sample_id, m.parameter, m.basis, _method_key(m.method))].append(m)
        by_value[(m.sample_id, m.parameter, m.basis, _value_key(m))].append(m)
    for group in by_method.values():
        if len({_value_key(m) for m in group}) > 1:
            others = ", ".join(m.id for m in group)
            for m in group:
                found[m.id].append(
                    _check(
                        Rule.DUPLICATE_VALUE,
                        Severity.WARN,
                        f"same sample, parameter, basis and method with different values ({others})",
                    )
                )
    for group in by_value.values():
        for m in group[1:]:
            found[m.id].append(
                _check(
                    Rule.DUPLICATE_SAME_VALUE,
                    Severity.WARN,
                    f"repeats {group[0].id} (same sample, parameter and value)",
                )
            )
    return found


def check_area_with_concentration(
    measurements: Sequence[Measurement], area_ids: frozenset[str]
) -> dict[str, list[CheckResult]]:
    """Flag per-area values when the same sample and parameter also has a concentration."""
    concentration = {
        (m.sample_id, m.parameter) for m in measurements if m.id not in area_ids and m.unit
    }
    found: dict[str, list[CheckResult]] = defaultdict(list)
    for m in measurements:
        if m.id in area_ids and (m.sample_id, m.parameter) in concentration:
            found[m.id].append(
                _check(
                    Rule.AREA_WITH_CONCENTRATION,
                    Severity.WARN,
                    "area-based value although the report gives a concentration for it",
                )
            )
    return found


def check_texture_sum(measurements: Sequence[Measurement]) -> dict[str, list[CheckResult]]:
    """Flag sand, silt and clay that do not add up to about 100 %."""
    texture = (Parameter.SAND, Parameter.SILT, Parameter.CLAY)
    by_sample: dict[str, dict[Parameter, Measurement]] = defaultdict(dict)
    for m in measurements:
        if m.parameter in texture and m.unit == "%" and m.value_in_unit is not None:
            by_sample[m.sample_id].setdefault(m.parameter, m)
    found: dict[str, list[CheckResult]] = defaultdict(list)
    low, high = TEXTURE_SUM_RANGE
    for fractions in by_sample.values():
        if len(fractions) != len(texture):
            continue
        total = sum(m.value_in_unit or 0.0 for m in fractions.values())
        if not low <= total <= high:
            for m in fractions.values():
                found[m.id].append(
                    _check(
                        Rule.TEXTURE_SUM,
                        Severity.WARN,
                        f"sand + silt + clay = {total:g} %, outside {low:g}-{high:g}",
                    )
                )
    return found
