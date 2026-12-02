"""Compare one prediction with its gold report.

Matching rule (design doc §5): same sample, parameter and operator, and the value agrees
(within 0.5 % relative, or the same printed string) in an equivalent unit. Parameter "other"
is not scored on either side.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from soil_report_extraction.schema import (
    FIELDS,
    BBox,
    Evidence,
    Measurement,
    Parameter,
    ReportExtraction,
    Status,
    Tier,
)
from soil_report_extraction.validate.rules import squash
from soil_report_extraction.validate.units import clean_unit, is_unitless

RELATIVE_TOLERANCE = 0.005
GROUNDING_IOU = 0.5
LEAK_COVERAGE = 0.5


class Counts(BaseModel):
    """Tallies behind the metrics; summed across reports."""

    gold: int = 0
    gold_core: int = 0
    predicted: int = 0
    matched: int = 0
    matched_core: int = 0
    proposed: int = 0
    proposed_wrong: int = 0
    needs_review: int = 0
    advice_leaks: int = 0
    grounding_checked: int = 0
    grounding_ok: int = 0
    metadata_total: int = 0
    metadata_correct: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(**{k: getattr(self, k) + getattr(other, k) for k in Counts.model_fields})


class Metrics(BaseModel):
    """Ratios from `Counts`; None when the denominator is 0."""

    precision: float | None
    recall: float | None
    f1: float | None
    recall_core: float | None
    critical_error_rate: float | None
    review_rate: float | None
    grounding_accuracy: float | None
    metadata_accuracy: float | None


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def metrics(c: Counts) -> Metrics:
    """Metrics from counts."""
    precision, recall = _ratio(c.matched, c.predicted), _ratio(c.matched, c.gold)
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Metrics(
        precision=precision,
        recall=recall,
        f1=f1,
        recall_core=_ratio(c.matched_core, c.gold_core),
        critical_error_rate=_ratio(c.proposed_wrong, c.proposed),
        review_rate=_ratio(c.needs_review, c.predicted),
        grounding_accuracy=_ratio(c.grounding_ok, c.grounding_checked),
        metadata_accuracy=_ratio(c.metadata_correct, c.metadata_total),
    )


class MatchedItem(BaseModel):
    id: str
    gold_id: str
    parameter: str
    iou: float | None


class MissedItem(BaseModel):
    gold_id: str
    parameter: str
    raw_value: str
    raw_unit: str | None
    page: int | None
    bbox: BBox | None


class WrongItem(BaseModel):
    id: str
    parameter: str
    raw_value: str
    status: str
    reason: str


class MetadataItem(BaseModel):
    field: str
    gold: str
    predicted: str | None
    correct: bool


class ValueOutcome(BaseModel):
    """One predicted value, for confidence analysis and later calibration."""

    id: str
    parameter: str
    correct: bool
    status: str
    confidence: float
    rules: list[str]


class RunEval(BaseModel):
    """One run scored against its gold."""

    gold: str
    tags: dict[str, str]
    counts: Counts
    metrics: Metrics
    matched: list[MatchedItem]
    missed: list[MissedItem]
    wrong: list[WrongItem]
    metadata: list[MetadataItem]
    values: list[ValueOutcome] = []


# geometry


def _area(b: BBox) -> float:
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def _intersection(a: BBox, b: BBox) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0.0) * max(h, 0.0)


def iou(pred: Evidence, gold: Evidence) -> float | None:
    """None when the gold has no box (nothing to check); 0 for a missing or wrong-page box."""
    if _area(gold.bbox) == 0:
        return None
    if pred.page != gold.page or _area(pred.bbox) == 0:
        return 0.0
    inter = _intersection(pred.bbox, gold.bbox)
    return inter / (_area(pred.bbox) + _area(gold.bbox) - inter)


def _covered(inner: Evidence, outer: Evidence) -> bool:
    """Most of `inner` lies inside `outer` (value inside a range or advice box)."""
    if inner.page != outer.page or _area(inner.bbox) == 0:
        return False
    return _intersection(inner.bbox, outer.bbox) / _area(inner.bbox) >= LEAK_COVERAGE


# value comparison


def _close(a: float, b: float) -> bool:
    return a == b or abs(a - b) <= RELATIVE_TOLERANCE * max(abs(a), abs(b))


def _unit_key(raw: str | None) -> str | None:
    if not raw or is_unitless(raw):
        return None
    unit = clean_unit(raw)
    return unit.key or unit.text.lower()


def values_match(p: Measurement, g: Measurement) -> bool:
    """Same operator and value (within 0.5 %) in an equivalent unit."""
    if p.operator != g.operator:
        return False
    if p.unit and g.unit:
        if p.unit != g.unit:
            return False
        if p.value_in_unit is not None and g.value_in_unit is not None:
            return _close(p.value_in_unit, g.value_in_unit)
    elif _unit_key(p.raw_unit) != _unit_key(g.raw_unit):
        return False
    if p.value is not None and g.value is not None:
        return _close(p.value, g.value)
    return squash(p.raw_value) == squash(g.raw_value)


def _sample_map(pred: ReportExtraction, gold: ReportExtraction) -> dict[str, str]:
    gold_ids = [s.sample_id for s in gold.samples]
    pred_ids = [s.sample_id for s in pred.samples]
    if len(gold_ids) == 1 and len(pred_ids) == 1:
        return {pred_ids[0]: gold_ids[0]}
    by_text = {squash(g): g for g in gold_ids}
    return {p: by_text[squash(p)] for p in pred_ids if squash(p) in by_text}


def _scored(ms: Sequence[Measurement]) -> list[Measurement]:
    return [m for m in ms if m.parameter is not Parameter.OTHER]


def _is_core(parameter: Parameter) -> bool:
    spec = FIELDS.get(parameter)
    return spec is not None and spec.tier is Tier.CORE


def _date_text(value: object) -> str:
    return str(value) if value is not None else ""


def _metadata(
    pred: ReportExtraction, gold: ReportExtraction, samples: dict[str, str]
) -> list[MetadataItem]:
    items: list[MetadataItem] = []

    def compare(field: str, gold_value: str, predicted: str | None) -> None:
        if gold_value:
            ok = predicted is not None and squash(predicted) == squash(gold_value)
            items.append(
                MetadataItem(field=field, gold=gold_value, predicted=predicted, correct=ok)
            )

    if gold.report_id is not None:
        predicted = pred.report_id.value or pred.report_id.raw if pred.report_id else None
        compare("report_id", gold.report_id.value or gold.report_id.raw, predicted)
    if gold.report_date is not None and gold.report_date.value is not None:
        predicted = _date_text(pred.report_date.value) if pred.report_date else None
        compare("report_date", _date_text(gold.report_date.value), predicted)
    reverse = {g: p for p, g in samples.items()}
    pred_samples = {s.sample_id: s for s in pred.samples}
    for gs in gold.samples:
        ps = pred_samples.get(reverse.get(gs.sample_id, ""))
        if gs.evidence is not None:
            compare(f"{gs.sample_id}.sample_id", gs.sample_id, ps.sample_id if ps else None)
        if gs.sampling_date is not None and gs.sampling_date.value is not None:
            got = ps.sampling_date.value if ps and ps.sampling_date else None
            compare(
                f"{gs.sample_id}.sampling_date",
                _date_text(gs.sampling_date.value),
                _date_text(got) or None,
            )
        if gs.depth_cm is not None and gs.depth_cm.value is not None:
            d = gs.depth_cm.value
            got_depth = ps.depth_cm.value if ps and ps.depth_cm else None
            got_text = f"{got_depth.top_cm:g}-{got_depth.bottom_cm:g}" if got_depth else None
            compare(f"{gs.sample_id}.depth_cm", f"{d.top_cm:g}-{d.bottom_cm:g}", got_text)
    return items


def evaluate(
    pred: ReportExtraction, gold: ReportExtraction, name: str, tags: dict[str, str]
) -> RunEval:
    """Score a prediction against its gold report."""
    samples = _sample_map(pred, gold)
    gold_ms, pred_ms = _scored(gold.measurements), _scored(pred.measurements)
    used: set[str] = set()
    matched: list[MatchedItem] = []
    counts = Counts(
        gold=len(gold_ms),
        gold_core=sum(_is_core(g.parameter) for g in gold_ms),
        predicted=len(pred_ms),
        proposed=sum(p.status is Status.PROPOSED for p in pred_ms),
        needs_review=sum(p.status is Status.NEEDS_REVIEW for p in pred_ms),
    )
    gold_of: dict[str, Measurement] = {}
    for g in gold_ms:
        candidates = [
            p
            for p in pred_ms
            if p.id not in used
            and samples.get(p.sample_id) == g.sample_id
            and p.parameter is g.parameter
            and values_match(p, g)
        ]
        candidates.sort(key=lambda p: (p.basis != g.basis, p.status is not Status.PROPOSED))
        if not candidates:
            continue
        p = candidates[0]
        used.add(p.id)
        gold_of[p.id] = g
        overlap = iou(p.evidence, g.evidence)
        matched.append(MatchedItem(id=p.id, gold_id=g.id, parameter=g.parameter, iou=overlap))
        counts.matched += 1
        counts.matched_core += _is_core(g.parameter)
        if overlap is not None:
            counts.grounding_checked += 1
            counts.grounding_ok += overlap >= GROUNDING_IOU

    advice = list(gold.lab_interpretation)
    wrong: list[WrongItem] = []
    for p in pred_ms:
        if p.id in used:
            continue
        counts.proposed_wrong += p.status is Status.PROPOSED
        gold_sample = samples.get(p.sample_id)
        same_slot = [
            g for g in gold_ms if g.sample_id == gold_sample and g.parameter is p.parameter
        ]
        if any(_covered(p.evidence, a.evidence) for a in advice):
            counts.advice_leaks += 1
            reason = "lab interpretation in gold (advice leaked into measurements)"
        elif gold_sample is None:
            reason = f"sample {p.sample_id!r} not in gold"
        elif any(values_match(p, g) for g in same_slot):
            reason = "duplicate: this gold value is already matched by another prediction"
        elif same_slot:
            shown = ", ".join(f"{g.raw_value} {g.raw_unit or ''}".strip() for g in same_slot)
            reason = f"value, unit or operator differs from gold ({shown})"
        else:
            reason = "not in gold (wrong parameter or extra value)"
        wrong.append(
            WrongItem(
                id=p.id,
                parameter=p.parameter,
                raw_value=p.raw_value,
                status=p.status,
                reason=reason,
            )
        )

    matched_gold = {g.id for g in gold_of.values()}
    missed: list[MissedItem] = []
    for g in gold_ms:
        if g.id in matched_gold:
            continue
        if any(_covered(g.evidence, i.evidence) for i in pred.lab_interpretation):
            counts.advice_leaks += 1  # a measurement output as interpretation
        has_box = _area(g.evidence.bbox) > 0
        missed.append(
            MissedItem(
                gold_id=g.id,
                parameter=g.parameter,
                raw_value=g.raw_value,
                raw_unit=g.raw_unit,
                page=g.evidence.page if has_box else None,
                bbox=g.evidence.bbox if has_box else None,
            )
        )

    meta = _metadata(pred, gold, samples)
    counts.metadata_total = len(meta)
    counts.metadata_correct = sum(item.correct for item in meta)
    values = [
        ValueOutcome(
            id=p.id,
            parameter=p.parameter,
            correct=p.id in used,
            status=p.status,
            confidence=p.confidence,
            rules=[c.rule for c in p.checks],
        )
        for p in pred_ms
    ]
    return RunEval(
        values=values,
        gold=name,
        tags=tags,
        counts=counts,
        metrics=metrics(counts),
        matched=matched,
        missed=missed,
        wrong=wrong,
        metadata=meta,
    )
