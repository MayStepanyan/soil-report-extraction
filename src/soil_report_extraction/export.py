"""`SoilReportProposal`: the versioned JSON the backend receives, built from a `ReportExtraction`.

Leaves out word ids, passing checks, model notes and personal data other than the plot name.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from soil_report_extraction import __version__
from soil_report_extraction.ingest import DocumentIndex
from soil_report_extraction.schema import (
    BBox,
    Evidence,
    Located,
    Measurement,
    Parameter,
    ReportExtraction,
    Severity,
    Status,
)
from soil_report_extraction.schema.models import Basis, InterpretationKind, Operator
from soil_report_extraction.validate.units import clean_unit

PROPOSAL_VERSION = "1.0"
T = TypeVar("T")

# warnings the code raises, with stable codes; model notes stay in the run folder
_WARNING_CODES = (
    (re.compile(r"^sample '.*' read as '"), "sample_renamed"),
    (re.compile(r"date: '.*' read as .*order\)$"), "date_order_inferred"),
    (re.compile(r"unknown parameter '"), "unknown_parameter"),
    (re.compile(r"found by text search$"), "located_by_text"),
    (re.compile(r"values not located"), "page_not_located"),
    (re.compile(r"does not match the schema|answer was cut off"), "page_not_read"),
    (re.compile(r"cell\(s\) with no result left out"), "empty_cells"),
    (re.compile(r"no words \(no text layer or OCR\)"), "page_without_text"),
    (re.compile(r"read again \("), "page_read_again"),
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Box(_Model):
    """Where something is printed. `bbox` is [x1, y1, x2, y2] in 0-1, origin top-left."""

    page: int = Field(description="Page number, from 1")
    bbox: BBox


class MeasurementBox(Box):
    """The value's box, plus its label and unit when found on the same page."""

    label_bbox: BBox | None = None
    unit_bbox: BBox | None = None


class PrintedField(_Model, Generic[T]):
    """A metadata field as printed, with its parsed value when it could be parsed."""

    printed: str
    value: T | None = None
    evidence: Box | None = None


class Page(_Model):
    number: int
    width: float = Field(description="Width in PDF points, as rendered")
    height: float = Field(description="Height in PDF points, as rendered")


class Document(_Model):
    """The uploaded file."""

    sha256: str = Field(description="Hash of the file; makes uploads idempotent")
    kind: Literal["pdf"]
    languages: tuple[str, ...] = Field(description="ISO 639-1 codes")
    pages: tuple[Page, ...]


class Extractor(_Model):
    """The code, model and prompt that produced this proposal."""

    pipeline_version: str
    model: str | None = Field(description='"provider:model"')
    prompt_version: str | None
    created_at: datetime | None


class Report(_Model):
    lab_name: PrintedField[str] | None
    report_id: PrintedField[str] | None
    report_date: PrintedField[date] | None


class Depth(_Model):
    top: float = Field(description="cm")
    bottom: float = Field(description="cm")


class ProposalSample(_Model):
    id: str = Field(description='Sample code as printed, or "S1" when the report prints none')
    printed: bool = Field(description="Whether the sample code is printed on the page")
    depth_cm: PrintedField[Depth] | None
    sampling_date: PrintedField[date] | None
    plot: PrintedField[str] | None
    evidence: Box | None


class Printed(_Model):
    """Label, value and unit exactly as printed."""

    label: str
    value: str
    unit: str | None


class Value(_Model):
    """The printed value parsed, in the printed unit."""

    operator: Operator
    number: float | None = Field(description='None for "n.d.", "BQL" and similar')
    unit: str | None = Field(description="Cleaned printed unit")


class Canonical(_Model):
    """The value in the parameter's canonical unit; only for a pure unit change."""

    number: float
    unit: str


class Reason(_Model):
    rule: str = Field(description="Check that fired, e.g. reread_mismatch")
    severity: Literal["warn", "error"]
    message: str


class Review(_Model):
    status: Status = Field(description="proposed, or needs_review")
    confidence: float = Field(description="0-1 from the checks; ranks values, not a probability")
    reasons: tuple[Reason, ...] = Field(description="Failed checks")


class ProposalMeasurement(_Model):
    id: str
    sample_id: str
    parameter: Parameter = Field(description='Parameter key, or "other" when none fits')
    printed: Printed
    value: Value
    canonical: Canonical | None
    method: str | None = Field(description="Extraction or analysis method, if printed")
    basis: Basis = Field(description="calculated for values the lab derived, e.g. per area")
    chemical_form: str | None = Field(description='Form stated by the lab, e.g. "P2O5"')
    evidence: MeasurementBox
    review: Review


class LabAdvice(_Model):
    """A target range, rating, recommendation or note; never a measurement."""

    id: str
    kind: InterpretationKind
    sample_id: str | None
    measurement_id: str | None = Field(description="The measurement it is about")
    crop: str | None
    text: str = Field(description="As printed")
    evidence: Box | None


class ProposalWarning(_Model):
    code: str = Field(description="Stable code, e.g. date_order_inferred")
    message: str


class SoilReportProposal(_Model):
    """What the extractor proposes for one uploaded report (backend contract)."""

    schema_version: str = PROPOSAL_VERSION
    document: Document
    extractor: Extractor
    report: Report
    samples: tuple[ProposalSample, ...]
    measurements: tuple[ProposalMeasurement, ...]
    lab_advice: tuple[LabAdvice, ...]
    warnings: tuple[ProposalWarning, ...]


def _box(evidence: Evidence | None) -> Box | None:
    if evidence is None or evidence.bbox[2] <= evidence.bbox[0]:
        return None
    return Box(page=evidence.page, bbox=evidence.bbox)


def _field(located: Located[Any] | None, convert: Any = None) -> PrintedField[Any] | None:
    if located is None:
        return None
    value = located.value if convert is None or located.value is None else convert(located.value)
    return PrintedField(printed=located.raw, value=value, evidence=_box(located.evidence))


def _on_page(evidence: Evidence | None, page: int) -> BBox | None:
    return evidence.bbox if evidence is not None and evidence.page == page else None


def _measurement(m: Measurement) -> ProposalMeasurement:
    unit = clean_unit(m.raw_unit) if m.raw_unit else None
    canonical = (
        Canonical(number=m.value_in_unit, unit=m.unit)
        if m.unit is not None and m.value_in_unit is not None
        else None
    )
    return ProposalMeasurement(
        id=m.id,
        sample_id=m.sample_id,
        parameter=m.parameter,
        printed=Printed(label=m.raw_label, value=m.raw_value, unit=m.raw_unit),
        value=Value(
            operator=m.operator,
            number=m.value,
            unit=(unit.key or unit.text) if unit else None,
        ),
        canonical=canonical,
        method=m.method,
        basis=m.basis,
        chemical_form=m.chemical_form,
        evidence=MeasurementBox(
            page=m.evidence.page,
            bbox=m.evidence.bbox,
            label_bbox=_on_page(m.label_evidence, m.evidence.page),
            unit_bbox=_on_page(m.unit_evidence, m.evidence.page),
        ),
        review=Review(
            status=m.status,
            confidence=m.confidence,
            reasons=tuple(
                Reason(rule=c.rule, severity=c.severity.value, message=c.message)
                for c in m.checks
                if c.severity in (Severity.WARN, Severity.ERROR)
            ),
        ),
    )


def _warnings(messages: tuple[str, ...]) -> tuple[ProposalWarning, ...]:
    found = []
    for message in messages:
        code = next((code for pattern, code in _WARNING_CODES if pattern.search(message)), None)
        if code is not None:
            found.append(ProposalWarning(code=code, message=message))
    return tuple(found)


def to_proposal(extraction: ReportExtraction, index: DocumentIndex) -> SoilReportProposal:
    """The backend's view of an extraction."""
    run = extraction.run
    return SoilReportProposal(
        document=Document(
            sha256=index.sha256,
            kind="pdf",
            languages=extraction.languages,
            pages=tuple(Page(number=p.number, width=p.width, height=p.height) for p in index.pages),
        ),
        extractor=Extractor(
            pipeline_version=__version__,
            model=run.model,
            prompt_version=run.prompt_version,
            created_at=run.created_at,
        ),
        report=Report(
            lab_name=_field(extraction.lab_name),
            report_id=_field(extraction.report_id),
            report_date=_field(extraction.report_date),
        ),
        samples=tuple(
            ProposalSample(
                id=s.sample_id,
                printed=s.evidence is not None,
                depth_cm=_field(s.depth_cm, lambda d: Depth(top=d.top_cm, bottom=d.bottom_cm)),
                sampling_date=_field(s.sampling_date),
                plot=_field(s.field_or_plot),
                evidence=_box(s.evidence),
            )
            for s in extraction.samples
        ),
        measurements=tuple(_measurement(m) for m in extraction.measurements),
        lab_advice=tuple(
            LabAdvice(
                id=i.id,
                kind=i.kind,
                sample_id=i.sample_id,
                measurement_id=i.related_measurement_id,
                crop=i.crop,
                text=i.text,
                evidence=_box(i.evidence),
            )
            for i in extraction.lab_interpretation
        ),
        warnings=_warnings(extraction.warnings),
    )


def json_schema() -> dict[str, Any]:
    """JSON Schema of `SoilReportProposal` (`docs/proposal.schema.json`)."""
    return SoilReportProposal.model_json_schema()
