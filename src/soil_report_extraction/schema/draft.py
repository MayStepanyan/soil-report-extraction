"""What an extractor proposes before any checks: raw strings plus where they were read.

Values are grounded by word IDs from the page index. `validate` turns a `ReportDraft` into a
`ReportExtraction`.
"""

from __future__ import annotations

from pydantic import Field

from soil_report_extraction.schema.fields import Parameter
from soil_report_extraction.schema.models import Basis, Frozen, InterpretationKind


class Grounding(Frozen):
    """Word IDs on the page index. Empty means "not located"."""

    word_ids: tuple[str, ...] = ()


class MetadataDraft(Frozen):
    raw: str
    normalized: str | None = Field(
        default=None,
        description='ISO date "YYYY-MM-DD", or depth as "top-bottom" in cm, when applicable',
    )
    grounding: Grounding = Grounding()
    page: int | None = Field(default=None, ge=1, description="Page it was read on, before locating")


class SampleDraft(Frozen):
    sample_id: str
    grounding: Grounding = Grounding()
    page: int | None = Field(default=None, ge=1)
    depth_cm: MetadataDraft | None = None
    sampling_date: MetadataDraft | None = None
    field_or_plot: MetadataDraft | None = None


class MeasurementDraft(Frozen):
    ref: str = Field(description="Extractor-local id, used by interpretations to point here")
    sample_id: str
    parameter: Parameter
    raw_label: str
    raw_value: str = Field(description='Exactly as printed, including any "<" or ">"')
    raw_unit: str | None = None
    method: str | None = None
    basis: Basis = Basis.UNKNOWN
    chemical_form: str | None = None
    value: Grounding = Grounding()
    label: Grounding = Grounding()
    unit: Grounding = Grounding()
    page: int | None = Field(default=None, ge=1)


class InterpretationDraft(Frozen):
    kind: InterpretationKind
    sample_id: str | None = None
    related_ref: str | None = None
    text: str
    crop: str | None = None
    grounding: Grounding = Grounding()
    page: int | None = Field(default=None, ge=1)


class ReportDraft(Frozen):
    """One report as the model read it, before checks."""

    lab_name: MetadataDraft | None = None
    report_id: MetadataDraft | None = None
    report_date: MetadataDraft | None = None
    languages: tuple[str, ...] = ()
    samples: tuple[SampleDraft, ...] = ()
    measurements: tuple[MeasurementDraft, ...] = ()
    interpretations: tuple[InterpretationDraft, ...] = ()
    warnings: tuple[str, ...] = ()
