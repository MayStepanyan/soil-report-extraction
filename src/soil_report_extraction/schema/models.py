"""Final output of the pipeline (also the gold format): one `ReportExtraction` per report.

Raw values are always kept; parsed and normalised values are additions. Boxes are normalised
[x1, y1, x2, y2] in 0-1 with a top-left origin. Lab interpretation (ranges, ratings, advice) is
a separate list and never a measurement.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Generic, Literal, Self, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from soil_report_extraction.schema.fields import Parameter

SCHEMA_VERSION = "0.2"

T = TypeVar("T")


def _check_bbox(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0):
        raise ValueError(f"bbox must satisfy 0 <= x1 <= x2 <= 1 and 0 <= y1 <= y2 <= 1, got {box}")
    return box


BBox = Annotated[tuple[float, float, float, float], AfterValidator(_check_bbox)]
Operator = Literal["=", "<", ">", "<=", ">="]


class Frozen(BaseModel):
    """Immutable model that rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Severity(StrEnum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class Basis(StrEnum):
    MEASURED = "measured"
    CALCULATED = "calculated"
    UNKNOWN = "unknown"


class Status(StrEnum):
    PROPOSED = "proposed"
    NEEDS_REVIEW = "needs_review"


class InterpretationKind(StrEnum):
    TARGET_RANGE = "target_range"
    RATING = "rating"
    RECOMMENDATION = "recommendation"
    NOTE = "note"


class Approach(StrEnum):
    """Which pipeline produced an extraction."""

    READ_LOCATE = "read_locate"
    PARSER = "parser"  # baselines/pp_structure
    GOLD = "gold"


class Evidence(Frozen):
    """Where something was read. `word_ids` may be empty for gold boxes."""

    page: int = Field(ge=1)
    bbox: BBox
    word_ids: tuple[str, ...] = ()
    source_text: str = ""


class CheckResult(Frozen):
    """One check on a value; errors send it to review, warnings lower its confidence."""

    rule: str
    severity: Severity
    message: str
    word_ids: tuple[str, ...] = ()


class Located(Frozen, Generic[T]):
    """A metadata value with its printed form. `evidence` is None when it came from outside the
    page (file name, upload form)."""

    raw: str
    value: T | None = None
    evidence: Evidence | None = None


class DepthRange(Frozen):
    top_cm: float = Field(ge=0)
    bottom_cm: float = Field(ge=0)

    @model_validator(mode="after")
    def _top_above_bottom(self) -> Self:
        if self.top_cm > self.bottom_cm:
            raise ValueError(f"top_cm {self.top_cm} is below bottom_cm {self.bottom_cm}")
        return self


class Measurement(Frozen):
    """One measured value. `raw_*` are as printed; `value` is parsed in the printed unit."""

    id: str
    sample_id: str
    parameter: Parameter
    raw_label: str
    operator: Operator = "="
    raw_value: str
    value: float | None = Field(default=None, description='None for "n.d." and similar')
    raw_unit: str | None = None
    unit: str | None = Field(
        default=None, description="Canonical unit; None when no pure unit change reaches it"
    )
    value_in_unit: float | None = Field(default=None, description="`value` in `unit`")
    method: str | None = None
    basis: Basis = Basis.UNKNOWN
    chemical_form: str | None = Field(default=None, description='e.g. "P2O5", "K"')
    evidence: Evidence
    label_evidence: Evidence | None = None
    unit_evidence: Evidence | None = None
    checks: tuple[CheckResult, ...] = ()
    status: Status = Status.PROPOSED
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="From the checks; a ranking, not a probability"
    )


class LabInterpretation(Frozen):
    """Lab advice: a target range, rating, recommendation or note."""

    id: str
    kind: InterpretationKind
    sample_id: str | None = None
    related_measurement_id: str | None = None
    text: str
    crop: str | None = None
    evidence: Evidence


class Sample(Frozen):
    """`sample_id` is the printed code, or a made-up "S1" for single-sample reports without one
    (then `evidence` is None)."""

    sample_id: str
    evidence: Evidence | None = None
    depth_cm: Located[DepthRange] | None = None
    sampling_date: Located[date] | None = None
    field_or_plot: Located[str] | None = None


class RunInfo(Frozen):
    """What produced an extraction."""

    schema_version: str = SCHEMA_VERSION
    approach: Approach
    model: str | None = None
    prompt_version: str | None = None
    created_at: datetime | None = None


class ReportExtraction(Frozen):
    """Everything extracted from one report; also the gold format."""

    run: RunInfo
    lab_name: Located[str] | None = None
    report_id: Located[str] | None = None
    report_date: Located[date] | None = None
    languages: tuple[str, ...] = ()
    samples: tuple[Sample, ...] = ()
    measurements: tuple[Measurement, ...] = ()
    lab_interpretation: tuple[LabInterpretation, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        sample_ids = [sample.sample_id for sample in self.samples]
        _require_unique("sample_id", sample_ids)
        measurement_ids = [m.id for m in self.measurements]
        _require_unique("measurement id", measurement_ids)
        _require_unique("interpretation id", [item.id for item in self.lab_interpretation])

        known_samples, known_measurements = set(sample_ids), set(measurement_ids)
        for m in self.measurements:
            if m.sample_id not in known_samples:
                raise ValueError(f"measurement {m.id} refers to unknown sample {m.sample_id!r}")
        for item in self.lab_interpretation:
            if item.sample_id is not None and item.sample_id not in known_samples:
                raise ValueError(f"interpretation {item.id} refers to unknown sample")
            if (
                item.related_measurement_id is not None
                and item.related_measurement_id not in known_measurements
            ):
                raise ValueError(f"interpretation {item.id} refers to unknown measurement")
        return self


def _require_unique(what: str, values: list[str]) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {what} {value!r}")
        seen.add(value)
