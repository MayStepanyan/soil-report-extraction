"""What the model is asked to return, and its conversion to a `ReportDraft`.

Plain lists and inlined references keep the JSON schema within what structured output accepts:
`Segmentation` of the file, then `ReadReport` and `LocateAnswer` per page.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from soil_report_extraction.extract.refine import refine
from soil_report_extraction.schema import (
    Basis,
    Grounding,
    InterpretationDraft,
    InterpretationKind,
    MeasurementDraft,
    MetadataDraft,
    Parameter,
    ReportDraft,
    SampleDraft,
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


MAX_WORD_IDS = 12  # an item is a few words; the cap stops small models listing the whole page


# segmentation: which documents the file holds


class DocumentType(StrEnum):
    SOIL = "soil_lab_report"
    PLANT = "plant_tissue_report"
    WATER = "water_report"
    MANURE = "manure_report"
    OTHER = "other"


class SegmentDocument(_Model):
    first_page: int = Field(description="First page of this document, starting at 1")
    last_page: int = Field(description="Last page of this document")
    document_type: DocumentType
    lab_name: str | None = Field(description="Lab name as printed, else null")
    report_id: str | None = Field(description="Report or certificate number as printed, else null")
    sample_ids: list[str] = Field(
        description="Sample codes as printed, in the order the results list them; [] if none"
    )
    table_header: str | None = Field(
        description="Column headings of the main results table as printed, else null"
    )


class Segmentation(_Model):
    documents: list[SegmentDocument]


def documents_by_page(answer: Segmentation, pages: int) -> dict[int, SegmentDocument]:
    """Every page's document: the first one whose range holds it, else the nearest one."""
    documents = [d for d in answer.documents if d.first_page <= d.last_page]
    if not documents:
        return {}

    def distance(page: int, d: SegmentDocument) -> int:
        return max(d.first_page - page, page - d.last_page, 0)

    return {page: min(documents, key=lambda d: distance(page, d)) for page in range(1, pages + 1)}


# read one page


class ReadMetadata(_Model):
    raw: str = Field(description="Exactly as printed")
    normalized: str | None = Field(
        description='ISO date "YYYY-MM-DD" for dates, "top-bottom" in cm for depth, else null'
    )


class ReadSample(_Model):
    sample_id: str = Field(description='Printed sample code, or "S1" if the report has none')
    printed: bool = Field(description="Whether this page prints the sample code")
    depth_cm: ReadMetadata | None
    sampling_date: ReadMetadata | None
    field_or_plot: ReadMetadata | None


class ReadMeasurement(_Model):
    ref: str = Field(description='Your own id for this measurement, e.g. "m1"')
    sample_id: str
    parameter: Parameter
    raw_label: str = Field(description="The row label exactly as printed")
    raw_value: str = Field(description='The value exactly as printed, including "<" or ">"')
    raw_unit: str | None = Field(description="The unit exactly as printed, or null")
    method: str | None = Field(description="Extraction or analysis method if printed, else null")
    basis: Basis
    chemical_form: str | None = Field(description='Form stated by the lab, e.g. "P2O5", else null')


class ReadInterpretation(_Model):
    kind: InterpretationKind
    sample_id: str | None
    related_ref: str | None = Field(description="ref of the measurement it belongs to, or null")
    text: str = Field(description="Exactly as printed")
    crop: str | None


class ReadReport(_Model):
    lab_name: ReadMetadata | None
    report_id: ReadMetadata | None
    report_date: ReadMetadata | None
    languages: list[str] = Field(description="ISO 639-1 codes of the report's languages")
    samples: list[ReadSample]
    measurements: list[ReadMeasurement]
    interpretations: list[ReadInterpretation]
    notes: list[str] = Field(description="Problems reading the document, else empty")


# locate one page's values


class LocatedItem(_Model):  # maxItems is for constrained decoding only; parsing stays lenient
    key: str = Field(description="The item's key, as listed")
    value_word_ids: list[int] = Field(
        description="Numbers of the value's words only",
        json_schema_extra={"maxItems": MAX_WORD_IDS},
    )
    label_word_ids: list[int] = Field(
        description="Numbers of the row or column label's words; [] for items without a label",
        json_schema_extra={"maxItems": MAX_WORD_IDS},
    )


class LocateAnswer(_Model):
    items: list[LocatedItem]


# JSON schema for providers


_DROP = {"title", "default"}


def _inline(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            target = defs[node["$ref"].rsplit("/", 1)[-1]]
            merged = {**_inline(target, defs), **{k: v for k, v in node.items() if k != "$ref"}}
            return {k: v for k, v in merged.items() if k not in _DROP}
        return {k: _inline(v, defs) for k, v in node.items() if k not in _DROP and k != "$defs"}
    if isinstance(node, list):
        return [_inline(item, defs) for item in node]
    return node


def response_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema with every $ref inlined and titles/defaults removed."""
    schema = model.model_json_schema()
    inlined: dict[str, Any] = _inline(schema, schema.get("$defs", {}))
    return inlined


def locate_schema(keys: list[str]) -> dict[str, Any]:
    """`LocateAnswer` with the item key limited to the call's keys."""
    schema = response_schema(LocateAnswer)
    schema["properties"]["items"]["items"]["properties"]["key"]["enum"] = keys
    return schema


def _blank(text: str | None) -> str | None:
    if text is None:
        return None
    stripped = text.strip()
    return stripped or None


# read answer -> draft, located words -> groundings


def read_to_draft(report: ReadReport, page: int) -> ReportDraft:
    """One page's values, on that page, with no locations yet."""

    def meta(item: ReadMetadata | None) -> MetadataDraft | None:
        if item is None or not item.raw.strip():
            return None
        return MetadataDraft(raw=item.raw, normalized=_blank(item.normalized), page=page)

    return ReportDraft(
        lab_name=meta(report.lab_name),
        report_id=meta(report.report_id),
        report_date=meta(report.report_date),
        languages=tuple(report.languages),
        samples=tuple(
            SampleDraft(
                sample_id=s.sample_id,
                page=page if s.printed else None,
                depth_cm=meta(s.depth_cm),
                sampling_date=meta(s.sampling_date),
                field_or_plot=meta(s.field_or_plot),
            )
            for s in report.samples
        ),
        measurements=tuple(
            MeasurementDraft(
                ref=m.ref,
                sample_id=m.sample_id,
                parameter=m.parameter,
                raw_label=m.raw_label,
                raw_value=m.raw_value,
                raw_unit=_blank(m.raw_unit),
                method=_blank(m.method),
                basis=m.basis,
                chemical_form=_blank(m.chemical_form),
                page=page,
            )
            for m in report.measurements
        ),
        interpretations=tuple(
            InterpretationDraft(
                kind=i.kind,
                sample_id=_blank(i.sample_id),
                related_ref=_blank(i.related_ref),
                text=i.text,
                crop=_blank(i.crop),
                page=page,
            )
            for i in report.interpretations
        ),
        warnings=tuple(report.notes),
    )


@dataclass(frozen=True)
class LocateItem:
    """One thing to locate: `line` is what the model is shown, `value`/`label` what its words
    must spell."""

    key: str
    page: int
    line: str
    value: str
    label: str | None = None


_SAMPLE_FIELDS = ("depth_cm", "sampling_date", "field_or_plot")
_REPORT_FIELDS = ("lab_name", "report_id", "report_date")


def locate_items(draft: ReportDraft) -> list[LocateItem]:
    """Every read item that has a page. Keys: m1.., i1.., s1.., s1.depth_cm, lab_name, ..."""
    items: list[LocateItem] = []
    for name in _REPORT_FIELDS:
        meta: MetadataDraft | None = getattr(draft, name)
        if meta is not None and meta.page is not None:
            items.append(LocateItem(name, meta.page, f'{name}: "{meta.raw}"', meta.raw))
    for n, sample in enumerate(draft.samples, start=1):
        if sample.page is not None:
            line = f's{n}: sample code "{sample.sample_id}"'
            items.append(LocateItem(f"s{n}", sample.page, line, sample.sample_id))
        for name in _SAMPLE_FIELDS:
            meta = getattr(sample, name)
            if meta is not None and meta.page is not None:
                key = f"s{n}.{name}"
                line = f'{key}: {name} of sample "{sample.sample_id}" "{meta.raw}"'
                items.append(LocateItem(key, meta.page, line, meta.raw))
    for n, m in enumerate(draft.measurements, start=1):
        if m.page is None:
            continue
        unit = f', unit "{m.raw_unit}"' if m.raw_unit else ""
        line = f'm{n}: sample "{m.sample_id}", label "{m.raw_label}", value "{m.raw_value}"{unit}'
        items.append(LocateItem(f"m{n}", m.page, line, m.raw_value, m.raw_label))
    for n, i in enumerate(draft.interpretations, start=1):
        if i.page is not None:
            line = f'i{n}: {i.kind.value} "{i.text}"'
            items.append(LocateItem(f"i{n}", i.page, line, i.text))
    return items


Locations = dict[str, tuple[tuple[str, ...], tuple[str, ...]]]  # key -> (value IDs, label IDs)


def read_locations(
    answer: LocateAnswer,
    items: list[LocateItem],
    word_ids: Mapping[int, str],
    words: Mapping[int, str],
) -> Locations:
    """Cited numbers, refined against the read text, as page-index word IDs. Unknown numbers stay
    visible ("#99") so the validator flags them."""
    by_key = {item.key: item for item in items}
    found: Locations = {}
    for entry in answer.items:
        item = by_key.get(entry.key)
        if item is None or entry.key in found:
            continue
        value = refine(entry.value_word_ids, words, item.value)
        label = refine(entry.label_word_ids, words, item.label) if item.label else []
        found[entry.key] = (
            tuple(word_ids.get(n, f"#{n}") for n in value),
            tuple(word_ids.get(n, f"#{n}") for n in label),
        )
    return found


def apply_locations(draft: ReportDraft, found: Locations) -> ReportDraft:
    """The draft with each item's located word IDs filled in."""

    def ground(key: str, part: int = 0) -> Grounding:
        return Grounding(word_ids=found[key][part]) if key in found else Grounding()

    def meta(item: MetadataDraft | None, key: str) -> MetadataDraft | None:
        return item.model_copy(update={"grounding": ground(key)}) if item else None

    return draft.model_copy(
        update={
            **{name: meta(getattr(draft, name), name) for name in _REPORT_FIELDS},
            "samples": tuple(
                s.model_copy(
                    update={
                        "grounding": ground(f"s{n}"),
                        **{f: meta(getattr(s, f), f"s{n}.{f}") for f in _SAMPLE_FIELDS},
                    }
                )
                for n, s in enumerate(draft.samples, start=1)
            ),
            "measurements": tuple(
                m.model_copy(update={"value": ground(f"m{n}"), "label": ground(f"m{n}", 1)})
                for n, m in enumerate(draft.measurements, start=1)
            ),
            "interpretations": tuple(
                i.model_copy(update={"grounding": ground(f"i{n}")})
                for n, i in enumerate(draft.interpretations, start=1)
            ),
        }
    )
