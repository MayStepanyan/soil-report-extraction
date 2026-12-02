import json
from datetime import date

import pytest
from pydantic import ValidationError

from soil_report_extraction.schema import (
    FIELDS,
    Approach,
    DepthRange,
    Evidence,
    FieldSpec,
    LabInterpretation,
    Located,
    Measurement,
    MeasurementDraft,
    Parameter,
    ReportDraft,
    ReportExtraction,
    RunInfo,
    Sample,
    Tier,
)

BOX = (0.1, 0.2, 0.3, 0.25)


def evidence(*word_ids: str) -> Evidence:
    return Evidence(page=1, bbox=BOX, word_ids=word_ids, source_text="8,24")


def measurement(id: str = "m1", sample_id: str = "S1") -> Measurement:
    return Measurement(
        id=id,
        sample_id=sample_id,
        parameter=Parameter.PH,
        raw_label="pH (water)",
        raw_value="8,24",
        value=8.24,
        evidence=evidence("p1_w10"),
    )


def report(**overrides: object) -> ReportExtraction:
    fields: dict[str, object] = {
        "run": RunInfo(approach=Approach.GOLD),
        "samples": (Sample(sample_id="S1"),),
        "measurements": (measurement(),),
    }
    fields.update(overrides)
    return ReportExtraction.model_validate(fields)


# fields


def test_every_parameter_except_other_has_a_spec() -> None:
    assert set(FIELDS) == set(Parameter) - {Parameter.OTHER}
    assert all(key is spec.key for key, spec in FIELDS.items())


def test_core_tier_is_the_design_doc_list() -> None:
    core = {spec.key for spec in FIELDS.values() if spec.tier is Tier.CORE}
    assert len(core) == 20
    assert {Parameter.ORGANIC_MATTER, Parameter.ORGANIC_CARBON} <= core


@pytest.mark.parametrize("spec", FIELDS.values(), ids=lambda spec: spec.key)
def test_bounds_are_ordered_and_nested(spec: FieldSpec) -> None:
    physical, plausible = spec.physical_bounds, spec.plausible_range
    for bounds in (physical, plausible):
        if bounds is not None:
            assert bounds[0] < bounds[1]
    if physical is not None and plausible is not None:
        assert physical[0] <= plausible[0] and plausible[1] <= physical[1]


def test_descriptions_are_ascii_english() -> None:
    # Descriptions go into prompts; no held-out-language synonyms may leak in.
    assert all(spec.description.isascii() for spec in FIELDS.values())


# models


@pytest.mark.parametrize("box", [(0.3, 0.2, 0.1, 0.25), (0.1, 0.2, 0.3, 1.5), (-0.1, 0, 0.1, 0.1)])
def test_bad_bbox_is_rejected(box: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValidationError):
        Evidence(page=1, bbox=box)


def test_models_are_frozen_and_strict() -> None:
    m = measurement()
    with pytest.raises(ValidationError):
        m.value = 1.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Measurement.model_validate({**m.model_dump(), "typo_field": 1})


def test_depth_must_go_down() -> None:
    with pytest.raises(ValidationError):
        DepthRange(top_cm=30, bottom_cm=20)


def test_report_round_trips_through_json() -> None:
    original = report(
        report_date=Located[date](raw="15/03/2022", value=date(2022, 3, 15), evidence=evidence()),
        lab_interpretation=(
            LabInterpretation(
                id="i1",
                kind="target_range",
                sample_id="S1",
                related_measurement_id="m1",
                text="6,5 - 7,5",
                evidence=evidence("p1_w12"),
            ),
        ),
    )
    restored = ReportExtraction.model_validate_json(original.model_dump_json())
    assert restored == original
    assert isinstance(restored.report_date, Located)
    assert restored.report_date.value == date(2022, 3, 15)


def test_measurement_on_unknown_sample_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown sample"):
        report(measurements=(measurement(sample_id="S9"),))


def test_duplicate_measurement_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        report(measurements=(measurement(), measurement()))


def test_interpretation_on_unknown_measurement_is_rejected() -> None:
    item = LabInterpretation(
        id="i1", kind="rating", related_measurement_id="m7", text="good", evidence=evidence()
    )
    with pytest.raises(ValidationError, match="unknown measurement"):
        report(lab_interpretation=(item,))


# drafts


def test_draft_json_schema_lists_parameters() -> None:
    schema = ReportDraft.model_json_schema()
    parameter_enum = schema["$defs"]["Parameter"]["enum"]
    assert "ph" in parameter_enum and "other" in parameter_enum
    json.dumps(schema)


def test_unknown_parameter_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        MeasurementDraft(
            ref="m1", sample_id="S1", parameter="ph_water", raw_label="pH", raw_value="7"
        )
