import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from soil_report_extraction.cli import main
from soil_report_extraction.eval import (
    GoldSet,
    as_gold,
    evaluate,
    evaluate_run_dir,
    summarize,
    summary_table,
)
from soil_report_extraction.pipeline import run_bytes
from soil_report_extraction.runs import RunStore
from soil_report_extraction.schema import (
    Approach,
    Evidence,
    InterpretationKind,
    LabInterpretation,
    Located,
    Measurement,
    Parameter,
    ReportExtraction,
    RunInfo,
    Sample,
    Status,
)
from tests.test_extract import FakeClient, read_answer, report_pdf

BOX = (0.5, 0.1, 0.56, 0.13)


def m(
    id: str,
    parameter: Parameter,
    raw: str,
    value: float | None,
    *,
    unit: str | None = None,
    raw_unit: str | None = None,
    in_unit: float | None = None,
    operator: str = "=",
    status: Status = Status.PROPOSED,
    box: tuple[float, float, float, float] = BOX,
    sample: str = "S1",
) -> Measurement:
    return Measurement.model_validate(
        {
            "id": id,
            "sample_id": sample,
            "parameter": parameter,
            "raw_label": "x",
            "operator": operator,
            "raw_value": raw,
            "value": value,
            "raw_unit": raw_unit,
            "unit": unit,
            "value_in_unit": in_unit if in_unit is not None else (value if unit else None),
            "evidence": Evidence(page=1, bbox=box),
            "status": status,
        }
    )


def report(*measurements: Measurement, sample: str = "S1", **extra: Any) -> ReportExtraction:
    return ReportExtraction.model_validate(
        {
            "run": RunInfo(approach=Approach.READ_LOCATE),
            "samples": [Sample(sample_id=sample)],
            "measurements": list(measurements),
            **extra,
        }
    )


GOLD = report(
    m("g1", Parameter.PH, "8,24", 8.24, unit="pH"),
    m("g2", Parameter.K_EXCHANGEABLE, "440", 440.0, unit="mg/kg", raw_unit="ppm"),
    m(
        "g3",
        Parameter.ZN_AVAILABLE,
        "< 100",
        100.0,
        unit="mg/kg",
        raw_unit="µg/kg",
        in_unit=0.1,
        operator="<",
    ),
    m("g4", Parameter.OTHER, "3", 3.0),
    lab_interpretation=[
        LabInterpretation(
            id="gi1",
            kind=InterpretationKind.TARGET_RANGE,
            text="150-250",
            evidence=Evidence(page=1, bbox=(0.7, 0.1, 0.8, 0.13)),
        )
    ],
    report_id=Located[str](raw="IT30415", value="IT30415"),
    report_date=Located[date](raw="10/02/2022", value=date(2022, 2, 10)),
)


def test_perfect_prediction() -> None:
    result = evaluate(GOLD, GOLD, "g", {})
    assert result.metrics.f1 == 1.0 and result.metrics.critical_error_rate == 0.0
    assert result.counts.gold == 3  # "other" is not scored
    assert result.metrics.grounding_accuracy == 1.0 and result.metrics.metadata_accuracy == 1.0


def test_units_and_tolerance() -> None:
    lab = "LAB-7"  # single sample on both sides: mapped although the ids differ
    pred = report(
        m("m1", Parameter.PH, "8.25", 8.25, unit="pH", sample=lab),  # within 0.5 %
        m("m2", Parameter.K_EXCHANGEABLE, "440", 440.0, unit="mg/kg", raw_unit="mg/kg", sample=lab),
        m(
            "m3",
            Parameter.ZN_AVAILABLE,
            "<0,1",
            0.1,
            unit="mg/kg",
            raw_unit="mg/kg",
            operator="<",
            sample=lab,
        ),
        sample=lab,
    )
    result = evaluate(pred, GOLD, "g", {})
    assert result.counts.matched == 3 and not result.wrong


@pytest.mark.parametrize(
    ("prediction", "reason"),
    [
        (m("m1", Parameter.PH, "8,42", 8.42, unit="pH"), "differs from gold"),
        (
            m(
                "m1",
                Parameter.ZN_AVAILABLE,
                "100",
                100.0,
                unit="mg/kg",
                raw_unit="µg/kg",
                in_unit=0.1,
            ),
            "differs",
        ),
        (m("m1", Parameter.CLAY, "15", 15.0, unit="%"), "not in gold"),
        (
            m("m1", Parameter.K_EXCHANGEABLE, "150-250", None, box=(0.71, 0.1, 0.79, 0.13)),
            "advice leaked",
        ),
    ],
)
def test_wrong_predictions_are_critical_when_proposed(prediction: Measurement, reason: str) -> None:
    result = evaluate(report(prediction), GOLD, "g", {})
    assert result.counts.proposed_wrong == 1 and result.metrics.critical_error_rate == 1.0
    assert reason in result.wrong[0].reason
    assert len(result.missed) == 3 - result.counts.matched


def test_duplicate_of_a_matched_value_is_named_as_such() -> None:
    pred = report(
        m("m1", Parameter.PH, "8,24", 8.24, unit="pH"),
        m("m2", Parameter.PH, "8,24", 8.24, unit="pH"),
    )
    result = evaluate(pred, GOLD, "g", {})
    assert result.counts.matched == 1 and "duplicate" in result.wrong[0].reason


def test_needs_review_wrong_value_is_not_critical() -> None:
    pred = report(m("m1", Parameter.PH, "8,42", 8.42, unit="pH", status=Status.NEEDS_REVIEW))
    result = evaluate(pred, GOLD, "g", {})
    assert result.counts.proposed_wrong == 0 and result.metrics.review_rate == 1.0


def test_grounding_needs_overlap() -> None:
    pred = report(m("m1", Parameter.PH, "8,24", 8.24, unit="pH", box=(0.1, 0.8, 0.2, 0.9)))
    result = evaluate(pred, GOLD, "g", {})
    assert result.counts.matched == 1 and result.metrics.grounding_accuracy == 0.0


def test_metadata_compared() -> None:
    pred = report(report_id=Located[str](raw="IT 30415", value="IT 30415"))
    items = {i.field: i.correct for i in evaluate(pred, GOLD, "g", {}).metadata}
    assert items == {"report_id": True, "report_date": False}


def test_summary_pools_counts_by_slice() -> None:
    good = evaluate(GOLD, GOLD, "a", {"language": "it"})
    bad = evaluate(
        report(m("m1", Parameter.PH, "1", 1.0, unit="pH")), GOLD, "b", {"language": "en"}
    )
    summary = summarize(
        [
            ({"approach": "read_locate", "model": "x"}, good),
            ({"approach": "read_locate", "model": "x"}, bad),
        ]
    )
    rows = {(r.slice, r.value): r for r in summary.rows}
    assert rows[("all", "all")].documents == 2 and rows[("all", "all")].counts.gold == 6
    assert rows[("language", "it")].metrics.f1 == 1.0 and rows[("language", "en")].metrics.f1 == 0.0
    assert "| read_locate | x | language=it |" in summary_table(summary)


def test_end_to_end_eval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = RunStore(tmp_path / "runs")
    result = run_bytes(
        report_pdf(),
        "r.pdf",
        client=FakeClient(json.dumps(read_answer())),
        store=store,
    )
    assert result.run is not None and result.extraction is not None
    gold_dir = tmp_path / "gold"

    # pre-fill gold from the run, then make one gold value differ
    assert (
        main(
            [
                "gold",
                "from-run",
                result.run.run_id,
                "--name",
                "demo",
                "--gold-dir",
                str(gold_dir),
                "--runs-dir",
                str(store.root),
                "--tag",
                "source=real",
                "--tag",
                "language=en",
            ]
        )
        == 0
    )
    gold_set = GoldSet.load(gold_dir)
    entry = gold_set.entries[0]
    gold = entry.load()
    assert gold.run.approach == "gold" and all(not g.checks for g in gold.measurements)
    changed = gold.measurements[1].model_copy(
        update={"raw_value": "450", "value": 450.0, "value_in_unit": 450.0}
    )
    gold_set.add(
        "demo",
        gold.model_copy(update={"measurements": (gold.measurements[0], changed)}),
        entry.sha256,
        tags=entry.tags,
    )

    assert (
        main(
            [
                "eval",
                "--gold-dir",
                str(gold_dir),
                "--runs-dir",
                str(store.root),
                "--out",
                str(tmp_path / "results.md"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "gold=demo" in out and "language=en" in out
    evaluation = result.run.read_json("eval.json")
    assert evaluation["counts"]["matched"] == 1 and evaluation["counts"]["proposed_wrong"] == 1
    assert (tmp_path / "results.md").read_text().startswith("| approach")


def test_api_eval(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from soil_report_extraction.api import ServerConfig, create_app

    store = RunStore(tmp_path / "runs")
    result = run_bytes(
        report_pdf(),
        "r.pdf",
        client=FakeClient(json.dumps(read_answer())),
        store=store,
    )
    assert result.run is not None and result.extraction is not None
    GoldSet.load(tmp_path / "gold").add(
        "demo", as_gold(result.extraction), result.run.read_json("meta.json")["sha256"]
    )
    app = create_app(ServerConfig(runs_dir=store.root, gold_dir=tmp_path / "gold"))
    client = TestClient(app)
    response = client.post(f"/api/runs/{result.run.run_id}/eval")
    assert response.status_code == 200 and response.json()["metrics"]["f1"] == 1.0
    assert client.get("/api/runs").json()[0]["eval"]["f1"] == 1.0
    assert 0 < client.get("/api/config").json()["propose_threshold"] < 1


def test_eval_without_gold_is_a_clear_error(tmp_path: Path) -> None:
    assert main(["eval", "--gold-dir", str(tmp_path / "nothing")]) == 2
    run = RunStore(tmp_path / "runs")
    assert (
        evaluate_run_dir(run.new_run("x.pdf", "0" * 64, "read_locate"), GoldSet.load(tmp_path))
        is None
    )


def test_confidence_quality_and_risk_coverage() -> None:
    from soil_report_extraction.eval.match import ValueOutcome
    from soil_report_extraction.eval.summary import auroc, risk_coverage

    def v(conf: float, correct: bool) -> ValueOutcome:
        return ValueOutcome(
            id="m", parameter="ph", correct=correct, status="proposed", confidence=conf, rules=[]
        )

    perfect = [v(1.0, True), v(0.85, True), v(0.3, False)]
    assert auroc(perfect) == 1.0
    assert auroc([v(1.0, True), v(1.0, False)]) == 0.5
    rows, quality = risk_coverage({("read_locate", "x"): perfect})
    at = {r.threshold: r for r in rows}
    assert at[1.0].coverage == pytest.approx(1 / 3) and at[1.0].error_rate == 0.0
    assert at[0.3].coverage == 1.0 and at[0.3].error_rate == pytest.approx(1 / 3)
    assert quality[0].wrong == 1


def test_eval_records_each_value() -> None:
    result = evaluate(
        report(
            m("m1", Parameter.PH, "8,24", 8.24, unit="pH"),
            m("m2", Parameter.CLAY, "1", 1.0, unit="%"),
        ),
        GOLD,
        "g",
        {},
    )
    assert [(x.id, x.correct) for x in result.values] == [("m1", True), ("m2", False)]


def test_classification_counts_rejected_documents(tmp_path: Path) -> None:
    from soil_report_extraction.eval import classification_table
    from tests.test_extract import segment_answer

    store = RunStore(tmp_path / "runs")
    soil = run_bytes(
        report_pdf(), "soil.pdf", client=FakeClient(json.dumps(read_answer())), store=store
    )
    water_pdf = report_pdf().replace(b"/Producer", b"/Creator")  # different bytes, same page
    water = run_bytes(
        water_pdf,
        "water.pdf",
        client=FakeClient("{}", segment=json.dumps(segment_answer((1, 1, "water_report")))),
        store=store,
    )
    assert soil.status == "ok" and water.status == "rejected"
    gold = GoldSet.load(tmp_path / "gold")
    assert soil.extraction is not None and soil.run is not None and water.run is not None
    gold.add("soil", as_gold(soil.extraction), soil.run.read_json("meta.json")["sha256"])
    empty = ReportExtraction(run=RunInfo(approach=Approach.GOLD))
    sha = water.run.read_json("meta.json")["sha256"]
    gold.add("water", empty, sha, tags={"document": "not_soil"})
    table = classification_table(store, gold)
    assert "| fake-1 | 1/1 | 1/1 |" in table
    assert evaluate_run_dir(water.run, gold) is None
