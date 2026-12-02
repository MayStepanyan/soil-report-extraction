import json
import logging
from pathlib import Path

import pytest

from soil_report_extraction.extract import LLMResponse
from soil_report_extraction.extract.pricing import call_cost, price, usage_summary
from soil_report_extraction.pipeline import run_bytes
from tests.test_extract import FakeClient, read_answer, report_pdf


def test_prices() -> None:
    assert price("gemini-3.1-flash-lite-001") == (0.25, 1.50)
    assert price("gemini-99-ultra") is None


def test_costs_count_live_calls_only() -> None:
    live = LLMResponse(text="{}", model="m", input_tokens=1_000_000, output_tokens=100_000)
    cached = LLMResponse(text="{}", model="m", input_tokens=1_000, output_tokens=1_000, cached=True)
    assert call_cost("gemini-3.1-flash-lite", live) == pytest.approx(0.40)
    assert call_cost("gemini-3.1-flash-lite", cached) == 0.0
    usage = usage_summary("gemini-3.1-flash-lite", [live, cached], 1.234)
    assert usage["cost_usd"] == pytest.approx(0.40) and usage["live_calls"] == 1
    assert usage_summary("fake-1", [live], 0)["cost_usd"] is None  # no price, no guess


def test_runs_record_and_log_their_cost(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from soil_report_extraction.runs import RunStore

    gemini = FakeClient(json.dumps(read_answer()), provider="gemini", model="gemini-3.1-flash-lite")
    with caplog.at_level(logging.INFO, logger="soil_report_extraction"):
        result = run_bytes(
            report_pdf(),
            "r.pdf",
            client=gemini,
            store=RunStore(tmp_path),
        )
    assert result.usage is not None
    per_call = (100 * 0.25 + 50 * 1.50) / 1e6  # the fake answers 100 in / 50 out
    assert result.usage["live_calls"] == len(gemini.requests)  # classify, read, locate
    assert result.usage["cost_usd"] == pytest.approx(len(gemini.requests) * per_call)
    assert result.run is not None and result.run.read_json("meta.json")["usage"]["cost_usd"]
    total = f"cost=${len(gemini.requests) * per_call:.4f}"
    assert any(total in r.getMessage() for r in caplog.records)
    assert any(r.getMessage().startswith("read pages=1 gemini:") for r in caplog.records)
    assert any(r.getMessage().startswith("locate pages=1 gemini:") for r in caplog.records)


def test_costs_endpoint(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from soil_report_extraction.api import ServerConfig, create_app

    gemini = FakeClient(json.dumps(read_answer()), provider="gemini", model="gemini-3.1-flash-lite")
    app = TestClient(create_app(ServerConfig(runs_dir=tmp_path), client=gemini))
    for _ in range(2):
        app.post("/api/extract", files={"file": ("r.pdf", report_pdf(), "application/pdf")})
    body = app.get("/api/costs").json()
    calls = len(gemini.requests)
    assert body["total"]["runs"] == 2 and body["total"]["live_calls"] == calls
    row = body["models"]["gemini:gemini-3.1-flash-lite"]
    assert row["cost_usd"] == pytest.approx(calls * (100 * 0.25 + 50 * 1.50) / 1e6)
