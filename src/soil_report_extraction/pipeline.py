"""File → ingest → classify and segment → read, then locate, each page → validate →
`ReportExtraction` and `SoilReportProposal`, recorded in the run store."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from soil_report_extraction.classify import SEGMENT_PROMPT_VERSION, classify
from soil_report_extraction.export import to_proposal
from soil_report_extraction.extract import (
    PROMPT_VERSION,
    LLMClient,
    build_read_calls,
    read_then_locate,
    render_calls,
)
from soil_report_extraction.extract.pricing import usage_summary
from soil_report_extraction.ingest import (
    IngestError,
    IngestLimits,
    OcrEngine,
    as_pdf,
    ingest_bytes,
    read_checked,
)
from soil_report_extraction.ingest.crop import PageRenderer
from soil_report_extraction.runs import RunDir, RunStore
from soil_report_extraction.schema import (
    SCHEMA_VERSION,
    Approach,
    ReportExtraction,
    RunInfo,
    Status,
)
from soil_report_extraction.validate import assemble
from soil_report_extraction.validate.reread import tesseract_reader

log = logging.getLogger(__name__)


def _usd(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


CALLS_PER_REPORT = 1 + 3 * IngestLimits().max_pages  # segment; read, a retry and locate per page

RunStatus = Literal["ok", "failed", "rejected", "dry_run"]


@dataclass(frozen=True)
class PipelineResult:
    """Status of a run, its folder and the extraction when there is one."""

    status: RunStatus
    run: RunDir | None
    extraction: ReportExtraction | None = None
    usage: dict[str, Any] | None = None
    error: str | None = None


def run_file(source: Path, **options: Any) -> PipelineResult:
    """Run the pipeline on a file from disk; options as for `run_bytes`."""
    limits: IngestLimits = options.get("limits") or IngestLimits()
    try:
        data = read_checked(source, limits)
    except IngestError as error:
        return PipelineResult(status="rejected", run=None, error=str(error))
    return run_bytes(data, source.name, **options)


def run_bytes(
    data: bytes,
    source_name: str,
    *,
    client: LLMClient | None,
    store: RunStore | None = None,
    ocr: OcrEngine | None = None,
    limits: IngestLimits | None = None,
    reread: bool = True,
    concurrency: int = 1,
) -> PipelineResult:
    """`client=None` is a dry run: the prompt is written, no call is made. `reread` OCRs each
    value's crop as an independent check (skipped without Tesseract)."""
    limits = limits or IngestLimits()
    try:
        data = as_pdf(data, limits)
        ingested = ingest_bytes(data, limits=limits, ocr=ocr)
    except IngestError as error:
        return PipelineResult(status="rejected", run=None, error=str(error))

    index = ingested.index
    approach = Approach.READ_LOCATE
    run = store.new_run(source_name, index.sha256, approach.value) if store else None
    meta: dict[str, Any] = {
        "source": source_name,
        "sha256": index.sha256,
        "kind": index.kind.value,
        "pages": len(index.pages),
        "approach": approach.value,
        "provider": client.provider if client else None,
        "model": client.model if client else None,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "ocr": getattr(ocr, "name", None),
    }
    if run is not None:
        run.write_bytes(f"input.{index.kind.value}", data)
        for image in ingested.images:
            run.write_bytes(f"pages/p{image.page}.png", image.png)
        run.write_json("words.json", index)

    started = time.perf_counter()
    kind = classify(ingested, client, data)
    meta["classification"] = {
        "is_soil": kind.is_soil,
        "decided_by": kind.decided_by,
        "documents": len(kind.documents),
        "prompt_version": SEGMENT_PROMPT_VERSION if kind.decided_by == "model" else None,
    }
    if client is not None and kind.response is not None:
        meta["usage"] = usage_summary(client.model, [kind.response], time.perf_counter() - started)
    if run is not None:
        run.write_json("classification.json", kind.as_dict())
    if not kind.is_soil:
        why = f"not a soil lab report: {kind.reason}"
        return _finish(run, meta, PipelineResult(status="rejected", run=run, error=why))

    pages = kind.soil_pages(len(index.pages))
    calls = build_read_calls(ingested, pages, kind.pages)
    if run is not None:
        run.write_text("prompt.txt", render_calls(calls))
        run.write_json("response_schema.json", dict(calls[0].request.response_schema))
    if client is None:
        return _finish(run, meta, PipelineResult(status="dry_run", run=run))

    two_step = read_then_locate(
        ingested, client, pages=pages, documents=kind.pages, concurrency=concurrency
    )
    results = two_step.results
    if run is not None:
        run.write_text("prompt.txt", render_calls([r.call for r in results]))
    responses = [r.response for r in results if r.response is not None]
    if kind.response is not None:
        responses.append(kind.response)
    usage = usage_summary(client.model, responses, time.perf_counter() - started)
    usage["calls"] = len(results) + (kind.response is not None)  # failed calls count too
    usage["failed_calls"] = sum(r.error is not None and r.response is None for r in results)
    meta["usage"] = usage
    if run is not None:
        run.write_json(
            "response.json",
            [
                {
                    "step": r.call.step,
                    "pages": list(r.call.pages),
                    "error": r.error,
                    **(asdict(r.response) if r.response else {}),
                }
                for r in results
            ],
        )
    draft = two_step.draft
    if draft is None:
        why = two_step.error or "no answer"
        return _finish(run, meta, PipelineResult(status="failed", run=run, usage=usage, error=why))
    if run is not None:
        run.write_json("draft.json", draft)
    model_name = responses[0].model if responses else client.model

    info = RunInfo(
        approach=approach,
        model=f"{client.provider}:{model_name}",
        prompt_version=PROMPT_VERSION,
        created_at=datetime.now(UTC),
    )
    with PageRenderer(data) as renderer:
        reader = tesseract_reader(renderer) if reread else None
        meta["reread"] = reader is not None
        extraction = assemble(draft, index, info, reader=reader)
    if run is not None:
        run.write_json("extraction.json", extraction)
        run.write_json("proposal.json", to_proposal(extraction, index))
    meta["counts"] = {
        "measurements": len(extraction.measurements),
        "needs_review": sum(m.status is Status.NEEDS_REVIEW for m in extraction.measurements),
        "interpretations": len(extraction.lab_interpretation),
        "warnings": len(extraction.warnings),
    }
    result = PipelineResult(status="ok", run=run, extraction=extraction, usage=usage)
    return _finish(run, meta, result)


def _finish(run: RunDir | None, meta: dict[str, Any], result: PipelineResult) -> PipelineResult:
    usage = meta.get("usage") or {}
    log.info(
        "run %s %s: %s (approach %s, %s) calls=%s live=%s tokens=%s/%s cost=%s latency=%ss%s",
        run.run_id if run else "-",
        meta.get("source"),
        result.status,
        meta.get("approach"),
        f"{meta.get('provider')}:{meta.get('model')}" if meta.get("provider") else "no model",
        usage.get("calls", 0),
        usage.get("live_calls", 0),
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        _usd(usage.get("cost_usd")),
        usage.get("latency_s", 0),
        f" error={result.error}" if result.error else "",
    )
    if run is not None:
        meta["status"] = result.status
        meta["error"] = result.error
        meta["run_id"] = run.run_id
        run.write_json("meta.json", meta)
    return result
