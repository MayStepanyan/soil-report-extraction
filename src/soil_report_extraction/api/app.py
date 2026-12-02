"""HTTP API over the pipeline and the run store, plus the review dashboard (`serve` extra)."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from soil_report_extraction.api.crop import CropError, render_crop
from soil_report_extraction.extract import CachedClient, LLMClient, LLMError, make_client
from soil_report_extraction.extract.pricing import PRICES
from soil_report_extraction.ingest import IngestLimits, default_ocr
from soil_report_extraction.pipeline import CALLS_PER_REPORT, run_bytes
from soil_report_extraction.runs import RunDir, RunStore
from soil_report_extraction.validate import PROPOSE_THRESHOLD

log = logging.getLogger(__name__)

DEBUG_FILES = {
    "prompt.txt": "text/plain",
    "classification.json": "application/json",
    "response.json": "application/json",
    "draft.json": "application/json",
    "meta.json": "application/json",
    "response_schema.json": "application/json",
    "extraction.json": "application/json",
    "eval.json": "application/json",
}


@dataclass(frozen=True)
class ServerConfig:
    """Settings for `serve`."""

    runs_dir: Path = Path("runs")
    cache_dir: Path = Path(".llm_cache")
    gold_dir: Path | tuple[Path, ...] | None = None  # one or several gold folders
    model: str | None = None  # provider:model, the default for uploads
    max_calls_per_request: int = CALLS_PER_REPORT
    ocr: bool = True  # Tesseract, when installed
    reread: bool = True
    concurrency: int = 4
    limits: IngestLimits = field(default_factory=IngestLimits)


STATIC = resources.files("soil_report_extraction.api") / "static"


def _dashboard_html() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


_PRICED_PROVIDERS = {"gemini-": "gemini", "claude-": "anthropic"}


def model_choices(default: str | None) -> list[str]:
    """The server's model first, then every model with a known price."""
    priced = [
        f"{provider}:{name}"
        for name in PRICES
        for prefix, provider in _PRICED_PROVIDERS.items()
        if name.startswith(prefix)
    ]
    return list(dict.fromkeys([*([default] if default else []), *priced]))


def create_app(config: ServerConfig | None = None, client: LLMClient | None = None) -> FastAPI:
    """`client` overrides the configured model (tests pass a fake)."""
    config = config or ServerConfig()
    store = RunStore(config.runs_dir)
    ocr = default_ocr() if config.ocr else None
    app = FastAPI(title="soil-report-extraction", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.middleware("http")
    async def access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("%s %s failed", request.method, request.url.path)
            raise
        quiet = request.url.path.startswith("/static") or "/pages/" in request.url.path
        log.log(
            logging.DEBUG if quiet else logging.INFO,
            "%s %s -> %s (%.0f ms)",
            request.method,
            request.url.path,
            response.status_code,
            1000 * (time.perf_counter() - started),
        )
        return response

    def get_run(run_id: str) -> RunDir:
        run = store.get(run_id)
        if run is None:
            raise HTTPException(404, f"no run {run_id!r}")
        return run

    def make_model_client(spec: str | None, cache: bool) -> LLMClient | None:
        if client is not None:
            return client
        spec = spec or config.model
        if spec is None:
            return None
        provider, _, model = spec.partition(":")
        if not provider or not model:
            raise ValueError(f"model must be 'provider:model', got {spec!r}")
        budget = config.max_calls_per_request
        cache_dir = config.cache_dir if cache else None
        return CachedClient(cache_dir, make_client(spec), max_calls=budget)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _dashboard_html()

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    def server_config() -> dict[str, Any]:
        return {
            "model": config.model if client is None else f"{client.provider}:{client.model}",
            "models": model_choices(config.model) if client is None else [],
            "gold": config.gold_dir is not None,
            "ocr": ocr is not None,
            "max_upload_mb": config.limits.max_file_bytes // (1024 * 1024),
            "propose_threshold": PROPOSE_THRESHOLD,
        }

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        rows = []
        for run in store.list():
            meta = run.read_json("meta.json")
            if run.has("eval.json"):
                metrics = run.read_json("eval.json").get("metrics", {})
                meta["eval"] = {k: metrics.get(k) for k in ("f1", "critical_error_rate")}
            rows.append(meta)
        return rows

    @app.get("/api/costs")
    def costs() -> dict[str, Any]:
        """Totals over all runs, overall and per model. Cost is list price of live calls."""
        models: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "runs": 0,
                "calls": 0,
                "live_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "unpriced_runs": 0,
            }
        )
        for run in store.list():
            meta = run.read_json("meta.json")
            usage = meta.get("usage")
            if not usage:
                continue
            row = models[f"{meta.get('provider')}:{meta.get('model')}"]
            row["runs"] += 1
            for key in ("calls", "live_calls", "input_tokens", "output_tokens"):
                row[key] += usage.get(key) or 0
            if usage.get("cost_usd") is None:
                row["unpriced_runs"] += 1
            else:
                row["cost_usd"] += usage["cost_usd"]
        total = {
            key: sum(row[key] for row in models.values())
            for key in (
                "runs",
                "calls",
                "live_calls",
                "input_tokens",
                "output_tokens",
                "cost_usd",
                "unpriced_runs",
            )
        }
        return {"total": total, "models": dict(models)}

    @app.get("/api/runs/{run_id}")
    def get_run_detail(run_id: str) -> dict[str, Any]:
        run = get_run(run_id)
        return {
            "meta": run.read_json("meta.json"),
            "extraction": run.read_json("extraction.json") if run.has("extraction.json") else None,
            "words": run.read_json("words.json") if run.has("words.json") else None,
            "eval": run.read_json("eval.json") if run.has("eval.json") else None,
        }

    @app.get("/api/runs/{run_id}/pages/{page}.png")
    def page_image(run_id: str, page: int) -> FileResponse:
        path = get_run(run_id).path / "pages" / f"p{page}.png"
        if not path.is_file():
            raise HTTPException(404, f"no page {page}")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/runs/{run_id}/crop")
    def crop(
        run_id: str,
        page: int,
        box: Annotated[str, Query(description="x1,y1,x2,y2 normalised")],
        width: int = 800,
    ) -> Response:
        try:
            x1, y1, x2, y2 = (float(v) for v in box.split(","))
            png = render_crop(get_run(run_id), page, (x1, y1, x2, y2), width)
        except (ValueError, CropError) as error:
            raise HTTPException(422, str(error)) from error
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/runs/{run_id}/files/{name}")
    def debug_file(run_id: str, name: str) -> PlainTextResponse:
        if name not in DEBUG_FILES:
            raise HTTPException(404, f"not a debug file: {name!r}")
        run = get_run(run_id)
        if not run.has(name):
            raise HTTPException(404, f"{name} not in this run")
        text = (run.path / name).read_text(encoding="utf-8")
        return PlainTextResponse(text, media_type=DEBUG_FILES[name])

    @app.post("/api/extract")
    async def extract(
        file: Annotated[UploadFile, File()],
        dry_run: Annotated[bool, Form()] = False,
        model: Annotated[str | None, Form()] = None,
        cache: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        limit = config.limits.max_file_bytes
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"file is larger than {limit // (1024 * 1024)} MB")
        model_client: LLMClient | None = None
        if not dry_run:
            try:
                model_client = make_model_client((model or "").strip() or None, cache)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            except LLMError as error:
                raise HTTPException(503, str(error)) from error
            if model_client is None:
                raise HTTPException(400, "no model chosen and none configured; use dry run")
        # the pipeline blocks: run it off the event loop
        result = await run_in_threadpool(
            run_bytes,
            data,
            file.filename or "upload",
            client=model_client,
            store=store,
            ocr=ocr,
            limits=config.limits,
            reread=config.reread,
            concurrency=config.concurrency,
        )
        return {
            "status": result.status,
            "run_id": result.run.run_id if result.run else None,
            "error": result.error,
        }

    @app.post("/api/runs/{run_id}/eval")
    def evaluate_run(run_id: str) -> dict[str, Any]:
        from soil_report_extraction.eval import GoldSet, evaluate_run_dir

        if config.gold_dir is None:
            raise HTTPException(400, "server was started without --gold-dir")
        run = get_run(run_id)
        gold = GoldSet.load_many(config.gold_dir)
        result = evaluate_run_dir(run, gold)
        if result is None:
            raise HTTPException(404, "no gold for this report, or the run has no extraction")
        return result.model_dump(mode="json")

    return app
