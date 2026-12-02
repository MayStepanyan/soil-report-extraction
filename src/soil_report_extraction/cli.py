"""Command line interface: extract, serve, schema, eval and gold."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from soil_report_extraction import __version__
from soil_report_extraction.extract.client import DEFAULT_MODEL

DEFAULT_RUNS = Path("runs")
DEFAULT_CACHE = Path(".llm_cache")


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _budget(args: argparse.Namespace) -> int:
    from soil_report_extraction.pipeline import CALLS_PER_REPORT

    if args.max_calls is not None:
        return int(args.max_calls)
    return CALLS_PER_REPORT * len(getattr(args, "reports", [None]))


def run_extract(args: argparse.Namespace) -> int:
    from soil_report_extraction.extract import CachedClient, LLMClient, LLMError, make_client
    from soil_report_extraction.ingest import OcrEngine, default_ocr
    from soil_report_extraction.pipeline import run_file
    from soil_report_extraction.runs import RunStore

    client: LLMClient | None = None
    if not args.dry_run:
        try:
            _load_dotenv()
            cache = args.cache_dir if args.cache else None
            client = CachedClient(cache, make_client(args.model), max_calls=_budget(args))
        except (LLMError, ValueError) as error:
            print(f"error  {error}", file=sys.stderr)
            return 2

    ocr: OcrEngine | None = None if args.no_ocr else default_ocr()
    if ocr is None and not args.no_ocr:
        print("warn  Tesseract not found: photos and scanned pages get no words", file=sys.stderr)
    store = RunStore(args.runs_dir)
    failures = 0
    for report in args.reports:
        result = run_file(
            report,
            client=client,
            store=store,
            ocr=ocr,
            reread=not args.no_reread,
            concurrency=args.concurrency,
        )
        where = f"  {result.run.path}" if result.run else ""
        print(f"{result.status}  {report.name}{where}")
        if result.error:
            print(f"  error  {result.error}", file=sys.stderr)
        if result.usage is not None:
            u = result.usage
            source = "cache" if u["cached"] else "live"
            cost = "price unknown" if u.get("cost_usd") is None else f"${u['cost_usd']:.4f}"
            print(
                f"  model  {args.model} ({u['calls']} call(s), {source}; in {u['input_tokens']} / "
                f"out {u['output_tokens']} tokens; {u['latency_s']} s; {cost})"
            )
        if result.extraction is not None:
            measurements = result.extraction.measurements
            review = sum(m.status == "needs_review" for m in measurements)
            print(
                f"  found  {len(measurements)} measurements ({review} need review), "
                f"{len(result.extraction.lab_interpretation)} interpretation items"
            )
        failures += result.status not in ("ok", "dry_run")
    return 1 if failures else 0


def run_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from soil_report_extraction.api import ServerConfig, create_app
    except ImportError:
        print("error  install the serve extra: uv sync --extra serve", file=sys.stderr)
        return 2
    from soil_report_extraction.log import setup_logging

    _load_dotenv()
    config = ServerConfig(
        runs_dir=args.runs_dir,
        cache_dir=args.cache_dir,
        gold_dir=tuple(args.gold_dir) if args.gold_dir else None,
        model=args.model,
        max_calls_per_request=_budget(args),
        ocr=not args.no_ocr,
        reread=not args.no_reread,
        concurrency=args.concurrency,
    )
    setup_logging(args.log_level, args.log_file)
    print(f"dashboard  http://{args.host}:{args.port}/")
    uvicorn.run(create_app(config), host=args.host, port=args.port, log_level="warning")
    return 0


def _tags(pairs: Sequence[str]) -> dict[str, str]:
    tags: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"error  --tag needs key=value, got {pair!r}")
        tags[key] = value
    return tags


def run_eval(args: argparse.Namespace) -> int:
    from soil_report_extraction.eval import (
        GoldSet,
        classification_table,
        confidence_table,
        evaluate_run_dir,
        summarize_runs,
        summary_table,
    )
    from soil_report_extraction.runs import RunStore

    gold = GoldSet.load_many(args.gold_dir)
    if not gold.entries:
        print(
            f"error  no gold in {', '.join(map(str, args.gold_dir))} (manifest.jsonl is missing or empty)",
            file=sys.stderr,
        )
        return 2
    store = RunStore(args.runs_dir)
    runs = [r for r in (store.get(i) for i in args.run)] if args.run else store.list()
    evaluated = skipped = 0
    for run in runs:
        if run is None:
            continue
        result = evaluate_run_dir(run, gold)
        if result is None:
            skipped += 1
            continue
        evaluated += 1
        m = result.metrics
        f1 = f"{m.f1:.3f}" if m.f1 is not None else "-"
        print(
            f"{run.run_id}  gold={result.gold}  F1={f1}  wrong={len(result.wrong)}  missed={len(result.missed)}"
        )
    print(f"evaluated {evaluated} run(s); {skipped} without gold or extraction")
    summary = summarize_runs(store)
    table = "\n\n".join(
        (summary_table(summary), confidence_table(summary), classification_table(store, gold))
    )
    print()
    print(table)
    if args.out:
        args.out.write_text(table + "\n", encoding="utf-8")
    return 0


def run_gold_from_run(args: argparse.Namespace) -> int:
    from soil_report_extraction.eval import GoldSet, as_gold
    from soil_report_extraction.runs import RunStore
    from soil_report_extraction.schema import ReportExtraction

    run = RunStore(args.runs_dir).get(args.run_id)
    if run is None or not run.has("extraction.json"):
        print(f"error  run {args.run_id!r} has no extraction", file=sys.stderr)
        return 2
    meta = run.read_json("meta.json")
    draft = as_gold(ReportExtraction.model_validate(run.read_json("extraction.json")))
    entry = GoldSet.load(args.gold_dir).add(
        args.name, draft, meta["sha256"], source=meta["source"], tags=_tags(args.tag)
    )
    print(f"wrote {entry.path}: correct it by hand against the page (the dashboard helps)")
    return 0


def _relative(path: Path) -> str:
    """Paths in the manifest relative to the working directory when possible (portable)."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def run_schema(args: argparse.Namespace) -> int:
    import json

    from soil_report_extraction.export import json_schema

    print(json.dumps(json_schema(), indent=1, ensure_ascii=False))
    return 0


def run_gold_from_annotations(args: argparse.Namespace) -> int:
    import hashlib

    from soil_report_extraction.eval import GoldSet
    from soil_report_extraction.eval.annotation import (
        AnnotationError,
        from_annotation,
        load_annotation,
    )
    from soil_report_extraction.ingest import ingest_path

    gold = GoldSet.load(args.gold_dir)
    paths = (
        sorted(args.annotations.glob("*.json")) if args.annotations.is_dir() else [args.annotations]
    )
    added = failed = 0
    for path in paths:
        annotation = load_annotation(path)
        source = Path(annotation["source"])
        if not source.is_file():
            print(
                f"skip  {annotation['name']}: {source} not found (download it from {annotation.get('url')})"
            )
            failed += 1
            continue
        try:
            report = from_annotation(annotation, ingest_path(source).index)
        except AnnotationError as error:
            print(f"error {error}")
            failed += 1
            continue
        tags = {
            "source": "real",
            "input": "digital",
            "language": annotation.get("language", ""),
            "split": annotation.get("split", "dev"),
            "status": annotation.get("status", ""),
            "url": annotation.get("url", ""),
            **_tags(args.tag),
        }
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        gold.add(annotation["name"], report, sha, source=_relative(source), tags=tags)
        print(
            f"gold  {annotation['name']}: {len(report.measurements)} values, {len(report.samples)} sample(s)"
        )
        added += 1
    print(
        f"added {added} gold report(s) to {args.gold_dir}"
        + (f", {failed} failed" if failed else "")
    )
    return 0 if added and not failed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soil-report-extraction",
        description="Extract measurements from soil lab reports.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    extract = commands.add_parser("extract", help="extract reports (PDF, JPEG or PNG)")
    extract.add_argument("reports", type=Path, nargs="+", metavar="REPORT")
    extract.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"provider:model (default {DEFAULT_MODEL})"
    )
    extract.add_argument("--dry-run", action="store_true", help="write the prompt, make no call")
    extract.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="live calls allowed in total (default 1 + 3 per page, per report)",
    )
    extract.add_argument("--no-ocr", action="store_true", help="skip OCR of scanned pages")
    extract.add_argument(
        "--no-reread", action="store_true", help="skip the OCR re-read of each value"
    )
    extract.add_argument("--concurrency", type=int, default=4, help="calls in flight")
    extract.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    extract.add_argument(
        "--cache", action="store_true", help="answer repeated requests from --cache-dir"
    )
    extract.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    extract.set_defaults(handler=run_extract)

    serve = commands.add_parser("serve", help="API and dashboard on localhost")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"default provider:model for uploads; the dashboard can pick another "
        f"(default {DEFAULT_MODEL})",
    )
    serve.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="live calls per upload (default 1 + 3 per page)",
    )
    serve.add_argument(
        "--gold-dir", type=Path, action="append", help="gold set for the eval view (repeatable)"
    )
    serve.add_argument("--no-ocr", action="store_true", help="skip OCR of scanned pages")
    serve.add_argument("--no-reread", action="store_true", help="skip the OCR re-read of values")
    serve.add_argument("--concurrency", type=int, default=4, help="calls in flight")
    serve.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    serve.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE,
        help="used when an upload asks for the cache",
    )
    serve.add_argument("--log-level", default="info", choices=["debug", "info", "warning"])
    serve.add_argument("--log-file", type=Path, help="also append the log here, e.g. runs/api.log")
    serve.set_defaults(handler=run_serve)

    schema = commands.add_parser("schema", help="print the JSON Schema of proposal.json")
    schema.set_defaults(handler=run_schema)

    evaluate = commands.add_parser("eval", help="score runs against the gold set")
    evaluate.add_argument("--gold-dir", type=Path, action="append", required=True)
    evaluate.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    evaluate.add_argument(
        "--run", action="append", default=[], help="run id (repeatable); default all"
    )
    evaluate.add_argument("--out", type=Path, help="write the summary table (markdown) here")
    evaluate.set_defaults(handler=run_eval)

    gold = commands.add_parser("gold", help="build the gold set").add_subparsers(
        dest="gold_command"
    )
    from_run = gold.add_parser(
        "from-run", help="pre-fill a gold file from a run, to correct by hand"
    )
    from_run.add_argument("run_id")
    from_run.add_argument("--name", required=True)
    from_run.add_argument("--gold-dir", type=Path, required=True)
    from_run.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    from_run.add_argument("--tag", action="append", default=[], help="key=value (repeatable)")
    from_run.set_defaults(handler=run_gold_from_run)
    annotations = gold.add_parser(
        "from-annotations", help="gold from hand annotations of real reports (data/real)"
    )
    annotations.add_argument(
        "annotations", type=Path, help="an annotation file or a folder of them"
    )
    annotations.add_argument("--gold-dir", type=Path, required=True)
    annotations.add_argument("--tag", action="append", default=[], help="key=value (repeatable)")
    annotations.set_defaults(handler=run_gold_from_annotations)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `soil-report-extraction` command."""
    args = build_parser().parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        build_parser().print_help()
        return 0
    result: int = handler(args)
    return result
