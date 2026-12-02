"""Evaluate runs against the gold set and aggregate by approach, model and slice."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from pydantic import BaseModel

from soil_report_extraction.eval.gold import GoldSet
from soil_report_extraction.eval.match import (
    Counts,
    Metrics,
    RunEval,
    ValueOutcome,
    evaluate,
    metrics,
)
from soil_report_extraction.runs import RunDir, RunStore
from soil_report_extraction.schema import ReportExtraction

SLICE_ORDER = ("split", "source", "language", "template", "input")


NOT_SOIL = "not_soil"  # gold tag `document`: a file the pipeline should reject


def evaluate_run_dir(run: RunDir, gold: GoldSet) -> RunEval | None:
    """Evaluate one run and write its `eval.json`; None if it has no gold or no extraction, or
    its gold is a document that should be rejected (scored by `classification_table`)."""
    if not run.has("extraction.json"):
        return None
    entry = gold.for_sha(run.read_json("meta.json")["sha256"])
    if entry is None or entry.tags.get("document") == NOT_SOIL:
        return None
    prediction = ReportExtraction.model_validate(run.read_json("extraction.json"))
    result = evaluate(prediction, entry.load(), entry.name, entry.tags)
    run.write_json("eval.json", result)
    return result


class SliceRow(BaseModel):
    """Summed counts and metrics for one model and slice."""

    approach: str
    model: str
    slice: str  # "all" or a tag name
    value: str  # "all" or the tag's value
    runs: int
    documents: int
    counts: Counts
    metrics: Metrics


class RiskRow(BaseModel):
    """If every value with confidence >= threshold were auto-proposed (and errors never)."""

    approach: str
    model: str
    threshold: float
    coverage: float  # share of values that would be proposed
    error_rate: float | None  # share of those that are wrong
    values: int


class ConfidenceQuality(BaseModel):
    approach: str
    model: str
    values: int
    wrong: int
    auroc: float | None  # P(a correct value scores higher than a wrong one); 0.5 = no signal


class EvalSummary(BaseModel):
    """Every slice row, plus how well confidence ranks right above wrong values."""

    rows: list[SliceRow]
    risk: list[RiskRow] = []
    confidence: list[ConfidenceQuality] = []


THRESHOLDS = (1.0, 0.85, 0.7, 0.5, 0.3)


def auroc(values: list[ValueOutcome]) -> float | None:
    """Chance that a right value has higher confidence than a wrong one."""
    right = [v.confidence for v in values if v.correct]
    wrong = [v.confidence for v in values if not v.correct]
    if not right or not wrong:
        return None
    wins = sum((r > w) + 0.5 * (r == w) for r in right for w in wrong)
    return wins / (len(right) * len(wrong))


def risk_coverage(
    groups: dict[tuple[str, str], list[ValueOutcome]],
) -> tuple[list[RiskRow], list[ConfidenceQuality]]:
    """Share proposed and error rate among them, per threshold and model."""
    rows, quality = [], []
    for (approach, model), values in sorted(groups.items()):
        quality.append(
            ConfidenceQuality(
                approach=approach,
                model=model,
                values=len(values),
                wrong=sum(not v.correct for v in values),
                auroc=auroc(values),
            )
        )
        for threshold in THRESHOLDS:
            kept = [v for v in values if v.confidence >= threshold and v.confidence > 0]
            rows.append(
                RiskRow(
                    approach=approach,
                    model=model,
                    threshold=threshold,
                    coverage=len(kept) / len(values) if values else 0.0,
                    error_rate=sum(not v.correct for v in kept) / len(kept) if kept else None,
                    values=len(kept),
                )
            )
    return rows, quality


def summarize(results: Iterable[tuple[dict[str, str], RunEval]]) -> EvalSummary:
    """`results`: (run meta with approach/model, its eval). Counts are pooled within a group,
    so several runs of one document weigh as several samples of the model's behaviour."""
    groups: dict[tuple[str, str, str, str], list[RunEval]] = defaultdict(list)
    value_groups: dict[tuple[str, str], list[ValueOutcome]] = defaultdict(list)
    for meta, result in results:
        value_groups[(meta.get("approach") or "?", meta.get("model") or "?")].extend(result.values)
        base = (meta.get("approach") or "?", meta.get("model") or "?")
        groups[(*base, "all", "all")].append(result)
        for tag, tag_value in result.tags.items():
            groups[(*base, tag, tag_value)].append(result)

    def order(key: tuple[str, str, str, str]) -> tuple[str, str, int, str, str]:
        approach, model, name, value = key
        rank = 0 if name == "all" else 1 + (SLICE_ORDER.index(name) if name in SLICE_ORDER else 99)
        return approach, model, rank, name, value

    rows = []
    for key in sorted(groups, key=order):
        evals = groups[key]
        total = sum((e.counts for e in evals), Counts())
        rows.append(
            SliceRow(
                approach=key[0],
                model=key[1],
                slice=key[2],
                value=key[3],
                runs=len(evals),
                documents=len({e.gold for e in evals}),
                counts=total,
                metrics=metrics(total),
            )
        )
    risk, quality = risk_coverage(value_groups)
    return EvalSummary(rows=rows, risk=risk, confidence=quality)


def summarize_runs(store: RunStore) -> EvalSummary:
    """Summary of every run in the store that has an eval."""
    results = []
    for run in store.list():
        if run.has("eval.json"):
            results.append(
                (run.read_json("meta.json"), RunEval.model_validate(run.read_json("eval.json")))
            )
    return summarize(results)


def classification_table(store: RunStore, gold: GoldSet) -> str:
    """Per model: soil reports that went through, and other documents that were rejected."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    missed: list[str] = []
    for run in store.list():
        meta = run.read_json("meta.json")
        entry = gold.for_sha(meta.get("sha256", ""))
        if entry is None or meta.get("status") not in ("ok", "rejected"):
            continue
        model = str(meta.get("model") or "no model")
        rejected = meta["status"] == "rejected"
        if entry.tags.get("document") == NOT_SOIL:
            counts[model][2] += 1
            counts[model][3] += rejected
            if not rejected:
                missed.append(f"{model}: {entry.name} was accepted")
        else:
            counts[model][0] += 1
            counts[model][1] += not rejected
            if rejected:
                missed.append(f"{model}: {entry.name} was rejected")
    lines = [
        "| model | soil reports accepted | other documents rejected |",
        "|---|---:|---:|",
        *(f"| {m} | {c[1]}/{c[0]} | {c[3]}/{c[2]} |" for m, c in sorted(counts.items())),
    ]
    return "\n".join(lines + [f"- {m}" for m in missed])


def _cell(value: float | None, percent: bool = True) -> str:
    if value is None:
        return "–"
    return f"{100 * value:.1f}%" if percent else f"{value:.3f}"


def confidence_table(summary: EvalSummary) -> str:
    """How well confidence separates right from wrong values, and what each threshold would do."""
    lines = ["| approach | model | values | wrong | AUROC |", "|---|---|---:|---:|---:|"]
    for q in summary.confidence:
        lines.append(
            f"| {q.approach} | {q.model} | {q.values} | {q.wrong} | {_cell(q.auroc, False)} |"
        )
    lines += [
        "",
        "| approach | model | propose if confidence ≥ | coverage | error rate among proposed |",
        "|---|---|---:|---:|---:|",
    ]
    for r in summary.risk:
        lines.append(
            f"| {r.approach} | {r.model} | {r.threshold:g} | {_cell(r.coverage)} | {_cell(r.error_rate)} |"
        )
    return "\n".join(lines)


def summary_table(summary: EvalSummary) -> str:
    """Markdown table for the README and the terminal."""
    header = (
        "| approach | model | slice | docs | runs | critical err | F1 | precision | recall | "
        "core recall | review | advice leaks | grounding | metadata |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for row in summary.rows:
        m = row.metrics
        name = "all" if row.slice == "all" else f"{row.slice}={row.value}"
        lines.append(
            f"| {row.approach} | {row.model} | {name} | {row.documents} | {row.runs} | "
            f"{_cell(m.critical_error_rate)} | {_cell(m.f1, False)} | {_cell(m.precision)} | "
            f"{_cell(m.recall)} | {_cell(m.recall_core)} | {_cell(m.review_rate)} | "
            f"{row.counts.advice_leaks} | {_cell(m.grounding_accuracy)} | {_cell(m.metadata_accuracy)} |"
        )
    return "\n".join(lines)
