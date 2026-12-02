"""Evaluation: gold set, matching rule, metrics per slice."""

from soil_report_extraction.eval.gold import GoldEntry, GoldSet, as_gold
from soil_report_extraction.eval.match import Counts, Metrics, RunEval, evaluate, metrics
from soil_report_extraction.eval.summary import (
    EvalSummary,
    SliceRow,
    classification_table,
    confidence_table,
    evaluate_run_dir,
    summarize,
    summarize_runs,
    summary_table,
)

__all__ = [
    "Counts",
    "EvalSummary",
    "GoldEntry",
    "GoldSet",
    "Metrics",
    "RunEval",
    "SliceRow",
    "as_gold",
    "classification_table",
    "confidence_table",
    "evaluate",
    "evaluate_run_dir",
    "metrics",
    "summarize",
    "summarize_runs",
    "summary_table",
]
