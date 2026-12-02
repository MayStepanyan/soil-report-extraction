"""List prices (USD per 1M tokens, standard paid tier, checked 2026-11-30). Cached answers cost 0."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from soil_report_extraction.extract.client import LLMResponse

# model name prefix -> (input, output) USD per 1M tokens
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "claude-haiku-5-5": (0.10, 0.50),  # base rate; doubles past 100k prompt tokens
}


def price(model: str) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens, or None for an unknown model."""
    return next((rates for prefix, rates in PRICES.items() if model.startswith(prefix)), None)


def call_cost(model: str, response: LLMResponse) -> float | None:
    """USD for one answer; 0 for a cached one, None when the price or token counts are unknown."""
    if response.cached:
        return 0.0
    rates = price(model)
    if rates is None or response.input_tokens is None or response.output_tokens is None:
        return None
    return (response.input_tokens * rates[0] + response.output_tokens * rates[1]) / 1e6


def usage_summary(model: str, responses: Iterable[LLMResponse], latency_s: float) -> dict[str, Any]:
    """Token, call and cost totals for a run's model calls."""
    answers = list(responses)
    costs = [call_cost(model, r) for r in answers]
    known = [c for c in costs if c is not None]
    return {
        "calls": len(answers),
        "live_calls": sum(not r.cached for r in answers),
        "input_tokens": sum(r.input_tokens or 0 for r in answers),
        "output_tokens": sum(r.output_tokens or 0 for r in answers),
        "latency_s": round(latency_s, 2),
        "cached": bool(answers) and all(r.cached for r in answers),
        "finish_reason": ", ".join(sorted({str(r.finish_reason) for r in answers})),
        "cost_usd": round(sum(known), 6) if len(known) == len(costs) else None,
        "price_per_mtok": price(model),
    }
