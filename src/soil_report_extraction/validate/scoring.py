"""Confidence: 1.0 minus a penalty per warning; any error sets it to 0. Values below the
threshold go to review. Weights are set by hand (design doc §5); a ranking, not a probability,
until calibrated on reviewed values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from soil_report_extraction.schema import CheckResult, Severity, Status
from soil_report_extraction.validate.rules import Rule

WARNING_PENALTY = 0.15
PROPOSE_THRESHOLD = 0.7
PENALTIES: Mapping[str, float] = {
    Rule.REREAD_MISMATCH: 0.35,  # the printed digits disagree with the value
    Rule.DUPLICATE_SAME_VALUE: 0.0,  # a second copy (header, summary): shown, not penalised
}


def score(checks: Sequence[CheckResult]) -> tuple[Status, float]:
    """Status and confidence from a value's checks."""
    if any(c.severity is Severity.ERROR for c in checks):
        return Status.NEEDS_REVIEW, 0.0
    penalty = sum(
        PENALTIES.get(c.rule, WARNING_PENALTY) for c in checks if c.severity is Severity.WARN
    )
    confidence = round(max(0.0, 1.0 - penalty), 4)
    if confidence < PROPOSE_THRESHOLD:
        return Status.NEEDS_REVIEW, confidence
    return Status.PROPOSED, confidence
