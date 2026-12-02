"""Is this a soil lab report? Language-neutral patterns on the page text, no model.

Only units, chemical notation and symbols, never words, so no language is favoured. The rules
reject only when there is no soil chemistry at all, and say "unsure" when evidence is thin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum


class Verdict(StrEnum):
    SOIL = "soil"
    NOT_SOIL = "not_soil"
    UNSURE = "unsure"


_SOIL = {
    "mg/kg": r"mg\s*(?:[A-Z][a-z]?\s*)?/\s*kg\b",
    "ppm": r"\bppm\b",
    "mg/100g": r"mg\s*(?:[A-Z][a-z]?\s*)?/\s*100\s*g\b",
    "meq/100g": r"\bmeq\s*/?\s*100\s*g",
    "cmol/kg": r"\bcmol\s*(?:\(\+\)|\+|c)?\s*/\s*kg",
    "mmol+/kg": r"\bmmol\s*(?:\+|c)\s*/\s*kg",
    "dS/m": r"\bdS\s*/\s*m\b",
    "permille": r"‰",
    "pH": r"\bpH\b",
    "oxide": r"\b(?:P2O5|K2O|CaCO3|MgO|CaO|P₂O₅|K₂O|CaCO₃)\b",
    "CEC": r"\bCEC\b",
    "element+unit": r"\b(?:P|K|Ca|Mg|Na|Fe|Mn|Zn|Cu|B|S)\s+(?:ppm|mg)\b",
}
_OTHER = {
    "mg/L": r"\bmg\s*/\s*l\b",
    "µg/L": r"\b[µu]g\s*/\s*l\b",
    "NTU": r"\bNTU\b",
    "CFU": r"\bCFU\b",
    "kg/t": r"\bkg\s*/\s*t\b",
    "kg/m3": r"\bkg\s*/\s*m3\b",
}
_SOIL_RE = {
    name: re.compile(pattern, re.IGNORECASE if name != "pH" else 0)
    for name, pattern in _SOIL.items()
}
_OTHER_RE = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in _OTHER.items()}

SOIL_MIN_HITS = 3  # at least this many soil signals to decide "soil" without a model
MIN_WORDS = 30  # fewer words than this: too little text to reject anything


@dataclass(frozen=True)
class RuleResult:
    """The verdict with the signals it counted."""

    verdict: Verdict
    soil_hits: dict[str, int] = field(default_factory=dict)
    other_hits: dict[str, int] = field(default_factory=dict)
    words: int = 0

    @property
    def reason(self) -> str:
        soil = ", ".join(f"{k}×{v}" for k, v in self.soil_hits.items()) or "none"
        other = ", ".join(f"{k}×{v}" for k, v in self.other_hits.items()) or "none"
        return f"{self.words} words; soil signals: {soil}; other-lab signals: {other}"


def classify_text(text: str) -> RuleResult:
    """Soil, not soil or unsure, from the page text."""
    words = len(text.split())
    soil = {k: n for k, rx in _SOIL_RE.items() if (n := len(rx.findall(text)))}
    other = {k: n for k, rx in _OTHER_RE.items() if (n := len(rx.findall(text)))}
    soil_total, other_total = sum(soil.values()), sum(other.values())
    if words < MIN_WORDS:
        verdict = Verdict.UNSURE  # a photo without OCR, a scan, an almost empty page
    elif soil_total >= SOIL_MIN_HITS and soil_total >= 2 * other_total:
        verdict = Verdict.SOIL
    elif soil_total == 0:
        verdict = Verdict.NOT_SOIL
    else:
        verdict = Verdict.UNSURE
    return RuleResult(verdict=verdict, soil_hits=soil, other_hits=other, words=words)
