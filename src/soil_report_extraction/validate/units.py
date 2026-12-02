"""Unit cleanup and pure unit conversions to each field's canonical unit.

Only conversions that are a change of unit are here (ppm -> mg/kg, meq/100 g -> cmol(+)/kg).
Anything needing chemistry (equivalent weights, oxide -> element) or a method change is not
converted: the value keeps its raw unit and gets `unit = None`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁺", "01234567890123456789+")
_QUANTITY = r"(?:mg|µg|ug|g|kg|meq|mmol\+?|mmolc|cmol\(\+\)|cmol\+?|cmolc|mmol|µmol|umol)"
_FORMULA = r"(?:[A-Z][a-z]?\d*)+(?:-[A-Z][a-z]?)?"  # K, Ca, P2O5, NO3-N
_ELEMENT_IN_UNIT = re.compile(rf"^({_QUANTITY})\s*\(?\s*({_FORMULA})\s*\)?\s*/")
_PREFIX = re.compile(r"^([A-Za-z][A-Za-z0-9-]*)\s+(\S.*)$")  # "K mg/kg", "N ‰", "SO %"
_ELEMENT = re.compile(rf"[A-Z][a-z]?|(?=\S*\d){_FORMULA}")  # "K", "Mg", "P2O5"; not "SO"
_SUFFIX = re.compile(r"^(\S.*?)\s+(\S+)$")  # "ppm P", "mg/kg K"
_GLOSS = re.compile(r"^([^()\s]+)\s*\(.*\)$")  # "ppm (mg nutrient/kg soil)"

# cleaned unit -> key used in the conversion table
_ALIASES: dict[str, str] = {
    "mg/kg": "mg/kg",
    "ppm": "mg/kg",
    "µg/kg": "µg/kg",
    "ug/kg": "µg/kg",
    "ppb": "µg/kg",
    "mg/100g": "mg/100g",
    "g/kg": "g/kg",
    "‰": "g/kg",
    "%": "%",
    "%p/p": "%",  # mass per mass (es, it)
    "%w/w": "%",
    "%m/m": "%",
    "meq/100g": "cmol(+)/kg",
    "cmol(+)/kg": "cmol(+)/kg",
    "cmol+/kg": "cmol(+)/kg",
    "cmolc/kg": "cmol(+)/kg",
    "cmol/kg": "cmol(+)/kg",
    "mmol+/kg": "mmol(+)/kg",
    "mmolc/kg": "mmol(+)/kg",
    "ds/m": "dS/m",
    "ms/cm": "dS/m",
    "mmhos/cm": "dS/m",
    "mmho/cm": "dS/m",
    "µs/cm": "µS/cm",
    "us/cm": "µS/cm",
    "ms/m": "mS/m",
    "g/cm3": "g/cm3",
    "g/cc": "g/cm3",
    "kg/dm3": "g/cm3",
    "t/m3": "g/cm3",
    "kg/m3": "kg/m3",
    "mmol/l": "mmol/L",
    "mg/l": "mg/L",
    "kg/ha": "kg/ha",
    "g/ha": "g/ha",
    "lb/a": "lb/A",
    "lbs/a": "lb/A",
    "lb/acre": "lb/A",
    "lbs/acre": "lb/A",
    "ph": "pH",
    "u.ph": "pH",
    "uph": "pH",
    "unidadesph": "pH",
    "phunits": "pH",
}

# printed in the unit column of values that have none
_NO_UNIT = frozenset(
    {
        "-",
        "–",
        "—",
        "/",
        "n/a",
        "sinunidad",
        "sinunidades",
        "adimensional",
        "unitless",
        "dimensionless",
    }
)

AREA_UNITS = frozenset({"kg/ha", "g/ha", "lb/A"})

# (unit key, canonical unit) -> factor
_FACTORS: dict[tuple[str, str], float] = {
    ("mg/kg", "mg/kg"): 1.0,
    ("µg/kg", "mg/kg"): 0.001,
    ("mg/100g", "mg/kg"): 10.0,
    ("g/kg", "mg/kg"): 1000.0,
    ("%", "mg/kg"): 10_000.0,
    ("g/kg", "g/kg"): 1.0,
    ("mg/kg", "g/kg"): 0.001,
    ("%", "g/kg"): 10.0,
    ("%", "%"): 1.0,
    ("g/kg", "%"): 0.1,
    ("cmol(+)/kg", "cmol(+)/kg"): 1.0,
    ("mmol(+)/kg", "cmol(+)/kg"): 0.1,
    ("dS/m", "dS/m"): 1.0,
    ("µS/cm", "dS/m"): 0.001,
    ("mS/m", "dS/m"): 0.01,
    ("g/cm3", "g/cm3"): 1.0,
    ("kg/m3", "g/cm3"): 0.001,
    ("kg/ha", "kg/ha"): 1.0,
    ("pH", "pH"): 1.0,
}


@dataclass(frozen=True)
class CleanUnit:
    """A printed unit cleaned, with its conversion key and any element in it."""

    text: str  # cleaned spelling, e.g. "mg/kg" from "mg K/kg"
    key: str | None  # conversion-table key, None if the unit is not recognised
    element: str | None  # "K" from "mg K/kg", "P2O5" from "mg P2O5/100 g"

    @property
    def is_area(self) -> bool:
        return self.key in AREA_UNITS


def clean_unit(raw: str) -> CleanUnit:
    """Clean a printed unit: "mg K/kg" -> mg/kg with element K."""
    text = unicodedata.normalize("NFKC", raw).translate(_SUBSCRIPTS).strip().strip(":").strip()
    text = text.replace("μ", "µ")
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    element: str | None = None
    match = _ELEMENT_IN_UNIT.match(text)
    if match is not None:
        element = match.group(2)
        text = f"{match.group(1)}/{text[match.end() :]}"
    key = _key(text)
    prefix = _PREFIX.match(text) if key is None and element is None else None
    if prefix is not None and _key(prefix.group(2)) is not None:
        text = prefix.group(2)
        key = _key(text)
        element = prefix.group(1) if _ELEMENT.fullmatch(prefix.group(1)) else None
    gloss = _GLOSS.match(text) if key is None and element is None else None
    if gloss is not None and _key(gloss.group(1)) is not None:
        text = gloss.group(1)
        key = _key(text)
    suffix = _SUFFIX.match(text) if key is None and element is None else None
    if suffix is not None and _key(suffix.group(1)) and _ELEMENT.fullmatch(suffix.group(2)):
        text, element = suffix.group(1), suffix.group(2)
        key = _key(text)
    return CleanUnit(text=re.sub(r"\s+", "", text), key=key, element=element)


def is_unitless(raw: str) -> bool:
    """Whether the unit column says there is no unit ("-", "Sin Unidad")."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", raw)).lower() in _NO_UNIT


def _key(text: str) -> str | None:
    compact = re.sub(r"\s+", "", text).lower()
    return _ALIASES.get(compact.replace("µ", "u")) or _ALIASES.get(compact)


def conversion_factor(unit: CleanUnit, canonical: str) -> float | None:
    """Factor to the canonical unit, or None when it is not a pure unit change."""
    if unit.key is None:
        return None
    return _FACTORS.get((unit.key, canonical))
