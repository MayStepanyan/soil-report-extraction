"""Draft → checked output: number parsing, unit conversion, checks, status and confidence."""

from soil_report_extraction.validate.build import assemble
from soil_report_extraction.validate.numbers import (
    DecimalStyle,
    NumberError,
    ParsedNumber,
    detect_decimal_style,
    parse_number,
)
from soil_report_extraction.validate.rules import Rule
from soil_report_extraction.validate.scoring import PROPOSE_THRESHOLD, WARNING_PENALTY, score
from soil_report_extraction.validate.units import CleanUnit, clean_unit, conversion_factor

__all__ = [
    "PROPOSE_THRESHOLD",
    "WARNING_PENALTY",
    "CleanUnit",
    "DecimalStyle",
    "NumberError",
    "ParsedNumber",
    "Rule",
    "assemble",
    "clean_unit",
    "conversion_factor",
    "detect_decimal_style",
    "parse_number",
    "score",
]
