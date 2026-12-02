"""Locale-aware parsing of printed values: "8,24", "< 140", "1.234,5", "n.d."."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from soil_report_extraction.schema import Operator


class NumberError(ValueError):
    pass


class DecimalStyle(StrEnum):
    COMMA = ","
    DOT = "."


@dataclass(frozen=True)
class ParsedNumber:
    """A printed value as operator and number."""

    operator: Operator
    value: float | None
    missing: bool = False  # "n.d.", "BQL", "<LOD": printed, but not a number
    ambiguous: bool = False  # "1,100" with no document style to decide


_OPERATOR = re.compile(r"^(<=|>=|<|>|=)\s*")
_OPERATOR_SIGNS = {"≤": "<=", "≦": "<=", "⩽": "<=", "≥": ">=", "≧": ">=", "⩾": ">="}
_MISSING = {
    "n.d.",
    "nd",
    "n.d",
    "bql",
    "lod",
    "loq",
    "-",
    "--",
    "n.a.",
    "na",
    "tr",
    "trace",
    "absent",
}
_SPACES = re.compile(r"[\s   ']+")
_BODY = re.compile(r"^[+-]?(\d[\d.,]*|[.,]\d+)$")


def _clean(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).strip()
    for sign, ascii_sign in _OPERATOR_SIGNS.items():
        text = text.replace(sign, ascii_sign)
    return text.replace("−", "-").replace("–", "-").replace("—", "-")


def _split_operator(text: str) -> tuple[Operator, str]:
    match = _OPERATOR.match(text)
    if match is None:
        return "=", text
    operator: Operator = match.group(1)  # type: ignore[assignment]
    return operator, text[match.end() :]


def _single_separator_vote(body: str) -> DecimalStyle | None:
    """The style a lone separator proves, if it proves one ("8,24" -> comma; "1,100" -> none)."""
    digits = body.lstrip("+-")
    has_comma, has_dot = "," in digits, "." in digits
    if has_comma and has_dot:
        return DecimalStyle.COMMA if digits.rfind(",") > digits.rfind(".") else DecimalStyle.DOT
    for separator, style in ((",", DecimalStyle.COMMA), (".", DecimalStyle.DOT)):
        if digits.count(separator) == 1:
            whole, fraction = digits.split(separator)
            if len(fraction) != 3 or whole in ("", "0"):
                return style
    return None


def detect_decimal_style(raw_values: Iterable[str]) -> DecimalStyle | None:
    """The decimal separator the report uses, from the values that are unambiguous."""
    votes: Counter[DecimalStyle] = Counter()
    for raw in raw_values:
        _, body = _split_operator(_clean(raw))
        vote = _single_separator_vote(_SPACES.sub("", body))
        if vote is not None:
            votes[vote] += 1
    if not votes or votes[DecimalStyle.COMMA] == votes[DecimalStyle.DOT]:
        return None
    return votes.most_common(1)[0][0]


def parse_number(raw: str, style: DecimalStyle | None = None) -> ParsedNumber:
    """Parse a printed value; `style` settles "1,100" when the report's decimal style is known."""
    operator, body = _split_operator(_clean(raw))
    body = body.strip()
    if body.lower() in _MISSING or _clean(raw).lower() in {"<lod", "<loq", "< lod", "< loq"}:
        return ParsedNumber(operator=operator, value=None, missing=True)
    body = _SPACES.sub("", body)
    if not _BODY.match(body):
        raise NumberError(f"not a number: {raw!r}")

    sign = -1.0 if body.startswith("-") else 1.0
    digits = body.lstrip("+-")
    ambiguous = False
    decimal: str | None
    if "," in digits and "." in digits:
        decimal = "," if digits.rfind(",") > digits.rfind(".") else "."
    elif digits.count(",") > 1 or digits.count(".") > 1:
        decimal = None  # "1.234.567": only thousands separators
    elif "," in digits or "." in digits:
        separator = "," if "," in digits else "."
        whole, fraction = digits.split(separator)
        if len(fraction) != 3 or whole in ("", "0"):
            decimal = separator
        elif style is not None:
            decimal = separator if separator == style.value else None
        else:
            decimal, ambiguous = separator, True
    else:
        decimal = None

    thousands = {",", "."} - ({decimal} if decimal else set())
    if decimal is not None:
        whole, _, fraction = digits.rpartition(decimal)
    else:
        whole, fraction = digits, ""
    groups = re.split(r"[.,]", whole)
    if len(groups) > 1 and (any(len(g) != 3 for g in groups[1:]) or not groups[0]):
        raise NumberError(f"bad digit grouping: {raw!r}")
    for separator in thousands:
        whole = whole.replace(separator, "")
    number = float(f"{whole or '0'}.{fraction or '0'}")
    return ParsedNumber(operator=operator, value=sign * number, ambiguous=ambiguous)
