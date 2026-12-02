import pytest

from soil_report_extraction.validate import (
    DecimalStyle,
    NumberError,
    detect_decimal_style,
    parse_number,
)


@pytest.mark.parametrize(
    ("raw", "operator", "value"),
    [
        ("8,24", "=", 8.24),
        ("8.24", "=", 8.24),
        ("4584", "=", 4584.0),
        ("0,830", "=", 0.83),
        ("< 140", "<", 140.0),
        ("<0,1", "<", 0.1),
        ("≤ 5", "<=", 5.0),
        (">=2.5", ">=", 2.5),
        ("1.234,5", "=", 1234.5),
        ("1,234.5", "=", 1234.5),
        ("1 000", "=", 1000.0),
        ("1 000,5", "=", 1000.5),
        ("1.234.567", "=", 1234567.0),
        ("-0,5", "=", -0.5),
        ("−0,5", "=", -0.5),
        (",5", "=", 0.5),
    ],
)
def test_parse(raw: str, operator: str, value: float) -> None:
    parsed = parse_number(raw)
    assert (parsed.operator, parsed.value, parsed.missing) == (operator, value, False)
    assert not parsed.ambiguous


@pytest.mark.parametrize("raw", ["n.d.", "BQL", "<LOD", "< LOQ", "-", "tr"])
def test_printed_but_not_a_number(raw: str) -> None:
    parsed = parse_number(raw)
    assert parsed.missing and parsed.value is None


@pytest.mark.parametrize("raw", ["10-20", "abc", "8,24 %", "1,23,4", "", "1.2.3,4.5"])
def test_unparseable(raw: str) -> None:
    with pytest.raises(NumberError):
        parse_number(raw)


@pytest.mark.parametrize(
    ("style", "value"), [(DecimalStyle.COMMA, 1.1), (DecimalStyle.DOT, 1100.0), (None, 1.1)]
)
def test_three_decimals_follow_the_document_style(style: DecimalStyle | None, value: float) -> None:
    parsed = parse_number("1,100", style)
    assert parsed.value == value
    assert parsed.ambiguous is (style is None)


def test_detect_style_from_unambiguous_values() -> None:
    assert detect_decimal_style(["8,24", "0,83", "4584", "1,100"]) is DecimalStyle.COMMA
    assert detect_decimal_style(["7.0", "0.3", "4448"]) is DecimalStyle.DOT
    assert detect_decimal_style(["4584", "1,100"]) is None
