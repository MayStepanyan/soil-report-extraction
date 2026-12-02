import pytest

from soil_report_extraction.validate import clean_unit, conversion_factor
from soil_report_extraction.validate.units import is_unitless


@pytest.mark.parametrize(
    ("raw", "canonical", "factor"),
    [
        ("ppm", "mg/kg", 1.0),
        ("mg/kg", "mg/kg", 1.0),
        ("µg/kg", "mg/kg", 0.001),
        ("μg Zn/kg", "mg/kg", 0.001),
        ("mg P/100 g", "mg/kg", 10.0),
        ("‰", "g/kg", 1.0),
        ("%", "g/kg", 10.0),
        ("g/kg", "%", 0.1),
        ("(meq /100 g)", "cmol(+)/kg", 1.0),
        ("mmol+/kg", "cmol(+)/kg", 0.1),
        ("mmolc/kg", "cmol(+)/kg", 0.1),
        ("mmhos/cm", "dS/m", 1.0),
        ("µS/cm", "dS/m", 0.001),
        ("dS/m", "dS/m", 1.0),
        ("g/cm³", "g/cm3", 1.0),
        ("kg/m³", "g/cm3", 0.001),
    ],
)
def test_pure_conversions(raw: str, canonical: str, factor: float) -> None:
    assert conversion_factor(clean_unit(raw), canonical) == factor


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("meq/100 g", "mg/kg"),  # needs equivalent weights: deferred
        ("lb/A", "mg/kg"),  # area based
        ("kg/ha", "mg/kg"),
        ("mmol Ca/l", "mg/kg"),  # per litre of extract
        ("dS/m", "mg/kg"),
    ],
)
def test_no_conversion(raw: str, canonical: str) -> None:
    assert conversion_factor(clean_unit(raw), canonical) is None


def test_extract_concentration_is_a_known_unit() -> None:
    unit = clean_unit("mmol Ca/l")
    assert (unit.key, unit.element) == ("mmol/L", "Ca")


def test_element_moves_out_of_the_unit() -> None:
    unit = clean_unit("mg P2O5/100 g")
    assert (unit.text, unit.key, unit.element) == ("mg/100g", "mg/100g", "P2O5")
    assert clean_unit("mg K/kg").element == "K"


@pytest.mark.parametrize(
    ("raw", "text", "element"),
    [
        ("K mg/kg", "mg/kg", "K"),
        ("N ‰", "‰", "N"),
        ("P2O5 mg/100 g", "mg/100g", "P2O5"),
        ("SO %", "%", None),
    ],
)
def test_symbol_printed_before_the_unit(raw: str, text: str, element: str | None) -> None:
    unit = clean_unit(raw)
    assert (unit.text, unit.element) == (text, element) and unit.key is not None


def test_area_and_unknown_units() -> None:
    assert clean_unit("lb/A").is_area
    assert clean_unit("kg/ha").is_area
    assert clean_unit("furlongs").key is None


@pytest.mark.parametrize(("raw", "key"), [("% p/p", "%"), ("% w/w", "%"), ("U. pH", "pH")])
def test_spanish_and_english_spellings(raw: str, key: str) -> None:
    assert clean_unit(raw).key == key


def test_no_unit_words() -> None:
    assert is_unitless("Sin Unidad") and is_unitless(" - ")
    assert not is_unitless("%")


@pytest.mark.parametrize(
    ("raw", "key", "element"),
    [
        ("ppm P", "mg/kg", "P"),
        ("mg/kg Si", "mg/kg", "Si"),
        ("mg/100 g", "mg/100g", None),
        ("ppm (mg nutrient/kg soil)", "mg/kg", None),
    ],
)
def test_text_printed_after_the_unit(raw: str, key: str, element: str | None) -> None:
    unit = clean_unit(raw)
    assert (unit.key, unit.element) == (key, element)


def test_slash_is_no_unit() -> None:
    assert is_unitless("/")
