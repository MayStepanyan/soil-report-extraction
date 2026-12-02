from soil_report_extraction.extract.refine import refine

WORDS = {
    1: "Potassium",
    2: "(K)",
    3: "<",
    4: "140",
    5: "mg/kg",
    6: "Phosphorus",
    7: "8,",
    8: "24",
}


def test_trailing_unit_is_trimmed() -> None:
    assert refine([4, 5], WORDS, "140") == [4]


def test_missing_word_of_a_split_value_is_added() -> None:
    assert refine([4], WORDS, "< 140") == [3, 4]
    assert refine([7], WORDS, "8,24") == [7, 8]


def test_label_spread_over_two_words_is_completed() -> None:
    assert refine([1], WORDS, "Potassium (K)") == [1, 2]


def test_citation_far_from_the_value_is_dropped() -> None:
    assert refine([8], WORDS, "140") == []


def test_unknown_numbers_are_kept_for_the_validator() -> None:
    assert refine([99], WORDS, "140") == [99]


def test_exact_citation_is_kept() -> None:
    assert refine([3, 4], WORDS, "<140") == [3, 4]
