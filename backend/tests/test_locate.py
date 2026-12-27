"""Unit tests for backend/app/locate.py: periods, rows, columns and highlight boxes. No PDF, no API."""

import pytest

from backend.app.locate import (
    Period,
    aligned_periods,
    answer_values,
    any_fit,
    find_periods,
    locate_quote,
    period_labels,
    periods_in,
    same_row,
    wrong_label,
)
from backend.app.quote_check import Word, page_from_words

H = 0.02  # height of a word


def word(text, x, y, line, width=None):
    return Word(text, (x, y, x + (width or 0.012 * len(text)), y + H), line)


def page(*rows):
    """A page from rows of (y, [(x, text), ...]); every cell is a text line of its own, as in PDF tables."""
    words, block = [], 0
    for y, cells in rows:
        for x, text in cells:
            for i, part in enumerate(text.split(" ")):
                words.append(word(part, x + i * 0.05, y, (block, 0)))
            block += 1
    return page_from_words(words)


# ---- periods --------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("What was revenue in FY 2021?", [Period(2021)]),
    ("FY21 revenue", [Period(2021)]),
    ("fiscal year 2021", [Period(2021)]),
    ("Q3FY26 margin", [Period(2026, 3)]),
    ("Q3 FY 2026", [Period(2026, 3)]),
    ("Q1 2027", [Period(2027, 1)]),
    ("growth in 2019", [Period(2019)]),
    ("year ended March 2022", [Period(2022)]),
    ("FY2020-21", [Period(2020), Period(2021)]),
    ("from FY 2020 to FY 2024", [Period(2020), Period(2024)]),
    ("revenue of 1950 crore", []),  # an amount, not a year
    ("rose from 1950 crore to 2020 crore", []),
    ("1450", []),
    ("in 2,020 stores", []),
    ("in 2021% of cases", []),
    ("How many employees work in South India?", []),
])
def test_periods_in(text, expected):
    assert list(periods_in(text)) == expected


def test_period_fits_only_the_same_year_and_quarter():
    assert Period(2026, 3).fits(Period(2026, 3))
    assert Period(2026).fits(Period(2026, 3))  # a yearly label can't contradict a quarter
    assert not Period(2026, 3).fits(Period(2026, 1))
    assert not Period(2025, 3).fits(Period(2026, 3))
    assert any_fit([Period(2020), Period(2021)], [Period(2021)])
    assert not any_fit([], [Period(2021)])


def test_find_periods_gives_places():
    (start, end, period), = find_periods("see Q3FY26 here")
    assert ("see Q3FY26 here"[start:end], period) == ("Q3FY26", Period(2026, 3))


# ---- charts and tables ----------------------------------------------------

BAR_CHART = page(
    (0.30, [(0.10, "1200"), (0.30, "1450"), (0.50, "1800")]),
    (0.60, [(0.10, "FY20"), (0.30, "FY21"), (0.50, "FY22")]),
)

TABLE = page(
    (0.10, [(0.10, "Particulars"), (0.40, "Q1FY27"), (0.60, "Q4FY26"), (0.80, "YoY")]),
    (0.20, [(0.10, "PBT"), (0.40, "11,028"), (0.60, "10,500"), (0.80, "5.0%")]),
    (0.30, [(0.10, "PAT"), (0.40, "7,775"), (0.60, "7,100"), (0.80, "9.5%")]),
)


def test_bar_label_gets_the_period_below_it():
    found = locate_quote(BAR_CHART, "1450", "What was revenue in FY 2021?")
    assert found.periods == (Period(2021),)
    assert found.row_ok is None


def test_cell_gets_the_period_of_its_header():
    assert locate_quote(TABLE, "7,775").periods == (Period(2027, 1),)
    assert locate_quote(TABLE, "7,100").periods == (Period(2026, 4),)


def test_a_column_without_a_period_says_nothing():
    assert locate_quote(TABLE, "9.5%").periods == ()


def test_periods_in_the_first_column_count_for_their_row():
    table = page(
        (0.10, [(0.10, "Year"), (0.40, "Revenue")]),
        (0.20, [(0.10, "FY2020"), (0.40, "1200")]),
        (0.30, [(0.10, "FY2021"), (0.40, "1450")]),
    )
    assert locate_quote(table, "1450").periods == (Period(2021),)


def test_a_single_period_in_running_text_is_not_an_axis():
    text = page((0.10, [(0.10, "Results for FY21")]), (0.20, [(0.20, "1450")]))
    assert locate_quote(text, "1450").periods == ()


def test_a_chart_title_with_two_periods_is_not_an_axis():
    chart = page(
        (0.10, [(0.10, "FY27 margin guidance held steady after Q1FY27 EBIT results")]),
        (0.30, [(0.10, "21.10%"), (0.40, "20.82%")]),
        (0.60, [(0.10, "Q2FY25"), (0.40, "Q3FY25")]),
    )
    assert locate_quote(chart, "21.10%").periods == (Period(2025, 2),)


def test_a_period_written_in_the_quote_wins():
    text = page((0.10, [(0.10, "1,200 crore in FY 2020")]), (0.5, [(0.10, "FY21"), (0.30, "FY22")]))
    assert locate_quote(text, "1,200 crore in FY 2020").periods == (Period(2020),)


def test_a_repeated_value_is_placed_at_the_period_asked_about():
    chart = page(
        (0.30, [(0.10, "20.82%"), (0.40, "20.82%"), (0.70, "18.37%")]),
        (0.60, [(0.10, "Q3FY25"), (0.40, "Q1FY26"), (0.70, "Q3FY26")]),
    )
    found = locate_quote(chart, "20.82%", "What was the margin in Q1FY26?")
    assert found.periods == (Period(2026, 1),)
    assert found.boxes[0][0] == pytest.approx(0.40, abs=0.01)
    # Neither place fits this question, so the caller can warn.
    assert not any_fit(locate_quote(chart, "20.82%", "margin in Q3FY26?").periods, [Period(2026, 3)])


# ---- rows -----------------------------------------------------------------

def test_label_and_number_on_one_row():
    assert locate_quote(TABLE, "PAT ... 7,775").row_ok is True


def test_label_and_number_from_different_rows():
    found = locate_quote(TABLE, "PAT ... 11,028")
    assert found.row_ok is False
    assert len(found.boxes) == 2


def test_two_text_pieces_are_not_a_row_check():
    assert locate_quote(TABLE, "PBT ... PAT").row_ok is None


def test_a_sentence_that_wraps_is_not_a_row_problem():
    words = [word("Revenue", 0.1, 0.1, (0, 0)), word("reached", 0.3, 0.1, (0, 0)), word("5,082", 0.1, 0.14, (0, 1))]
    assert locate_quote(page_from_words(words), "Revenue ... 5,082").row_ok is None


def test_same_row_needs_half_the_height():
    assert same_row((0, 0.10, 1, 0.12), (0, 0.105, 1, 0.125))
    assert not same_row((0, 0.10, 1, 0.12), (0, 0.115, 1, 0.135))


# ---- boxes ----------------------------------------------------------------

def test_one_box_per_text_line():
    words = [word("free", 0.1, 0.10, (0, 0)), word("cash", 0.2, 0.10, (0, 0)), word("flow", 0.1, 0.14, (0, 1))]
    found = locate_quote(page_from_words(words), "free cash flow")
    assert len(found.boxes) == 2
    x0, y0, x1, y1 = found.boxes[0]
    assert x0 < 0.1 and x1 > 0.24 and y0 < 0.10 and y1 > 0.12
    assert all(0 <= v <= 1 for box in found.boxes for v in box)


def test_a_quote_that_is_not_there_has_no_place():
    assert locate_quote(BAR_CHART, "1600") is None
    assert locate_quote(BAR_CHART, "...") is None


def test_part_of_a_longer_number_is_not_a_place():
    assert locate_quote(BAR_CHART, "450") is None


def test_the_row_that_shares_words_with_the_question_is_chosen():
    table = page((0.10, [(0.10, "North"), (0.40, "120")]), (0.20, [(0.10, "South"), (0.40, "120")]))
    assert locate_quote(table, "120", "How many employees in South?").boxes[0][1] == pytest.approx(0.20, abs=0.01)


def test_labels_and_alignment_helpers():
    assert [l.period.year for l in period_labels(BAR_CHART)] == [2020, 2021, 2022]
    assert aligned_periods(BAR_CHART, (0.9, 0.3, 0.95, 0.32)) == ()


# --------------------------------------------------------------------------
# checks-v2: the number behind a quote
# --------------------------------------------------------------------------

@pytest.mark.parametrize("answer, expected", [
    ("70", ["70"]),
    ("2,288 crore in Q4FY26", ["2,288"]),
    ("89.5 (FY28)", ["89.5"]),
    ("In FY 2021 it was 1,450", ["1,450"]),
    ("Life Sciences", []),
])
def test_answer_values_leaves_out_periods(answer, expected):
    assert answer_values(answer) == expected


def attrition_table(first="Voluntary Attrition % (Annualized)", second="Top 5 clients", x=0.06):
    return page((0.10, [(0.05, first), (0.60, "14.10%")]), (0.50, [(x, second), (0.60, "13.10%")]))


def conflict(pw, question="What was the voluntary attrition?", quote="13.10%"):
    return wrong_label(pw, quote, locate_quote(pw, quote, question).boxes[0], question)


def test_a_number_from_an_unrelated_row_is_noticed():
    assert conflict(attrition_table()) == "Top 5 clients"
    assert conflict(attrition_table(), quote="14.10%") is None


def test_the_label_check_stays_silent_when_unsure():
    # The row shares a word with the question.
    assert conflict(attrition_table(second="Attrition last year")) is None
    # No other row is named for what was asked.
    assert conflict(attrition_table(first="Utilization")) is None
    # The two labels are not in one column, so they are not in one table.
    assert conflict(attrition_table(x=0.30)) is None
    # One matching word is too little.
    assert conflict(attrition_table(first="Attrition")) is None
    # A quote with words in it is left to the other checks.
    assert conflict(attrition_table(), quote="Top 5 clients") is None
