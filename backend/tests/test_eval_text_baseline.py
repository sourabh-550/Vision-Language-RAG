"""Tests for the keyword-search comparison (no API calls)."""

import math

from backend.app.eval_text_baseline import B, K1, bm25_rank, words_of


def test_words_drop_stop_words_and_commas_inside_numbers():
    assert words_of("What was the revenue in Q3FY26? 1,450 crore, 24.9%") == ["revenue", "q3", "fy26", "1450", "crore", "24.9"]


def test_the_page_with_the_question_words_comes_first():
    pages = [words_of("store network map"), words_of("revenue by year revenue"), words_of("employees by region")]
    assert bm25_rank("What was the revenue?", pages)[0][0] == 2


def test_a_rare_word_counts_more_than_a_common_one():
    pages = [["report", "europe"], ["report", "asia"], ["report", "asia"]]
    assert bm25_rank("asia europe", pages)[0][0] == 1


def test_score_matches_the_formula_by_hand():
    pages = [["cat", "cat", "dog"], ["dog"]]
    rarity = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = rarity * 2 * (K1 + 1) / (2 + K1 * (1 - B + B * 3 / 2))
    assert bm25_rank("cat", pages) == [(1, expected), (2, 0.0)]


def test_a_scan_has_no_words_so_no_page_scores():
    assert bm25_rank("revenue", [[], [], []]) == [(1, 0.0), (2, 0.0), (3, 0.0)]
