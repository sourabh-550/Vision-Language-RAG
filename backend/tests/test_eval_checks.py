"""Tests for the measurement of DocLens's own checks (no API calls)."""

import json

import pytest

from backend.app.eval_checks import EVIDENCE, SETS, judge_highlight, overlap, summarize, to_markdown
from backend.app.verify import CheckedCitation


def cite(page, *boxes):
    return CheckedCitation(page, "quote", "ok", None, boxes)


def test_overlap_of_two_boxes():
    assert overlap((0, 0, 2, 2), (1, 1, 3, 3)) == 1
    assert overlap((0, 0, 1, 1), (2, 2, 3, 3)) == 0


def test_highlight_that_covers_the_answer():
    result = judge_highlight([cite(2, (0.1, 0.1, 0.5, 0.2))], [{"page": 2, "box": [0.2, 0.1, 0.3, 0.2]}])
    assert result["shown"] and result["covers"] == 1.0
    assert result["iou"] == pytest.approx(0.25)
    assert result["page_share"] == pytest.approx(0.04)


def test_highlight_on_another_page_or_place_does_not_count():
    place = [{"page": 2, "box": [0.2, 0.1, 0.3, 0.2]}]
    assert not judge_highlight([cite(3, (0.1, 0.1, 0.5, 0.2))], place)["shown"]
    assert not judge_highlight([cite(2, (0.6, 0.1, 0.9, 0.2))], place)["shown"]


def test_any_marked_place_is_enough():
    places = [{"page": 1, "box": [0.8, 0.8, 0.9, 0.9]}, {"page": 2, "box": [0.2, 0.1, 0.3, 0.2]}]
    assert judge_highlight([cite(2, (0.1, 0.1, 0.5, 0.2))], places)["shown"]


def test_no_highlight():
    assert judge_highlight([cite(4)], [{"page": 4, "box": [0, 0, 1, 1]}]) == {
        "boxes": 0, "covers": 0.0, "shown": False, "iou": 0.0, "page_share": 0}


def row(right, verdict, right_after=None, alone=False, **extra):
    return {"id": "x", "answer": "1", "expected": "1", "right": right, "verdict": verdict, "reasons": [],
            "right_after_checks": right if right_after is None else right_after, "quote_check_alone": alone, **extra}


def test_summary_counts_warnings_and_false_alarms():
    mark = {"boxes": 1, "covers": 1.0, "shown": True, "iou": 0.5, "page_share": 0.01}
    rows = [
        row(True, "confirmed", highlight=mark),
        row(True, "doubtful", highlight={**mark, "shown": False}),  # false alarm
        row(True, "not_found"),                                     # a right "not in the document"
        row(True, "not_found", right_after=False),                  # the guard threw away a right answer
        row(False, "doubtful", alone=True),
        row(False, "confirmed"),
        row(False, "not_found", right_after=True),                  # the guard corrected it
    ]
    s = summarize(rows)
    assert (s["right"], s["wrong"], s["right_after_checks"]) == (4, 3, 4)
    assert (s["wrong_warned"], s["wrong_corrected"], s["wrong_warned_by_quote_check_alone"]) == (1, 1, 1)
    assert s["right_warned"] == 2
    assert s["highlights"]["shown"] == 1 and s["highlights"]["answers"] == 2


def test_markdown_shows_wrong_answers():
    rows = [row(False, "doubtful")]
    later = [row(False, "confirmed")]
    text = to_markdown({"created_utc": "now", "quote_rule": "q", "late": ["x", "x"], "sets": {
        "a": {"questions_file": "q.json", "missing": [], "versions": {
            "checks-v1": {"summary": summarize(rows), "questions": rows},
            "checks-v2": {"summary": summarize(later), "late_summary": summarize(later), "questions": later}}}}})
    assert "| | checks-v1 | checks-v2 | checks-v2, late questions |" in text
    assert "| wrong answers warned about | **1 of 1** | **0 of 1** | **0 of 1** |" in text
    assert "| x | 1 | 1 | **no** | doubtful | confirmed |" in text


def test_every_answerable_question_has_a_marked_place():
    marked = json.loads(EVIDENCE.read_text(encoding="utf-8"))["answers"]
    for _, questions, _ in SETS:
        for q in json.loads(questions.read_text(encoding="utf-8"))["questions"]:
            assert bool(q["expected_pages"]) == (q["id"] in marked), q["id"]
            for place in marked.get(q["id"], []):
                x0, y0, x1, y1 = place["box"]
                assert place["page"] in q["expected_pages"]
                assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
