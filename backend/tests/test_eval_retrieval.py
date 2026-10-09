"""Unit tests for the metric and summary functions in backend/app/eval_retrieval.py.
None of them call an API or need a key.

The chance-level formulas are also checked by brute force: averaging the
metric over every possible page order must give the same number.

Run from the repo root:
    python -m pytest backend/tests
"""

import itertools
import statistics
import subprocess

import pytest

from backend.app import eval_retrieval
from backend.app.eval_retrieval import (
    METHODS,
    chance_hit_at_k,
    chance_mrr,
    chance_scores,
    first_hit_rank,
    git_info,
    hit_at_k,
    is_ignored,
    porcelain_paths,
    reciprocal_rank,
    score_ranking,
    summarize,
    to_markdown,
)


# --------------------------------------------------------------------------
# hit@k, first-hit rank, reciprocal rank
# --------------------------------------------------------------------------

def test_first_hit_rank_one_expected_page():
    assert first_hit_rank([3, 1, 2], [1]) == 2
    assert first_hit_rank([3, 1, 2], [3]) == 1


def test_first_hit_rank_uses_best_of_several_expected_pages():
    # Pages 1 and 3 both hold the answer; page 3 comes first, at rank 2.
    assert first_hit_rank([2, 3, 1, 4], [1, 3]) == 2


def test_first_hit_rank_none_when_absent():
    # A v4 ranking can stop at the FAISS candidates, so an expected page may be missing.
    assert first_hit_rank([2, 3], [5]) is None


def test_hit_at_k_any_expected_page_counts():
    ranking = [4, 2, 1, 3]
    assert not hit_at_k(ranking, [1, 3], 1)
    assert not hit_at_k(ranking, [1, 3], 2)
    assert hit_at_k(ranking, [1, 3], 3)  # page 1 at rank 3 is enough; page 3 need not be found
    assert hit_at_k(ranking, [4], 1)


def test_hit_at_k_larger_than_ranking():
    assert hit_at_k([2, 1], [1], 3)
    assert not hit_at_k([2, 1], [5], 3)


def test_reciprocal_rank():
    assert reciprocal_rank([1, 2, 3], [1]) == 1.0
    assert reciprocal_rank([2, 3, 1], [1]) == pytest.approx(1 / 3)
    assert reciprocal_rank([2, 3, 1], [3, 1]) == pytest.approx(1 / 2)
    assert reciprocal_rank([2, 3], [1]) == 0.0


@pytest.mark.parametrize("call", [
    lambda: first_hit_rank([1, 2], []),
    lambda: hit_at_k([1, 2], [], 1),
    lambda: reciprocal_rank([1, 2], []),
    lambda: hit_at_k([1, 2], [1], 0),
])
def test_bad_arguments_raise(call):
    with pytest.raises(ValueError):
        call()


def test_score_ranking_fields():
    assert score_ranking([2, 3, 1], [1]) == {"first_hit_rank": 3, "hit@1": False, "hit@3": True, "rr": pytest.approx(1 / 3)}
    assert score_ranking([2, 3], [1]) == {"first_hit_rank": None, "hit@1": False, "hit@3": False, "rr": 0.0}


# --------------------------------------------------------------------------
# Chance level
# --------------------------------------------------------------------------

def test_chance_hit_hand_computed():
    assert chance_hit_at_k(5, 1, 1) == pytest.approx(1 / 5)
    assert chance_hit_at_k(5, 1, 3) == pytest.approx(3 / 5)  # the 5-page sample: 60% hit@3 by luck
    assert chance_hit_at_k(8, 3, 1) == pytest.approx(3 / 8)
    assert chance_hit_at_k(5, 2, 3) == pytest.approx(1 - 1 / 10)  # only {wrong, wrong, wrong} misses: C(3,3)/C(5,3)


def test_chance_hit_is_certain_when_k_covers_the_misses():
    assert chance_hit_at_k(3, 1, 3) == 1.0
    assert chance_hit_at_k(3, 1, 10) == 1.0  # k above the page count
    assert chance_hit_at_k(5, 3, 3) == 1.0  # only 2 wrong pages, so 3 picks must include a right one


def test_chance_mrr_hand_computed():
    # One expected page among 5: rank 1..5 equally likely, so (1 + 1/2 + 1/3 + 1/4 + 1/5) / 5.
    assert chance_mrr(5, 1) == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5) / 5)
    assert chance_mrr(1, 1) == 1.0
    assert chance_mrr(4, 4) == 1.0


@pytest.mark.parametrize("n_pages, expected", [(4, [1]), (5, [2, 4]), (6, [1, 3, 6])])
def test_chance_matches_brute_force_over_all_orders(n_pages, expected):
    orders = list(itertools.permutations(range(1, n_pages + 1)))
    for k in (1, 3):
        brute = statistics.fmean(hit_at_k(list(o), expected, k) for o in orders)
        assert chance_hit_at_k(n_pages, len(expected), k) == pytest.approx(brute)
    brute_mrr = statistics.fmean(reciprocal_rank(list(o), expected) for o in orders)
    assert chance_mrr(n_pages, len(expected)) == pytest.approx(brute_mrr)


@pytest.mark.parametrize("call", [
    lambda: chance_hit_at_k(5, 0, 1),
    lambda: chance_hit_at_k(5, 6, 1),
    lambda: chance_hit_at_k(5, 1, 0),
    lambda: chance_mrr(3, 0),
    lambda: chance_mrr(3, 4),
])
def test_chance_bad_arguments_raise(call):
    with pytest.raises(ValueError):
        call()


def test_chance_scores_keys():
    assert set(chance_scores(5, 1)) == {"hit@1", "hit@3", "mrr"}


# --------------------------------------------------------------------------
# summarize
# --------------------------------------------------------------------------

def record(qid, pdf, qtype, expected, page_count, rankings):
    """A question record shaped like run() builds it; *rankings* maps method -> page order."""
    methods = {m: {"ranking": rankings[m], "scores": [0.5] * len(rankings[m])} for m in METHODS}
    methods["v4-maxsim"]["per_token"] = [0.5] * len(rankings["v4-maxsim"])
    r = {"id": qid, "pdf": pdf, "type": qtype, "question": "?", "expected_pages": expected,
         "page_count": page_count, "methods": methods}
    if expected:
        for m in METHODS:
            methods[m].update(score_ranking(rankings[m], expected))
        r["chance"] = chance_scores(page_count, len(expected))
    return r


def same(order):
    return {m: order for m in METHODS}


RECORDS = [
    # a.pdf, 4 pages: one hit at rank 1, one at rank 2 (for every method).
    record("a1", "a.pdf", "table", [1], 4, same([1, 2, 3, 4])),
    record("a2", "a.pdf", "chart", [3], 4, same([1, 3, 2, 4])),
    # b.pdf, 5 pages: clip-v2 misses the top 3, v4 finds it first.
    record("b1", "b.pdf", "table", [5], 5, {"clip-v2": [1, 2, 3, 4, 5], "v4-single": [5, 1, 2, 3, 4], "v4-maxsim": [5, 1, 2, 3, 4]}),
    # Unanswerable: must be left out of every summary.
    record("b2", "b.pdf", "unanswerable", [], 5, same([1, 2, 3, 4, 5])),
]


def test_summarize_overall_skips_unanswerable():
    overall = summarize(RECORDS)
    assert list(overall) == ["all"]
    group = overall["all"]
    assert group["n"] == 3
    assert group["methods"]["clip-v2"]["hit@1"] == pytest.approx(1 / 3)
    assert group["methods"]["clip-v2"]["hit@3"] == pytest.approx(2 / 3)
    assert group["methods"]["clip-v2"]["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 5) / 3)
    assert group["methods"]["v4-maxsim"]["hit@1"] == pytest.approx(2 / 3)
    assert group["methods"]["v4-maxsim"]["mrr"] == pytest.approx((1 + 1 / 2 + 1) / 3)
    assert group["chance"]["hit@1"] == pytest.approx((1 / 4 + 1 / 4 + 1 / 5) / 3)


def test_summarize_by_pdf_and_order():
    by_pdf = summarize(RECORDS, "pdf", ["b.pdf", "a.pdf"])
    assert list(by_pdf) == ["b.pdf", "a.pdf"]
    assert by_pdf["b.pdf"]["n"] == 1  # the unanswerable b2 is not counted
    assert by_pdf["b.pdf"]["methods"]["clip-v2"]["hit@3"] == 0.0
    assert by_pdf["b.pdf"]["methods"]["v4-single"]["hit@1"] == 1.0
    assert by_pdf["a.pdf"]["methods"]["v4-single"]["mrr"] == pytest.approx(0.75)


def test_summarize_by_type_leaves_out_groups_without_answerable_questions():
    by_type = summarize(RECORDS, "type", ["table", "chart", "text"])
    assert list(by_type) == ["table", "chart"]  # no "text" questions, and "unanswerable" has none answerable
    assert by_type["table"]["n"] == 2


def test_markdown_has_every_section():
    result = {
        "created_utc": "2026-10-08T12:00:00+00:00",
        "git": {"commit": "abc1234", "dirty": False},
        "questions_file": "eval/questions.json",
        "questions_sha256": "0" * 64,
        "counts": {"questions": 4, "answerable": 3, "unanswerable": 1},
        "settings": {"render_dpi": 150, "methods": {
            "clip-v2": {"model": "clip", "page_image": "full size", "query_task": "retrieval.query"},
            "v4-single": {"model": "v4", "page_image": "fit", "pages_ranked": "top 20"},
            "v4-maxsim": {"model": "v4"},
        }},
        "summary": {"overall": summarize(RECORDS), "by_pdf": summarize(RECORDS, "pdf"), "by_type": summarize(RECORDS, "type")},
        "questions": RECORDS,
        "jina_usage": {
            "indexing": {"a.pdf": {"v4": {"api_calls": 0, "cache_hits": 8, "tokens": 0},
                                   "clip-v2": {"api_calls": 0, "cache_hits": 4, "tokens": 0}}},
            "questions": {"v4": {"api_calls": 0, "cache_hits": 8, "tokens": 0}, "clip-v2": {"api_calls": 0, "cache_hits": 4, "tokens": 0}},
            "total": {"v4": {"api_calls": 0, "cache_hits": 16, "tokens": 0}, "clip-v2": {"api_calls": 0, "cache_hits": 8, "tokens": 0}},
        },
    }
    md = to_markdown(result)
    for heading in ("## Overall", "## Per PDF", "## Per question type", "## Per question (answerable)",
                    "## Unanswerable questions", "## Jina usage"):
        assert heading in md
    assert "| all | 3 | hit@1 | 33% (1/3) | 67% (2/3) | 67% (2/3) |" in md
    assert "| b1 | table | 5 | 5 | 1, 2, 3 | 5, 1, 2 | 5, 1, 2 | 5 / 1 / 1 |" in md
    assert "| b2 | b.pdf |" in md


# --------------------------------------------------------------------------
# git_info: which files make the tree dirty
# --------------------------------------------------------------------------

# `git status --porcelain=v1 -z --untracked-files=all` output: modified, untracked, staged, a rename (new, then old).
PORCELAIN = (" M backend/app/answer.py\0?? eval/runs/answers_m.jsonl\0?? eval/results/answers_x.md\0"
             "M  eval/answer_judgments.json\0R  eval/new.md\0eval/old.md\0?? eval/questions.json\0")


def test_porcelain_paths_reads_every_entry_and_skips_rename_sources():
    assert porcelain_paths(PORCELAIN) == ["backend/app/answer.py", "eval/answer_judgments.json", "eval/new.md",
                                          "eval/questions.json", "eval/results/answers_x.md", "eval/runs/answers_m.jsonl"]
    assert porcelain_paths("") == []


def test_is_ignored_matches_files_and_folders():
    rules = ("eval/runs/", "eval/answer_judgments.json")
    assert is_ignored("eval/runs/answers_m.jsonl", rules)
    assert is_ignored("eval/answer_judgments.json", rules)
    assert not is_ignored("eval/runs_old.txt", rules)  # a folder rule needs the "/"
    assert not is_ignored("eval/answer_judgments.json.bak", rules)


@pytest.fixture
def fake_git(monkeypatch):
    def run(args, **kwargs):
        out = "abc1234\n" if args[1] == "rev-parse" else fake_git.status
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    fake_git.status = PORCELAIN
    monkeypatch.setattr(eval_retrieval.subprocess, "run", run)
    return fake_git


def test_git_info_lists_the_paths_that_make_it_dirty(fake_git):
    info = git_info(("eval/runs/", "eval/results/", "eval/answer_judgments.json"))
    assert info["commit"] == "abc1234"
    assert info["dirty"] is True
    assert info["dirty_paths"] == ["backend/app/answer.py", "eval/new.md", "eval/questions.json"]


def test_git_info_is_clean_when_only_ignored_files_changed(fake_git):
    fake_git.status = "?? eval/runs/answers_m.jsonl\0 M eval/results/answers_x.json\0"
    assert git_info(("eval/runs/", "eval/results/"))["dirty"] is False
    assert git_info()["dirty_paths"] == ["eval/results/answers_x.json", "eval/runs/answers_m.jsonl"]


def test_git_info_without_git(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("git not found")

    monkeypatch.setattr(eval_retrieval.subprocess, "run", broken)
    assert git_info() == {"commit": None, "dirty": None, "dirty_paths": None}
