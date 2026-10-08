"""Unit tests for backend/app/eval_set.py. None of them call an API or need a key.

Each test builds tiny blank PDFs in a temporary folder and writes a question
file next to them.

Run from the repo root:
    python -m pytest backend/tests
"""

import copy
import json
from pathlib import Path

import pymupdf
import pytest

from backend.app import eval_set
from backend.app.doc_store import file_sha256
from backend.app.eval_set import (
    TEMPLATE,
    EvalSetError,
    find_pdf,
    load_eval_set,
)


def make_pdf(path: Path, pages: int) -> Path:
    """Write a blank PDF with *pages* pages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as pdf:
        for _ in range(pages):
            pdf.new_page()
        pdf.save(path)
    return path


@pytest.fixture
def dirs(tmp_path):
    """Two PDF folders in search order, like eval/pdfs/ then backend/data/."""
    first, second = tmp_path / "eval_pdfs", tmp_path / "data"
    first.mkdir()
    second.mkdir()
    return first, second


@pytest.fixture
def valid(dirs):
    """A valid question set: report.pdf (3 pages) in the first folder, sample.pdf (2 pages) in the second."""
    report = make_pdf(dirs[0] / "report.pdf", 3)
    sample = make_pdf(dirs[1] / "sample.pdf", 2)
    return {
        "pdfs": {
            "report.pdf": {"source_url": "https://example.org/report.pdf", "sha256": file_sha256(report)},
            "sample.pdf": {"source_url": None, "sha256": file_sha256(sample)},
        },
        "questions": [
            {
                "id": "report-01",
                "pdf": "report.pdf",
                "question": "What was revenue?",
                "type": "table",
                "expected_pages": [2, 3],
                "expected_answer": "1,450 crore",
                "note": "row 1",
            },
            {
                "id": "sample-01",
                "pdf": "sample.pdf",
                "question": "What does the diagram show?",
                "type": "chart",
                "expected_pages": [1],
                "expected_answer": "an encoder",
            },
            {
                "id": "sample-02",
                "pdf": "sample.pdf",
                "question": "What is the market share in Europe?",
                "type": "unanswerable",
                "expected_pages": [],
                "expected_answer": "",
            },
        ],
    }


def write(tmp_path: Path, data) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def problems_for(tmp_path, dirs, data) -> list[str]:
    """Load *data* and return the problems it raises (the load must fail)."""
    with pytest.raises(EvalSetError) as info:
        load_eval_set(write(tmp_path, data), pdf_dirs=dirs)
    return info.value.problems


# --------------------------------------------------------------------------
# Valid files
# --------------------------------------------------------------------------

def test_valid_file_loads(tmp_path, dirs, valid):
    result = load_eval_set(write(tmp_path, valid), pdf_dirs=dirs)
    assert [q.id for q in result.questions] == ["report-01", "sample-01", "sample-02"]
    first = result.questions[0]
    assert first.expected_pages == (2, 3)
    assert first.expected_answer == "1,450 crore"
    assert first.note == "row 1"
    assert result.questions[1].note == ""  # optional field defaults to ""
    assert result.pdfs["report.pdf"].page_count == 3
    assert result.pdfs["report.pdf"].path == dirs[0] / "report.pdf"
    assert result.pdfs["sample.pdf"].path == dirs[1] / "sample.pdf"  # found in the second folder
    assert result.pdfs["sample.pdf"].source_url is None


def test_uppercase_hash_is_accepted(tmp_path, dirs, valid):
    # PowerShell's Get-FileHash prints the hash in upper case.
    valid["pdfs"]["report.pdf"]["sha256"] = valid["pdfs"]["report.pdf"]["sha256"].upper()
    result = load_eval_set(write(tmp_path, valid), pdf_dirs=dirs)
    assert result.pdfs["report.pdf"].sha256 == file_sha256(dirs[0] / "report.pdf")


def test_file_with_utf8_bom_loads(tmp_path, dirs, valid):
    # Windows PowerShell 5.1 and some editors save UTF-8 with a byte-order mark.
    path = tmp_path / "questions.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(valid).encode("utf-8"))
    assert len(load_eval_set(path, pdf_dirs=dirs).questions) == 3


def test_committed_template_loads():
    # Uses the real folders and the committed sample PDF, so the template can't go stale.
    result = load_eval_set(TEMPLATE)
    assert [q.type for q in result.questions] == ["table", "chart", "unanswerable"]
    assert result.pdfs["vision_rag_5_page_test_document.pdf"].page_count == 5


# --------------------------------------------------------------------------
# find_pdf
# --------------------------------------------------------------------------

def test_find_pdf(dirs):
    make_pdf(dirs[0] / "a.pdf", 1)
    assert find_pdf("a.pdf", dirs) == dirs[0] / "a.pdf"
    make_pdf(dirs[1] / "a.pdf", 1)
    with pytest.raises(ValueError, match="more than one folder"):
        find_pdf("a.pdf", dirs)
    with pytest.raises(FileNotFoundError):
        find_pdf("missing.pdf", dirs)
    with pytest.raises(ValueError, match="bare file name"):
        find_pdf("sub/a.pdf", dirs)


# --------------------------------------------------------------------------
# PDF problems
# --------------------------------------------------------------------------

def test_missing_pdf_file_names_both_folders_and_url(tmp_path, dirs, valid):
    (dirs[0] / "report.pdf").unlink()
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "report.pdf not found" in problem
    assert str(dirs[0]) in problem and str(dirs[1]) in problem
    assert "https://example.org/report.pdf" in problem


def test_pdf_in_both_folders(tmp_path, dirs, valid):
    make_pdf(dirs[1] / "report.pdf", 3)
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "more than one folder" in problem


def test_pdf_name_with_folder(tmp_path, dirs, valid):
    valid["pdfs"]["sub/report.pdf"] = valid["pdfs"].pop("report.pdf")
    valid["questions"][0]["pdf"] = "sub/report.pdf"
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "bare file name" in problem


def test_hash_mismatch_shows_the_real_hash(tmp_path, dirs, valid):
    valid["pdfs"]["report.pdf"]["sha256"] = "0" * 64
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "file has changed" in problem
    assert file_sha256(dirs[0] / "report.pdf") in problem


def test_pages_checked_even_when_hash_is_wrong(tmp_path, dirs, valid):
    # Both problems in one run, so the file can be fixed in one pass.
    valid["pdfs"]["report.pdf"]["sha256"] = ""
    valid["questions"][0]["expected_pages"] = [7]
    problems = problems_for(tmp_path, dirs, valid)
    assert len(problems) == 2
    assert "page(s) [7] out of range; report.pdf has pages 1-3" in problems[1]


def test_empty_hash_shows_the_real_hash(tmp_path, dirs, valid):
    valid["pdfs"]["report.pdf"]["sha256"] = ""
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "64 hex characters" in problem
    assert file_sha256(dirs[0] / "report.pdf") in problem


def test_not_a_pdf(tmp_path, dirs, valid):
    (dirs[0] / "report.pdf").write_bytes(b"hello, not a pdf")
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "is not a PDF file" in problem


def test_pdf_over_page_limit(tmp_path, dirs, valid, monkeypatch):
    monkeypatch.setenv("MAX_PDF_PAGES", "2")
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "report.pdf has 3 pages; the limit is 2" in problem


@pytest.mark.parametrize("url", ["example.org/report.pdf", "", 5])
def test_bad_source_url(tmp_path, dirs, valid, url):
    valid["pdfs"]["report.pdf"]["source_url"] = url
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "source_url must be an http(s) URL" in problem


def test_pdf_entry_fields(tmp_path, dirs, valid):
    del valid["pdfs"]["report.pdf"]["sha256"]
    valid["pdfs"]["report.pdf"]["sha"] = "x"
    problems = problems_for(tmp_path, dirs, valid)
    assert any("missing sha256" in p for p in problems)
    assert any("unknown field(s) sha" in p for p in problems)


# --------------------------------------------------------------------------
# Question problems
# --------------------------------------------------------------------------

def test_unknown_pdf_name(tmp_path, dirs, valid):
    valid["questions"][0]["pdf"] = "other.pdf"
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "unknown PDF 'other.pdf'" in problem


@pytest.mark.parametrize(
    "pages, expected",
    [
        ([0], "page(s) [0] out of range; report.pdf has pages 1-3"),
        ([4], "page(s) [4] out of range"),
        ([2, 2], "repeats page(s) [2]"),
        (["2"], "whole numbers"),
        ([True], "whole numbers"),  # JSON true is not page 1
        ([1.5], "whole numbers"),
        (2, "must be a list"),
    ],
)
def test_bad_expected_pages(tmp_path, dirs, valid, pages, expected):
    valid["questions"][0]["expected_pages"] = pages
    [problem] = problems_for(tmp_path, dirs, valid)
    assert expected in problem
    assert "report-01" in problem  # says which question


def test_missing_and_unknown_fields(tmp_path, dirs, valid):
    del valid["questions"][0]["expected_answer"]
    valid["questions"][0]["expected_page"] = [1]  # typo
    problems = problems_for(tmp_path, dirs, valid)
    assert any("missing expected_answer" in p for p in problems)
    assert any("unknown field(s) expected_page" in p for p in problems)


def test_duplicate_ids(tmp_path, dirs, valid):
    valid["questions"][1]["id"] = "report-01"
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "id 'report-01' is used 2 times" in problem


@pytest.mark.parametrize("qid", ["", "has space", "a/b", 7])
def test_bad_ids(tmp_path, dirs, valid, qid):
    valid["questions"][0]["id"] = qid
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "letters, digits" in problem


def test_unknown_type_explains_that_chart_means_any_visual(tmp_path, dirs, valid):
    valid["questions"][1]["type"] = "diagram"
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "type 'diagram' is not one of" in problem
    assert "chart (any visual element: charts, diagrams, figures, attention maps)" in problem


def test_unanswerable_with_pages(tmp_path, dirs, valid):
    valid["questions"][2]["expected_pages"] = [1]
    [problem] = problems_for(tmp_path, dirs, valid)
    assert "unanswerable question must have expected_pages []" in problem


def test_unanswerable_with_answer_text(tmp_path, dirs, valid):
    valid["questions"][2]["expected_answer"] = "not in document"
    [problem] = problems_for(tmp_path, dirs, valid)
    assert 'unanswerable question must have expected_answer ""' in problem


def test_answerable_needs_pages_and_answer(tmp_path, dirs, valid):
    valid["questions"][0]["expected_pages"] = []
    valid["questions"][0]["expected_answer"] = "  "
    problems = problems_for(tmp_path, dirs, valid)
    assert any("needs at least one expected page" in p for p in problems)
    assert any("needs a short expected_answer" in p for p in problems)


def test_empty_question_and_wrong_types(tmp_path, dirs, valid):
    valid["questions"][0]["question"] = " "
    valid["questions"][1]["note"] = 3
    problems = problems_for(tmp_path, dirs, valid)
    assert any("question is empty" in p for p in problems)
    assert any("note must be a string" in p for p in problems)


# --------------------------------------------------------------------------
# File-level problems
# --------------------------------------------------------------------------

def test_invalid_json_gives_line_and_column(tmp_path, dirs):
    path = tmp_path / "questions.json"
    path.write_text('{\n  "pdfs": {},\n  "questions": [\n    {"id": "a",}\n  ]\n}\n', encoding="utf-8")
    with pytest.raises(EvalSetError) as info:
        load_eval_set(path, pdf_dirs=dirs)
    assert "line 4" in info.value.problems[0]


def test_missing_question_file(tmp_path, dirs):
    with pytest.raises(FileNotFoundError, match="questions.template.json"):
        load_eval_set(tmp_path / "nope.json", pdf_dirs=dirs)


def test_top_level_fields(tmp_path, dirs, valid):
    data = {"pdfs": valid["pdfs"], "question": []}
    problems = problems_for(tmp_path, dirs, data)
    assert any("missing questions" in p for p in problems)
    assert any("unknown field(s) question" in p for p in problems)


def test_empty_question_list(tmp_path, dirs, valid):
    valid["questions"] = []
    assert problems_for(tmp_path, dirs, valid) == ["questions is empty"]


def test_all_problems_reported_together(tmp_path, dirs, valid):
    data = copy.deepcopy(valid)
    data["pdfs"]["report.pdf"]["sha256"] = "0" * 64
    data["questions"][0]["pdf"] = "other.pdf"
    data["questions"][1]["expected_pages"] = [9]
    data["questions"][2]["expected_pages"] = [1]
    problems = problems_for(tmp_path, dirs, data)
    assert len(problems) == 4
    message = str(EvalSetError(tmp_path / "questions.json", problems))
    assert message.startswith("questions.json: 4 problem(s):")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def test_main_ok_and_error(tmp_path, dirs, valid, monkeypatch, capsys):
    monkeypatch.setattr(eval_set, "PDF_DIRS", dirs)
    assert eval_set.main([str(write(tmp_path, valid))]) == 0
    out = capsys.readouterr().out
    assert "OK: 3 questions on 2 PDFs" in out
    assert "report.pdf: 3 pages, 1 question (" in out
    assert "sample.pdf: 2 pages, 2 questions (" in out
    assert "types: table 1, chart 1, text 0, unanswerable 1" in out

    valid["questions"][2]["expected_pages"] = [1]
    assert eval_set.main([str(write(tmp_path, valid))]) == 1
    assert "unanswerable question must have expected_pages []" in capsys.readouterr().err


def test_summary_singular(tmp_path, dirs, valid, monkeypatch, capsys):
    # One PDF with one page and one question: no "1 PDFs", "1 pages" or "1 questions".
    monkeypatch.setattr(eval_set, "PDF_DIRS", dirs)
    one = make_pdf(dirs[0] / "one.pdf", 1)
    data = {
        "pdfs": {"one.pdf": {"source_url": None, "sha256": file_sha256(one)}},
        "questions": [dict(valid["questions"][0], pdf="one.pdf", expected_pages=[1])],
    }
    assert eval_set.main([str(write(tmp_path, data))]) == 0
    out = capsys.readouterr().out
    assert "OK: 1 question on 1 PDF\n" in out
    assert "one.pdf: 1 page, 1 question (" in out


@pytest.mark.parametrize("count, expected", [(0, "0 PDFs"), (1, "1 PDF"), (2, "2 PDFs")])
def test_plural(count, expected):
    assert eval_set.plural(count, "PDF") == expected
