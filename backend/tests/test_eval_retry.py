"""Tests for the retry comparison (no API calls). They use the sample PDF, which is in the repo."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app import eval_retry
from backend.app.answer import Answer, Citation, Usage
from backend.app.eval_retry import Case, run, saved_reply, to_markdown
from backend.app.eval_set import EvalQuestion
from backend.app.verify import check_answer, retry_note

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "vision_rag_5_page_test_document.pdf"
QUESTION = "How many employees work in South India?"


def reply(answer: str, *citations, found=True) -> Answer:
    return Answer(found=found, answer=answer, citations=[Citation(p, q) for p, q in citations], pages_sent=[3, 1, 5],
                  usage=Usage(10, 2, 12), seconds=1.0, wait_seconds=0.0, attempts=1, provider="fake", model="fake")


@pytest.fixture
def case() -> Case:
    record = {"doc_id": "sample", "pages_sent": [3, 1, 5], "status": "answered",
              "answer": {"found": True, "answer": "999", "citations": [{"page": 3, "quote": "South India 999"}],
                         "attempts": 1, "provider": "fake", "model": "fake"}}
    question = EvalQuestion(id="t-01", pdf=SAMPLE.name, type="table", question=QUESTION, expected_answer="120", expected_pages=(3,))
    checked = check_answer(QUESTION, saved_reply(record), SAMPLE)
    return Case(question, SAMPLE, record, checked, retry_note(checked))


@pytest.fixture(autouse=True)
def fake_store(monkeypatch):
    monkeypatch.setattr(eval_retry, "load_store", lambda doc_id: SimpleNamespace(page_image=lambda p: Path(f"page_{p}.png")))


def test_a_good_second_answer_is_kept_and_saved(case, tmp_path):
    asked = []

    def ask(question, pages, provider, note):
        asked.append((question, [p.page for p in pages], note))
        return reply("120", (3, "South India ... 120"))

    checkpoint = tmp_path / "retry.jsonl"
    row = run([case], ask, checkpoint)[0]
    assert asked == [(QUESTION, [3, 1, 5], case.note)]
    assert (row["first"]["right"], row["second"]["right"], row["app_keeps"]) == ("wrong", "correct", "second")
    assert run([case], ask, checkpoint) == [row] and len(asked) == 1  # the second run asks nothing


def test_another_invented_quote_changes_nothing(case, tmp_path):
    row = run([case], lambda *a: reply("888", (3, "South India 888")), tmp_path / "retry.jsonl")[0]
    assert row["app_keeps"] == "first" and row["second"]["checks"] == "doubtful"


def test_the_table_shows_both_answers(case, tmp_path):
    rows = run([case], lambda *a: reply("120", (3, "South India ... 120")), tmp_path / "retry.jsonl")
    text = to_markdown({"created_utc": "now", "check_rule": "rule", "answers_looked_at": 5, "cases": rows})
    assert "1 of 5 saved answers" in text and "South India 999" in text and "| second | 12 |" in text
