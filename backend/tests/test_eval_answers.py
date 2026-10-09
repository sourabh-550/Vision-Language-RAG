"""Unit tests for backend/app/eval_answers.py. None of them call an API or need a key.

The provider is a fake that hands out prepared replies, search is a fake that
returns fixed pages, and git is replaced, so the tests are fast and repeatable.

Run from the repo root:
    python -m pytest backend/tests
"""

import json

import pymupdf
import pytest
from PIL import Image

from backend.app import eval_answers, ratelimit
from backend.app.answer import AnswerProvider, DailyLimitError, GroqPacer, GroqProvider, ProviderReply, Usage
from backend.app.eval_answers import (
    BORDERLINE,
    CORRECT,
    EVAL_WRITES,
    GROQ_REQUEST,
    PENDING,
    WRONG,
    CheckpointError,
    JudgmentsError,
    accuracy,
    auto_verdict,
    attempt_entry,
    describe_expected,
    expected_position,
    failed_generation,
    judge_answer,
    load_judgments,
    open_checkpoint,
    parse_text,
    read_checkpoint,
    run_answers,
    run_config,
    score_run,
    select_questions,
    to_markdown,
)
from backend.app.eval_set import EvalPdf, EvalQuestion, EvalSet
from backend.app.ratelimit import ApiError
from backend.app.search import SearchResult

GIT = {"commit": "abc1234", "dirty": False, "dirty_paths": []}


# --------------------------------------------------------------------------
# Reading answers
# --------------------------------------------------------------------------

def test_labels_are_not_read_as_numbers():
    parsed = parse_text("In Q3FY26 and FY 2024-2025 (Table 3, row 2, Exhibit 4, Figure 1) the margin was 18.37%")
    assert [n.text for n in parsed.numbers] == ["18.37"]
    assert parsed.labels == ["fy 2024", "2025", "table 3", "row 2", "exhibit 4", "figure 1"]


def test_scales_units_currencies_and_ranges():
    parsed = parse_text("USD 5,082 Mn, ₹7,775 Cr, 1.5-3%, 37K and 8.2 percent")
    by_text = {n.text: n for n in parsed.numbers}
    assert by_text["5,082"].scale == 10**6 and by_text["7,775"].scale == 10**7
    assert by_text["1.5"].unit == "%" and by_text["3"].unit == "%"  # the range shares its %
    assert by_text["37"].scale == 1000 and by_text["8.2"].unit == "%"
    assert parsed.currencies == {"USD", "INR"}


def test_powers_of_ten():
    for text in ("3.3 x 10^18", "3.3 × 10¹⁸", "3.3e18", "3.3 · 10^18"):
        (n,) = parse_text(text).numbers
        assert (str(n.value), n.exp) == ("3.3", 18), text


def test_expected_integers_are_exact_unless_approximate():
    assert "[4 sig]" in describe_expected("1,800 crore")
    assert "[2 sig]" in describe_expected("About 37,000 tokens")
    assert "approximate" in describe_expected("About 37,000 tokens")
    assert describe_expected("") == "unanswerable: correct if found is false"


# --------------------------------------------------------------------------
# Judging answers
# --------------------------------------------------------------------------

INFY_02 = "1.5-3% in constant currency (cut from 1.5-3.5%)"


@pytest.mark.parametrize("expected, answer, verdict", [
    ("1,450 crore", "1450", CORRECT),
    ("1,450 crore", "₹1,450 Cr", CORRECT),
    ("1,450 crore", "1,450 million", WRONG),  # scale conflict
    ("1,800 crore", "1,600 crore", WRONG),
    ("1,800 crore", "1,750 crore", WRONG),
    ("18.37%", "18.4%", CORRECT),  # rounded, 3 significant digits
    ("18.37%", "18.37", BORDERLINE),  # % missing
    ("18.4%", "18.37%", BORDERLINE),  # more precise than expected
    ("24.9", "25", BORDERLINE),  # coarse rounding
    ("INR 7,775 Cr (INR 77,750 Mn)", "INR 77,750 Mn", CORRECT),  # same value after the scale
    ("USD 5,082 Mn", "USD 5.08 Bn", CORRECT),
    ("USD 3.6 Bn", "INR 3.6 Bn", WRONG),  # currency conflict
    (INFY_02, "1.5% to 3% in constant currency", CORRECT),
    (INFY_02, "1.5–3.5%", WRONG),  # 3 missing
    (INFY_02, "Cut from 1.5–3.5% to 1.5–3% in cc", CORRECT),
    ("3.3 x 10^18", "3.3 × 10¹⁸ FLOPs", CORRECT),
    ("3.3 x 10^18", "3.3e18", CORRECT),
    ("3.3 x 10^18", "3.3", BORDERLINE),  # power of ten missing
    ("3.3 x 10^18", "3.3 x 10^19", WRONG),
    ("Life Sciences (23.6% YoY)", "Life Sciences", CORRECT),
    ("Life Sciences (23.6% YoY)", "Financial Services", WRONG),
    ("Life Sciences (23.6% YoY)", "Life Sci.", BORDERLINE),
    ("About 37,000 tokens", "37K", CORRECT),
    ("About 0.4 seconds", "about 0.4 s", CORRECT),
    ("About 0.4 seconds", "0.4 hours", WRONG),  # time unit conflict
    ("Mask", "The Mask (opt.) step", CORRECT),
    ("making", 'The word "making"', CORRECT),
    ("18.37%", "In Q3FY26 the EBIT margin was 18.37%", CORRECT),
    ("1,450 crore", "Revenue in FY 2021 was ₹1,450 crore (Figure 1)", CORRECT),
    ("USD 5,082 Mn", "5,082, 5,040, 4,941, 48,211, 46,402, 42,279", BORDERLINE),  # lists a whole row
])
def test_judge_answer(expected, answer, verdict):
    assert judge_answer(expected, answer).verdict == verdict


def test_judge_answer_reasons():
    assert judge_answer("1,450 crore", "1450").reason == "exact"
    assert "rounded" in judge_answer("18.37%", "18.4%").reason
    assert "scale conflict" in judge_answer("1,450 crore", "1,450 million").reason
    assert judge_answer("Life Sciences (23.6% YoY)", "Life Sciences").reason == "words 2 of 2"


def test_auto_verdict_found_false_and_unanswerable():
    assert auto_verdict("", "answered", False, "").verdict == CORRECT
    assert auto_verdict("", "answered", True, "1,450 crore").verdict == WRONG
    assert auto_verdict("1,450 crore", "answered", False, "").reason == "said not found"
    assert auto_verdict("1,450 crore", "answer_error", None, "").verdict == WRONG


def test_accuracy_is_a_range_while_judgments_are_pending():
    rows = [{"verdict": CORRECT}, {"verdict": WRONG}, {"verdict": PENDING}, {"verdict": CORRECT}]
    acc = accuracy(rows)
    assert (acc["correct"], acc["wrong"], acc["pending"]) == (2, 1, 1)
    assert (acc["accuracy_low"], acc["accuracy_high"]) == (0.5, 0.75)


def test_expected_position():
    assert expected_position([4, 2, 1], [1, 2, 3]) == 2
    assert expected_position([4, 5, 6], [1]) is None


# --------------------------------------------------------------------------
# Provider error bodies
# --------------------------------------------------------------------------

def test_failed_generation_only_when_the_body_has_it():
    with_field = json.dumps({"error": {"code": "json_validate_failed", "failed_generation": '{"found": tru'}})
    assert failed_generation(with_field) == (True, '{"found": tru')
    without = json.dumps({"error": {"message": "Failed to generate JSON", "code": "json_validate_failed"}})
    assert failed_generation(without) == (False, None)
    assert failed_generation("not json") == (False, None)
    assert failed_generation(None) == (False, None)


def test_attempt_entry_records_problems_and_found_false_with_citations():
    content = json.dumps({"found": False, "answer": "", "citations": [{"page": 2, "quote": "x"}]})
    entry = attempt_entry(ProviderReply(content, Usage(10, 2, 12), "stop"), 6300, [2, 1, 3])
    assert entry["found_false_with_citations"] is True
    assert entry["problems"] == ["found is false but there are citations"]
    body = json.dumps({"error": {"code": "json_validate_failed", "failed_generation": "{}"}})
    rejected = attempt_entry(ProviderReply(None, rejected="schema", error_body=body), 6300, [2])
    assert rejected["failed_generation_present"] is True and rejected["error_body"] == body


# --------------------------------------------------------------------------
# Judgments file
# --------------------------------------------------------------------------

def test_load_judgments(tmp_path):
    assert load_judgments(tmp_path / "missing.json") == {}
    path = tmp_path / "j.json"
    path.write_text(json.dumps({"judgments": {"q1": {"answer": "25", "verdict": "correct", "note": ""}}}), encoding="utf-8")
    assert load_judgments(path)["q1"]["verdict"] == "correct"
    path.write_text(json.dumps({"judgments": {"q1": {"answer": "25", "verdict": "maybe"}}}), encoding="utf-8")
    with pytest.raises(JudgmentsError, match="q1"):
        load_judgments(path)


# --------------------------------------------------------------------------
# Checkpoint, resume and scoring (fake provider, fake search)
# --------------------------------------------------------------------------

def reply(found=True, answer_text="1,450 crore", citations=((2, "1450"),)) -> ProviderReply:
    content = json.dumps({"found": found, "answer": answer_text,
                          "citations": [{"page": p, "quote": q} for p, q in citations]})
    return ProviderReply(content, Usage(5_540, 30, 5_570), "stop")


class FakeProvider(AnswerProvider):
    name = "fake"

    def __init__(self, replies):
        self.queue = list(replies)
        self.calls = 0

    @property
    def model(self):
        return "fake-model"

    def generate(self, question, pages, retry_note=None):
        self.calls += 1
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def fake_git(monkeypatch):
    monkeypatch.setattr(eval_answers, "git_info", lambda ignore=(): dict(GIT))


@pytest.fixture
def world(tmp_path):
    """A 3-page PDF, its page images, three questions and a fake search."""
    pdf_path = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    for text in ("Company overview", "Total Revenue 1450 FY21 1800 FY22", "Scaled Dot-Product Attention"):
        doc.new_page(width=595, height=842).insert_text((72, 72), text)
    doc.save(pdf_path)
    doc.close()
    images = {}
    for page in (1, 2, 3):
        images[page] = tmp_path / f"page_{page}.png"
        Image.new("RGB", (40, 56), "white").save(images[page])

    questions = [
        EvalQuestion("q1", "doc.pdf", "Revenue in FY 2021?", "chart", (2,), "1,450 crore"),
        EvalQuestion("q2", "doc.pdf", "Market share in Europe?", "unanswerable", (), ""),
        EvalQuestion("q3", "doc.pdf", "Which step is optional?", "chart", (3,), "Mask"),
    ]
    eval_set = EvalSet({"doc.pdf": EvalPdf("doc.pdf", pdf_path, "pdfhash", None, 3)}, questions)
    searched = []

    def search_fn(q):
        searched.append(q.id)
        return [SearchResult(p, images[p], 0.7, i + 1, 10.0 - i, 0.7) for i, p in enumerate((2, 1, 3))]

    class World:
        pass

    w = World()
    w.eval_set, w.questions, w.search_fn, w.searched = eval_set, questions, search_fn, searched
    w.checkpoint = tmp_path / "runs" / "answers.jsonl"
    w.judgments = tmp_path / "judgments.json"
    w.questions_file = tmp_path / "questions.json"
    w.questions_file.write_text("{}", encoding="utf-8")
    w.config = run_config("fake-model", "jina-embeddings-v4")
    return w


def run(w, provider, ids=None):
    selected = select_questions(w.eval_set, ids)
    return run_answers(w.eval_set, selected, w.checkpoint, w.config, {"doc.pdf": "doc123"}, w.search_fn, provider)


def score(w, ids=None):
    return score_run(w.eval_set, select_questions(w.eval_set, ids), w.checkpoint, w.judgments, w.questions_file)


def test_run_saves_every_answer_and_scores_them(world):
    provider = FakeProvider([reply(), reply(False, "", ()), reply(True, "Mask", ((3, "Mask (opt.)"),))])
    report = run(world, provider)
    assert report.asked == ["q1", "q2", "q3"] and not report.failed and report.stopped is None
    header, records, bad = read_checkpoint(world.checkpoint)
    assert header["config"] == world.config and bad == 0
    assert records["q1"]["pages_sent"] == [2, 1, 3]
    assert records["q1"]["answer"]["citations"] == [{"page": 2, "quote": "1450"}]
    assert records["q1"]["usage"]["total_tokens"] == 5_570
    assert records["q1"]["counted_input_tokens"] > 3 * 2048

    result = score(world)
    rows = {r["id"]: r for r in result["questions"]}
    assert rows["q1"]["verdict"] == CORRECT and rows["q1"]["expected_position"] == 1
    assert rows["q1"]["citations"][0]["quote_status"] == "verified"
    assert rows["q1"]["supported_correct"]
    assert rows["q2"]["verdict"] == CORRECT
    assert rows["q3"]["citations"][0]["quote_status"] == "not_found"  # "Mask (opt.)" is not on the page
    assert rows["q3"]["citations"][0]["invented"]
    assert result["final"] is True
    assert result["summary"]["overall"]["correct"] == 3
    assert result["summary"]["citations"]["invented"] == 1


def test_daily_limit_stops_cleanly_and_the_next_run_continues(world):
    first = FakeProvider([reply(), DailyLimitError("Groq daily limit reached")])
    report = run(world, first)
    assert report.asked == ["q1"] and report.stopped.startswith("daily limit")
    assert first.calls == 2
    assert set(read_checkpoint(world.checkpoint)[1]) == {"q1"}

    second = FakeProvider([reply(False, "", ()), reply(True, "Mask", ((3, "Scaled Dot-Product"),))])
    report = run(world, second)
    assert report.reused == ["q1"] and report.asked == ["q2", "q3"]
    assert second.calls == 2  # q1 was not asked again
    assert set(read_checkpoint(world.checkpoint)[1]) == {"q1", "q2", "q3"}


def test_transient_failure_is_not_saved_and_is_retried_next_run(world):
    report = run(world, FakeProvider([ApiError("Groq API rejected (HTTP 400)", 400, "{}"), reply(False, "", ()),
                                      reply(True, "Mask", ((3, "Attention"),))]))
    assert [qid for qid, _ in report.failed] == ["q1"] and report.asked == ["q2", "q3"]
    assert run(world, FakeProvider([reply()])).asked == ["q1"]


def test_rejected_key_stops_the_run(world):
    report = run(world, FakeProvider([ApiError("Groq API rejected (HTTP 401)", 401, "{}")]))
    assert report.stopped.startswith("API key rejected") and not report.asked


def test_invalid_twice_is_saved_as_answer_error(world):
    bad = ProviderReply("not json", Usage(5_540, 5, 5_545), "stop")
    run(world, FakeProvider([bad, bad]), ids="q1")
    record = read_checkpoint(world.checkpoint)[1]["q1"]
    assert record["status"] == "answer_error" and record["attempts"] == 2
    assert record["usage"]["total_tokens"] == 2 * 5_545
    row = score(world, "q1")["questions"][0]
    assert row["verdict"] == WRONG and row["auto"]["reason"] == "answer error"
    assert run(world, FakeProvider([]), ids="q1").reused == ["q1"]  # a final outcome: not asked again


def test_retry_is_recorded_with_its_reason(world):
    body = json.dumps({"error": {"code": "json_validate_failed", "message": "Failed to generate JSON"}})
    rejected = ProviderReply(None, rejected="the reply did not match the required JSON schema", error_body=body)
    run(world, FakeProvider([rejected, reply()]), ids="q1")
    row = score(world, "q1")["questions"][0]
    assert row["attempts"] == 2 and row["retry_reasons"] == ["json_validate_failed"]
    assert row["json_validate_failed"] == 1 and row["failed_generation_present"] == 0


def test_ids_select_questions(world):
    provider = FakeProvider([reply(True, "Mask", ((3, "Attention"),))])
    assert run(world, provider, ids="q3").asked == ["q3"]
    assert world.searched == ["q3"]
    with pytest.raises(ValueError, match="nope"):
        select_questions(world.eval_set, "q1,nope")


def test_changed_question_text_is_asked_again(world):
    run(world, FakeProvider([reply()]), ids="q1")
    changed = EvalQuestion("q1", "doc.pdf", "What was revenue in FY 2021?", "chart", (2,), "1,450 crore")
    world.eval_set = EvalSet(world.eval_set.pdfs, [changed] + world.questions[1:])
    assert run(world, FakeProvider([reply()]), ids="q1").asked == ["q1"]
    assert read_checkpoint(world.checkpoint)[1]["q1"]["question"] == changed.question  # the last line wins


def test_other_settings_are_refused(world):
    run(world, FakeProvider([reply()]), ids="q1")
    with pytest.raises(CheckpointError, match="model"):
        open_checkpoint(world.checkpoint, run_config("another-model", "jina-embeddings-v4"))


def test_torn_last_line_is_skipped_and_appending_still_works(world):
    run(world, FakeProvider([reply()]), ids="q1")
    with world.checkpoint.open("a", encoding="utf-8") as f:
        f.write('{"kind": "answer", "id": "q2", "que')  # a write killed halfway
    header, records, bad = read_checkpoint(world.checkpoint)
    assert bad == 1 and set(records) == {"q1"}
    run(world, FakeProvider([reply(False, "", ())]), ids="q2")
    header, records, bad = read_checkpoint(world.checkpoint)
    assert bad == 1 and set(records) == {"q1", "q2"}


def test_rescore_makes_no_api_calls(world, monkeypatch):
    run(world, FakeProvider([reply(), reply(False, "", ()), reply(True, "Mask", ((3, "Attention"),))]))

    def no_network(*args, **kwargs):
        raise AssertionError("rescoring must not call any API")

    monkeypatch.setattr(ratelimit.requests, "request", no_network)
    first, second = score(world), score(world)
    assert first["summary"] == second["summary"]


def test_missing_answers_make_the_result_not_final(world):
    run(world, FakeProvider([reply()]), ids="q1")
    result = score(world)
    assert result["missing"] == ["q2", "q3"] and result["final"] is False


def test_borderline_is_pending_until_judged_and_judgments_go_stale(world):
    run(world, FakeProvider([reply(True, "1,500 crore")]), ids="q1")  # coarse rounding of 1,450
    result = score(world, "q1")
    assert result["questions"][0]["auto"]["verdict"] == BORDERLINE
    assert result["pending"] == ["q1"] and result["final"] is False
    assert result["summary"]["overall"]["accuracy_low"] == 0 and result["summary"]["overall"]["accuracy_high"] == 1
    assert "not final: 1 pending" in to_markdown(result)

    world.judgments.write_text(json.dumps({"judgments": {"q1": {"answer": "1,500 crore", "verdict": "wrong"}}}),
                               encoding="utf-8")
    judged = score(world, "q1")
    assert judged["questions"][0]["verdict"] == WRONG and judged["final"] is True
    assert judged["judgments"]["applied"] == ["q1"]

    world.judgments.write_text(json.dumps({"judgments": {"q1": {"answer": "1,550 crore", "verdict": "wrong"}}}),
                               encoding="utf-8")
    stale = score(world, "q1")
    assert stale["judgments"]["stale"] == ["q1"] and stale["questions"][0]["verdict"] == PENDING


def test_judgment_can_override_a_clear_verdict(world):
    run(world, FakeProvider([reply()]), ids="q1")
    world.judgments.write_text(json.dumps({"judgments": {"q1": {"answer": "1,450 crore", "verdict": "wrong"}}}),
                               encoding="utf-8")
    result = score(world, "q1")
    assert result["questions"][0]["verdict"] == WRONG
    assert result["judgments"]["overrides"] == ["q1"]


def test_markdown_has_the_verdict_table(world):
    run(world, FakeProvider([reply(), reply(False, "", ()), reply(True, "Mask", ((3, "Attention"),))]))
    md = to_markdown(score(world))
    assert "| id | type | expected | answer | verdict | reason |" in md
    assert "| q1 | chart | 1,450 crore | 1,450 crore | correct | exact |" in md
    assert "| q2 | unanswerable | – | *(not found)* | correct | said not found |" in md
    assert "**final**" in md


# --------------------------------------------------------------------------
# Settings recorded = settings sent
# --------------------------------------------------------------------------

def test_recorded_groq_settings_match_what_the_provider_sends(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_URL", "https://groq.test/openai/v1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_VLM_MODEL", "test-vlm")
    sent = []

    class Response:
        status_code, headers = 200, {}
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    def fake_request(method, url, headers=None, json=None, timeout=None):
        sent.append(json)
        return Response()

    monkeypatch.setattr(ratelimit.requests, "request", fake_request)
    image = tmp_path / "p.png"
    Image.new("RGB", (8, 8)).save(image)
    GroqProvider(GroqPacer(30, 7000, 1000, 200_000)).generate("q?", [(1, image)])
    payload = sent[0]
    for key in ("temperature", "max_completion_tokens", "reasoning_effort"):
        assert payload[key] == GROQ_REQUEST[key], key
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True


def test_eval_writes_cover_the_files_the_evaluation_writes(world):
    assert {"eval/runs/", "eval/results/", "eval/answer_judgments.json"} == set(EVAL_WRITES)
    assert eval_answers.default_checkpoint("qwen/qwen3.8-27b").name == "answers_qwen-qwen3.8-27b.jsonl"
