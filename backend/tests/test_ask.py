"""Unit tests for backend/app/ask.py. None of them call an API or need a key.

index_pdf, search and answer are replaced on the ask module with fakes that
record their calls, settings come from ``monkeypatch.setenv``, and the PDFs
are tiny blank ones made with PyMuPDF.

Run from the repo root:
    python -m pytest backend/tests
"""

import json
from pathlib import Path

import pymupdf
import pytest

from backend.app import ask
from backend.app.answer import Answer, AnswerError, Citation, DailyLimitError, Usage
from backend.app.ratelimit import ApiError, RetriesExhaustedError
from backend.app.search import SearchResult

QUESTION = "What was the revenue in FY 2021?"
DOC_ID = "abc123def456"
SECRET = "sk-should-never-be-printed"


def blank_pdf(path: Path, pages: int) -> Path:
    with pymupdf.open() as pdf:
        for _ in range(pages):
            pdf.new_page()
        pdf.save(path)
    return path


def make_results(pages=(2, 1, 5)) -> list[SearchResult]:
    return [
        SearchResult(page=p, image=Path(f"pages/page_{p}.png"), faiss_score=0.5 - i * 0.1,
                     faiss_rank=i + 1, maxsim=7.0 - i, maxsim_per_token=0.6 - i * 0.1)
        for i, p in enumerate(pages)
    ]


def make_answer(pages_sent, found=True) -> Answer:
    return Answer(
        found=found,
        answer="1,450 crore" if found else "",
        citations=[Citation(2, "1450")] if found else [],
        pages_sent=list(pages_sent),
        usage=Usage(prompt_tokens=5_500, completion_tokens=12, total_tokens=5_512),
        seconds=1.5,
        wait_seconds=0.5,
        attempts=1,
        provider="groq",
        model="test-vlm",
    )


@pytest.fixture
def settings(monkeypatch):
    """Every required setting set to a dummy value (the keys to SECRET), default page limit."""
    for name in ask.REQUIRED_SETTINGS:
        monkeypatch.setenv(name, SECRET if name.endswith("_KEY") else f"test-{name.lower()}")
    monkeypatch.delenv("MAX_PDF_PAGES", raising=False)


@pytest.fixture
def pdf(tmp_path):
    return blank_pdf(tmp_path / "report.pdf", 5)


class FakePipeline:
    """Stands in for index_pdf, search and answer, and records how they were called."""

    def __init__(self):
        self.indexed = []
        self.searches = []
        self.questions = []
        self.found = True
        self.answer_errors = {}  # question -> exception to raise for it

    def index_pdf(self, path):
        self.indexed.append(Path(path))
        return DOC_ID

    def search(self, doc_id, question, top_k, rerank):
        self.searches.append({"doc_id": doc_id, "question": question, "top_k": top_k, "rerank": rerank})
        return make_results()[:top_k]

    def answer(self, question, results):
        self.questions.append(question)
        if question in self.answer_errors:
            raise self.answer_errors[question]
        return make_answer([r.page for r in results], found=self.found)


@pytest.fixture
def fake(monkeypatch, settings):
    pipeline = FakePipeline()
    monkeypatch.setattr(ask, "index_pdf", pipeline.index_pdf)
    monkeypatch.setattr(ask, "search", pipeline.search)
    monkeypatch.setattr(ask, "answer", pipeline.answer)
    return pipeline


def feed_input(monkeypatch, lines):
    """Make input() return *lines* one by one, then raise EOFError; return the prompts seen."""
    prompts, remaining = [], list(lines)

    def fake_input(prompt=""):
        prompts.append(prompt)
        if not remaining:
            raise EOFError
        return remaining.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)
    return prompts


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------

def test_parse_args_defaults():
    args = ask.parse_args(["--pdf", "doc.pdf", QUESTION])
    assert args.pdf == Path("doc.pdf")
    assert args.question == QUESTION
    assert (args.top_k, args.rerank, args.show_scores, args.as_json, args.interactive) == (3, True, False, False, False)


def test_parse_args_all_options():
    args = ask.parse_args(["--pdf", "doc.pdf", "--top-k", "1", "--no-rerank", "--show-scores", "--json", QUESTION])
    assert (args.top_k, args.rerank, args.show_scores, args.as_json) == (1, False, True, True)
    args = ask.parse_args(["--pdf", "doc.pdf", "-i"])
    assert args.interactive and args.question is None


@pytest.mark.parametrize("argv, message", [
    ([QUESTION], "--pdf"),
    (["--pdf", "doc.pdf"], "a question is required"),
    (["--pdf", "doc.pdf", "   "], "the question is empty"),
    (["--pdf", "doc.pdf", "--interactive", QUESTION], "not both"),
    (["--pdf", "doc.pdf", "--top-k", "0", QUESTION], "--top-k must be between 1 and 3"),
    (["--pdf", "doc.pdf", "--top-k", "4", QUESTION], "--top-k must be between 1 and 3"),
    (["--pdf", "doc.pdf", "--top-k", "two", QUESTION], "invalid int value"),
    (["--pdf", "doc.pdf", "--interactive", "--json"], "--json cannot be combined with --interactive"),
])
def test_parse_args_rejects_bad_command_lines(capsys, argv, message):
    with pytest.raises(SystemExit) as exit_info:
        ask.parse_args(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_options_reach_search_and_answer(fake, pdf):
    assert ask.main(["--pdf", str(pdf), "--top-k", "2", "--no-rerank", QUESTION]) == 0
    assert fake.indexed == [pdf]
    assert fake.searches == [{"doc_id": DOC_ID, "question": QUESTION, "top_k": 2, "rerank": False}]
    assert fake.questions == [QUESTION]


# --------------------------------------------------------------------------
# Page limit
# --------------------------------------------------------------------------

def test_pdf_over_the_page_limit_is_refused_before_indexing(fake, tmp_path, capsys):
    long_pdf = blank_pdf(tmp_path / "long.pdf", 51)
    assert ask.main(["--pdf", str(long_pdf), QUESTION]) == 1
    err = capsys.readouterr().err
    assert "Error: long.pdf has 51 pages; the limit is 50 pages (MAX_PDF_PAGES)." in err
    assert fake.indexed == [] and fake.questions == []


def test_pdf_at_the_page_limit_is_accepted(fake, tmp_path):
    assert ask.main(["--pdf", str(blank_pdf(tmp_path / "fifty.pdf", 50)), QUESTION]) == 0
    assert len(fake.indexed) == 1


def test_page_limit_comes_from_config(fake, pdf, monkeypatch, capsys):
    monkeypatch.setenv("MAX_PDF_PAGES", "4")
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 1
    assert "has 5 pages; the limit is 4 pages" in capsys.readouterr().err
    assert fake.indexed == []


# --------------------------------------------------------------------------
# Friendly errors
# --------------------------------------------------------------------------

def assert_friendly(capsys, expected):
    out, err = capsys.readouterr()
    assert err.startswith("Error: ") or "\nError: " in err
    assert expected in err
    assert "Traceback" not in err and "Traceback" not in out
    assert SECRET not in err and SECRET not in out


def test_missing_file(fake, tmp_path, capsys):
    assert ask.main(["--pdf", str(tmp_path / "nope.pdf"), QUESTION]) == 1
    assert_friendly(capsys, "PDF not found")


def test_not_a_pdf(fake, tmp_path, capsys):
    text = tmp_path / "notes.pdf"
    text.write_text("just some text", encoding="utf-8")
    assert ask.main(["--pdf", str(text), QUESTION]) == 1
    assert_friendly(capsys, "notes.pdf is not a PDF file")
    assert fake.indexed == []


def test_missing_api_keys_are_all_named(fake, pdf, monkeypatch, capsys):
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.setenv("JINA_API_KEY", "  ")
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 1
    assert_friendly(capsys, "Missing settings in backend/.env: JINA_API_KEY, GROQ_API_KEY.")
    assert fake.indexed == []


def test_daily_limit(fake, pdf, capsys):
    fake.answer_errors[QUESTION] = DailyLimitError("Groq daily limit reached (1000 requests / 200,000 tokens per day)")
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 1
    assert_friendly(capsys, "Groq daily limit reached")


def test_rejected_api_key(fake, pdf, capsys):
    fake.answer_errors[QUESTION] = ApiError("Groq API rejected the request (HTTP 401): Invalid API Key", 401, "{}")
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 1
    assert_friendly(capsys, "Groq rejected the API key (HTTP 401). Check GROQ_API_KEY in backend/.env.")


def test_invalid_answer(fake, pdf, capsys):
    fake.answer_errors[QUESTION] = AnswerError("groq gave an invalid reply twice: reply is not valid JSON")
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 1
    assert_friendly(capsys, "invalid reply twice")


def test_unexpected_errors_keep_their_traceback(fake, pdf):
    fake.answer_errors[QUESTION] = KeyError("a real bug")
    with pytest.raises(KeyError):
        ask.main(["--pdf", str(pdf), QUESTION])


def test_other_api_errors_are_not_hidden(fake, pdf):
    fake.answer_errors[QUESTION] = ApiError("Groq API rejected the request (HTTP 400): bad", 400, "{}")
    with pytest.raises(ApiError):
        ask.main(["--pdf", str(pdf), QUESTION])


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def test_json_output_shape(fake, pdf, capsys):
    assert ask.main(["--pdf", str(pdf), "--json", QUESTION]) == 0
    out, err = capsys.readouterr()
    assert err == ""  # no progress lines in --json mode
    result = json.loads(out)  # stdout holds only the JSON

    assert set(result) == {"pdf", "doc_id", "page_count", "question", "top_k", "rerank", "search", "answer", "checked",
                           "timing"}
    assert (result["pdf"], result["doc_id"], result["page_count"]) == (str(pdf), DOC_ID, 5)
    assert (result["question"], result["top_k"], result["rerank"]) == (QUESTION, 3, True)

    assert [row["page"] for row in result["search"]] == [2, 1, 5]
    for row in result["search"]:
        assert set(row) == {"page", "image", "faiss_score", "faiss_rank", "maxsim", "maxsim_per_token"}
        assert isinstance(row["image"], str)

    a = result["answer"]
    assert set(a) == {"found", "answer", "citations", "pages_sent", "usage", "seconds", "wait_seconds",
                      "attempts", "provider", "model"}
    assert (a["found"], a["answer"], a["pages_sent"]) == (True, "1,450 crore", [2, 1, 5])
    assert a["citations"] == [{"page": 2, "quote": "1450"}]
    assert a["usage"] == {"prompt_tokens": 5_500, "completion_tokens": 12, "total_tokens": 5_512}

    assert result["checked"]["verdict"] == "look"  # a blank page has no text layer
    assert set(result["checked"]) == {"found", "answer", "verdict", "citations", "note"}

    assert set(result["timing"]) == {"index", "search", "answer", "total"}
    assert all(isinstance(v, float) and v >= 0 for v in result["timing"].values())


def test_human_output(fake, pdf, capsys):
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 0
    out, err = capsys.readouterr()
    assert f"Document : report.pdf (5 pages, doc {DOC_ID})" in out
    assert f"Question : {QUESTION}" in out
    assert "Answer   : 1,450 crore" in out
    assert 'Cited    : page 2: "1450"' in out
    assert "Check    : can't be checked automatically\n         : Page 2 is a scan" in out
    assert "Sent     : pages 2, 1, 5 (v4 + MaxSim)" in out
    assert "Time     : " in out and "rate-limit wait" in out
    assert "Tokens   : Groq 5,512 (1 attempt) | Jina 0 tokens (question cached)" in out
    assert "maxsim" not in out  # no score table without --show-scores
    assert "Indexing report.pdf (5 pages" in err and "Asking test-groq_vlm_model" in err


def test_an_invented_quote_is_reported(fake, tmp_path, capsys):
    path = tmp_path / "text.pdf"
    with pymupdf.open() as document:
        for _ in range(5):
            document.new_page().insert_text((72, 72), "Revenue by year is shown in the table below.")
        document.save(path)
    assert ask.main(["--pdf", str(path), QUESTION]) == 0
    assert "Check    : DOUBTFUL, look at the page\n         : This quote is not on page 2" in capsys.readouterr().out


def test_human_output_with_scores_and_no_rerank(fake, pdf, capsys):
    assert ask.main(["--pdf", str(pdf), "--show-scores", "--no-rerank", QUESTION]) == 0
    out = capsys.readouterr().out
    assert "Search   : top 3 pages, FAISS order, no rerank" in out
    assert "faiss  faiss_rank   maxsim  per_token" in out
    assert "Sent     : pages 2, 1, 5 (v4 single, no rerank)" in out


def test_not_found_wording(fake, pdf, capsys):
    fake.found = False
    assert ask.main(["--pdf", str(pdf), QUESTION]) == 0  # "not found" is an answer, not an error
    out = capsys.readouterr().out
    assert "Answer   : Not found in the pages searched (2, 1, 5)." in out
    assert "Cited" not in out


# --------------------------------------------------------------------------
# Interactive mode
# --------------------------------------------------------------------------

def test_interactive_indexes_once_and_stops_on_exit(fake, pdf, monkeypatch, capsys):
    prompts = feed_input(monkeypatch, ["first question", "", "second question", "EXIT", "never asked"])
    assert ask.main(["--pdf", str(pdf), "--interactive"]) == 0
    assert len(fake.indexed) == 1
    assert fake.questions == ["first question", "second question"]
    assert len(prompts) == 4 and "exit" in prompts[0]
    assert capsys.readouterr().out.count("Answer   : 1,450 crore") == 2


def test_interactive_stops_at_end_of_input(fake, pdf, monkeypatch):
    feed_input(monkeypatch, ["only question"])
    assert ask.main(["--pdf", str(pdf), "-i"]) == 0
    assert fake.questions == ["only question"]


def test_interactive_goes_on_after_a_failed_answer(fake, pdf, monkeypatch, capsys):
    fake.answer_errors["bad"] = AnswerError("groq gave an invalid reply twice")
    feed_input(monkeypatch, ["bad", "good", "quit"])
    assert ask.main(["--pdf", str(pdf), "-i"]) == 0
    assert fake.questions == ["bad", "good"]
    out, err = capsys.readouterr()
    assert "Error: groq gave an invalid reply twice" in err
    assert "Answer   : 1,450 crore" in out


def test_interactive_goes_on_after_every_http_try_failed(fake, pdf, monkeypatch, capsys):
    fake.answer_errors["flaky"] = RetriesExhaustedError("Groq request failed after 5 tries: HTTP 503")
    feed_input(monkeypatch, ["flaky", "good", "quit"])
    assert ask.main(["--pdf", str(pdf), "-i"]) == 0
    assert fake.questions == ["flaky", "good"]
    out, err = capsys.readouterr()
    assert "Error: Groq request failed after 5 tries: HTTP 503" in err
    assert "Answer   : 1,450 crore" in out


def test_interactive_ends_at_the_daily_limit(fake, pdf, monkeypatch, capsys):
    fake.answer_errors["first"] = DailyLimitError("Groq daily limit reached")
    prompts = feed_input(monkeypatch, ["first", "second"])
    assert ask.main(["--pdf", str(pdf), "-i"]) == 1
    assert fake.questions == ["first"] and len(prompts) == 1
    assert "Error: Groq daily limit reached" in capsys.readouterr().err
