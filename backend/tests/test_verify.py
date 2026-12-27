"""Unit tests for backend/app/verify.py. The PDFs are made on the fly; the model is replaced by prepared answers."""

import pymupdf
import pytest

from backend.app import verify
from backend.app.answer import Answer, Citation, Usage
from backend.app.verify import (
    BY_EYE,
    CHECKS_V1,
    CONFIRMED,
    DOUBTFUL,
    INVENTED,
    LOOK,
    NOT_FOUND,
    OK,
    PARTLY,
    WRONG_PERIOD,
    WRONG_ROW,
    answer_and_check,
    check_answer,
    is_really_not_found,
    retry_note,
)


def reply(text="1450", citations=((1, "1450"),), found=True):
    return Answer(found, text, [Citation(p, q) for p, q in citations], [1, 2], Usage(10, 5, 15), 1.0, 0.0, 1, "fake", "m")


@pytest.fixture
def pdf(tmp_path):
    """Page 1: a bar chart and a table. Page 2: a scan (one picture, no text)."""
    path = tmp_path / "doc.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for x, value, year in ((100, "1200", "FY20"), (250, "1450", "FY21"), (400, "1800", "FY22")):
            page.insert_text((x, 200), value)
            page.insert_text((x, 300), year)
        for y, label, value in ((500, "PBT", "11,028"), (540, "PAT", "7,775")):
            page.insert_text((60, y), label)
            page.insert_text((400, y), value)
        scan = doc.new_page(width=600, height=800)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20))
        pix.clear_with(200)
        scan.insert_image(scan.rect, pixmap=pix)
        doc.save(path)
    return path


ASKED = "What was revenue in FY 2021?"


def test_a_good_answer_is_confirmed_with_a_box(pdf):
    checked = check_answer(ASKED, reply(), pdf)
    assert (checked.verdict, checked.citations[0].status, checked.citations[0].reason) == (CONFIRMED, OK, None)
    assert len(checked.citations[0].boxes) == 1


def test_an_invented_quote_is_doubtful(pdf):
    checked = check_answer(ASKED, reply("1600", [(1, "1600")]), pdf)
    assert (checked.verdict, checked.citations[0].status) == (DOUBTFUL, INVENTED)
    assert checked.citations[0].boxes == ()
    assert checked.answer == "1600"  # shown with a warning, never hidden


def test_the_wrong_year_is_doubtful_and_says_which(pdf):
    checked = check_answer("What was revenue in FY 2022?", reply(), pdf)
    assert (checked.verdict, checked.citations[0].status) == (DOUBTFUL, WRONG_PERIOD)
    assert "2022" in checked.citations[0].reason and "2021" in checked.citations[0].reason
    assert checked.citations[0].boxes  # the user can still see what was quoted


def test_no_period_in_the_question_means_no_period_check(pdf):
    assert check_answer("What was revenue?", reply(), pdf).verdict == CONFIRMED


def test_a_number_from_another_row_is_doubtful(pdf):
    checked = check_answer("What was PAT?", reply("11,028", [(1, "PAT ... 11,028")]), pdf)
    assert (checked.verdict, checked.citations[0].status) == (DOUBTFUL, WRONG_ROW)


def test_a_scan_asks_the_user_to_look(pdf):
    checked = check_answer("What is it?", reply("A stamp", [(2, "Approved")]), pdf)
    assert (checked.verdict, checked.citations[0].status) == (LOOK, BY_EYE)


def test_one_good_and_one_bad_citation_is_partly(pdf):
    assert check_answer(ASKED, reply(citations=[(1, "1450"), (1, "1600")]), pdf).verdict == PARTLY
    assert check_answer(ASKED, reply(citations=[(1, "1450"), (2, "x")]), pdf).verdict == PARTLY


def test_not_found_stays_not_found(pdf):
    checked = check_answer(ASKED, reply("", [], found=False), pdf)
    assert (checked.found, checked.verdict, checked.note) == (False, NOT_FOUND, None)


# ---- the not-found guard ----------------------------------------------------

@pytest.mark.parametrize("text", [
    "The document does not state the GPU memory required for training the big Transformer model.",
    "The pages don\u2019t mention a market share in Europe.",
    "The provided report does not contain this figure.",
    "GPU memory is not stated in the document.",
    "There is no information about Japan.",
    "Based on the pages, the report does not give a value for FY 2019.",
])
def test_guard_catches_not_stated(text):
    assert is_really_not_found(text)


@pytest.mark.parametrize("text", [
    "The encoder does not include masking.",
    "The guidance does not include acquisitions.",
    "Adjusted PAT doesn't include one-time items.",
    "1,450 crore",
    "Revenue was 1,450 crore. The document does not state the profit.",
    "Self-attention; the decoder is not shown in the figure",
])
def test_guard_leaves_true_answers_alone(text):
    assert not is_really_not_found(text)


def test_guard_turns_a_found_reply_into_not_found_and_keeps_the_words(pdf):
    text = "The document does not state the GPU memory."
    checked = check_answer("How much GPU memory?", reply(text), pdf)
    assert (checked.found, checked.answer, checked.verdict, checked.note) == (False, "", NOT_FOUND, text)


# ---- asking again -----------------------------------------------------------

class Asker:
    def __init__(self, *replies):
        self.replies, self.notes = list(replies), []

    def __call__(self, question, results, provider, note=None):
        self.notes.append(note)
        return self.replies.pop(0)


BAD, GOOD = reply("1600", [(1, "1600")]), reply()


def test_no_retry_unless_asked_for(pdf):
    ask = Asker(BAD)
    out = answer_and_check(ASKED, [], pdf, ask=ask)
    assert (out.checked.verdict, out.retried, len(ask.notes)) == (DOUBTFUL, False, 1)


def test_retry_keeps_the_better_answer(pdf):
    ask = Asker(BAD, GOOD)
    out = answer_and_check(ASKED, [], pdf, retry=True, ask=ask)
    assert (out.checked.answer, out.checked.verdict, out.retried, len(out.replies)) == ("1450", CONFIRMED, True, 2)


def test_retry_keeps_the_first_answer_when_the_second_is_no_better(pdf):
    out = answer_and_check(ASKED, [], pdf, retry=True, ask=Asker(BAD, reply("1700", [(1, "1700")])))
    assert (out.checked.answer, out.retried) == ("1600", True)


def test_a_good_answer_is_not_asked_again(pdf):
    ask = Asker(GOOD)
    assert not answer_and_check(ASKED, [], pdf, retry=True, ask=ask).retried
    assert ask.notes == [None]


def test_retry_note_holds_only_the_models_own_quote_and_the_page(pdf):
    checked = check_answer(ASKED, BAD, pdf)
    note = retry_note(checked)
    assert '"1600" was not found on page 1' in note
    for on_page in ("1450", "1200", "1800", "FY21", "PAT", "7,775"):  # nothing from the text layer
        assert on_page not in note


def test_no_note_for_a_wrong_period(pdf):
    # Its reason names a label read from the text layer, which may not go to the model.
    assert retry_note(check_answer("What was revenue in FY 2022?", reply(), pdf)) is None


def test_verdicts_are_all_ranked():
    assert set(verify._RANK) == set(verify.VERDICTS)


# --------------------------------------------------------------------------
# checks-v2
# --------------------------------------------------------------------------

@pytest.fixture
def table_pdf(tmp_path):
    """One table: a header with two years, and three rows."""
    path = tmp_path / "table.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for x, text in ((300, "FY25"), (450, "FY26")):
            page.insert_text((x, 100), text)
        for y, label, old, new in ((140, "Tax Expense", "2,100", "2,288"), (180, "Days Sales Outstanding", "68", "70"),
                                   (220, "Client count", "310", "325")):
            page.insert_text((60, y), label)
            page.insert_text((300, y), old)
            page.insert_text((450, y), new)
        doc.save(path)
    return path


def test_the_number_beside_a_label_quote_is_highlighted(table_pdf):
    ask = "What was the tax expense in FY26?"
    new = check_answer(ask, reply("2,288", [(1, "Tax Expense")]), table_pdf)
    old = check_answer(ask, reply("2,288", [(1, "Tax Expense")]), table_pdf, CHECKS_V1)
    assert (new.verdict, len(new.citations[0].boxes)) == (CONFIRMED, 2)
    assert (old.verdict, len(old.citations[0].boxes)) == (CONFIRMED, 1)


def test_the_period_of_the_number_beside_a_label_quote_is_checked(table_pdf):
    ask, wrong_year = "What was the tax expense in FY26?", reply("2,100", [(1, "Tax Expense")])
    assert check_answer(ask, wrong_year, table_pdf).citations[0].status == WRONG_PERIOD
    assert check_answer(ask, wrong_year, table_pdf, CHECKS_V1).verdict == CONFIRMED


@pytest.mark.parametrize("answer", ["325", "999"])  # in another row; nowhere on the page
def test_a_label_quote_without_its_number_asks_the_user_to_look(table_pdf, answer):
    checked = check_answer("What was the tax expense in FY26?", reply(answer, [(1, "Tax Expense")]), table_pdf)
    assert (checked.verdict, checked.citations[0].status) == (LOOK, BY_EYE)
    assert answer in checked.citations[0].reason


def test_a_number_from_another_row_is_doubtful(table_pdf):
    ask = "What were the days sales outstanding in FY26?"
    checked = check_answer(ask, reply("325", [(1, "325")]), table_pdf)
    assert (checked.verdict, checked.citations[0].status) == (DOUBTFUL, WRONG_ROW)
    assert "Client count" in checked.citations[0].reason
    assert retry_note(checked) is None  # page text may never reach the model
    assert check_answer(ask, reply("70", [(1, "70")]), table_pdf).verdict == CONFIRMED


def test_an_answer_in_words_needs_no_number(table_pdf):
    assert check_answer("Which cost is listed?", reply("Tax", [(1, "Tax Expense")]), table_pdf).verdict == CONFIRMED
