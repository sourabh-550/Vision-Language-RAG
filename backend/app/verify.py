"""
verify.py
---------
Checks an answer before the user sees it (milestone 4), and finds the places to
highlight. Runs only AFTER the answer exists, on the cited pages' text layer
(the image-only rule), and never sends any of that text to a model.

  not-found guard  "The document does not state..." with found: true becomes a
                   not-found answer.
  quote check      is the quote on the cited page? (quote_check.py, quotes-v2)
  row check        are its label and its number in one table row? (locate.py)
  period check     does it belong to the year or quarter asked about? (locate.py)
  value check      the quote is only a label ("Tax Expense"): find the answer's
                   number beside it, then check and highlight that too (checks-v2)
  label check      the quote is only a number: is its row the one asked about?
                   (locate.py, checks-v2)

checks-v1 is kept so that eval_checks.py can measure both versions.

Every citation gets a status, and the answer gets one verdict:

  confirmed   every citation passed
  partly      at least one passed, at least one did not
  look        nothing is wrong, but the text layer can't confirm it (a scan, or
              a label inside a picture): the user should look at the page
  doubtful    no citation passed and at least one failed
  not_found   the document doesn't answer the question
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .answer import Answer, AnswerProvider, Citation, answer
from .locate import Box, Location, answer_values, any_fit, locate_quote, periods_in, wrong_label
from .quote_check import QUOTE_RULE, check_quote, numbers_in, read_page, read_words
from .search import SearchResult

CHECKS_V1, CHECKS_V2 = "checks-v1", "checks-v2"
CHECK_RULE = f"{CHECKS_V2} {QUOTE_RULE}"  # part of the answer cache key: new rules never reuse old answers

CONFIRMED, PARTLY, LOOK, DOUBTFUL, NOT_FOUND = "confirmed", "partly", "look", "doubtful", "not_found"
VERDICTS = (CONFIRMED, PARTLY, LOOK, DOUBTFUL, NOT_FOUND)

# Citation statuses
OK, INVENTED, WRONG_ROW, WRONG_PERIOD, BY_EYE = "ok", "not_on_page", "wrong_row", "wrong_period", "by_eye"
FAILED = (INVENTED, WRONG_ROW, WRONG_PERIOD)


# --------------------------------------------------------------------------
# Not-found guard
# --------------------------------------------------------------------------

# A found answer whose own text says the document lacks the information. Matched case-insensitively.
_NEG_VERBS = "state|mention|specify|provide|contain|include|say|give|report|show|list|indicate|disclose|appear"
_NEG_PARTICIPLES = "stated|mentioned|specified|provided|given|reported|shown|listed|included|disclosed|available"
NOT_IN_DOCUMENT_PATTERNS = (
    rf"\b(?:(?:does|do|did) not|doesn't|don't|didn't) (?:{_NEG_VERBS})\b",
    rf"\b(?:(?:is|are|was|were) not|isn't|aren't) (?:{_NEG_PARTICIPLES})\b",
    r"\bnot (?:stated|mentioned|specified|provided|given|reported|available|disclosed) in\b",
    r"\bno (?:information|data|mention|details|figures?) (?:on|about|for|of)\b",
    r"\b(?:cannot|can't|unable to|not possible to) (?:be )?determined?\b",
    r"\bnot (?:found|present) in the (?:document|pages|report|text)\b",
)
_NOT_IN_DOCUMENT = [re.compile(p, re.IGNORECASE) for p in NOT_IN_DOCUMENT_PATTERNS]

# The guard is stricter than the phrases above: the sentence must be about the document itself,
# so a true answer such as "The encoder does not include masking" is left alone.
_ABOUT_DOCUMENT = re.compile(
    r"^\W*(?:based on [^,]+,\s*)?(?:(?:the|this|these|provided|given|available|cited|attached)\s+)*"
    r"(?:document|page|pages|report|paper|text|image|images|pdf|excerpt|excerpts|information|context)\b",
    re.IGNORECASE)
_ENDS_WITH_DOCUMENT = re.compile(
    r"\b(?:in|by|on|from|within) (?:the|this|these|any of the) (?:provided |given )?"
    r"(?:document|page|pages|report|paper|text|images?|pdf|excerpts?)\b", re.IGNORECASE)
_NO_INFORMATION = re.compile(r"^\W*(?:there is |there's )?no (?:information|data|mention|details|figures?)\b", re.IGNORECASE)


def says_not_in_document(answer_text: str) -> str | None:
    """Return the phrase if *answer_text* says the document doesn't have the information, else None.

    "The document does not state the GPU memory..." -> "does not state".
    Curly apostrophes count as straight ones. This is the broad, report-only
    version used by the evaluation; ``is_really_not_found`` is the strict one.
    """
    text = answer_text.replace("\u2019", "'")
    for pattern in _NOT_IN_DOCUMENT:
        match = pattern.search(text)
        if match:
            return match.group()
    return None


def is_really_not_found(answer_text: str) -> bool:
    """True if the first sentence of a "found" answer says the document lacks the information."""
    text = answer_text.replace("\u2019", "'").strip()
    first = re.split(r"(?<=[.!?;])\s", text, maxsplit=1)[0]
    if not says_not_in_document(first):
        return False
    return bool(_ABOUT_DOCUMENT.search(first) or _ENDS_WITH_DOCUMENT.search(first) or _NO_INFORMATION.search(first))


# --------------------------------------------------------------------------
# Checking the citations
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CheckedCitation:
    """One citation with its check result and its highlight boxes."""

    page: int
    quote: str
    status: str  # OK, INVENTED, WRONG_ROW, WRONG_PERIOD or BY_EYE
    reason: str | None  # one plain sentence for the user when the status is not OK
    boxes: tuple[Box, ...] = ()  # x0, y0, x1, y1 as shares of the page, 0..1


@dataclass(frozen=True)
class CheckedAnswer:
    """An answer after all checks: what the app shows."""

    found: bool
    answer: str  # "" when not found
    verdict: str  # one of VERDICTS
    citations: tuple[CheckedCitation, ...] = ()
    note: str | None = None  # the model's own words, when the guard turned a "found" answer into not found


def _join(items) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def check_citation(question: str, citation: Citation, pdf_path: Path, answer_text: str = "",
                   version: str = CHECKS_V2) -> CheckedCitation:
    """Check one citation against the text layer of the page it cites."""
    page, quote = citation.page, citation.quote
    result = check_quote(read_page(pdf_path, page), quote)
    location: Location | None = None
    if result.status == "verified":
        location = locate_quote(read_words(pdf_path, page), quote, question)
    # A quote that is only a label doesn't show the answer's number: look for the number beside it.
    values = answer_values(answer_text) if version != CHECKS_V1 and location and not numbers_in(quote) else []
    beside: Location | None = None
    if values:
        beside = locate_quote(read_words(pdf_path, page), " ... ".join([quote, *values]), question)
        if beside is not None and beside.row_ok is not False:
            location = beside
    boxes = location.boxes if location else ()

    def checked(status: str, reason: str | None = None) -> CheckedCitation:
        return CheckedCitation(page, quote, status, reason, boxes)

    if result.status == "not_found":
        return checked(INVENTED, f"This quote is not on page {page}, so the answer may be made up.")
    if result.status == "no_text_layer":
        return checked(BY_EYE, f"Page {page} is a scan, so the quote can't be checked automatically. Look at the page.")
    if result.status == "unclear":
        return checked(BY_EYE, f"The quote may be inside a picture on page {page}, which can't be checked automatically. "
                               "Look at the page.")
    if location is not None:
        if location.row_ok is False:
            return checked(WRONG_ROW, f"The label and the number are in different rows on page {page}.")
        asked = periods_in(question)
        if asked and location.periods and not any_fit(location.periods, asked):
            return checked(WRONG_PERIOD, f"You asked about {_join(asked)}, but this figure is for {_join(location.periods)}.")
        if version != CHECKS_V1:
            label = wrong_label(read_words(pdf_path, page), quote, location.boxes[0], question)
            if label:
                return checked(WRONG_ROW, f'This number is in the row "{label}" on page {page}, which is not what you asked about.')
        if values and location is not beside:
            return checked(BY_EYE, f"The quote doesn't show {values[0]}, and it isn't printed beside it on page {page}. "
                                   "Look at the page.")
    return checked(OK)


def verdict_of(citations) -> str:
    """The answer's verdict from its citations' statuses."""
    statuses = [c.status for c in citations]
    failed = any(s in FAILED for s in statuses)
    if OK in statuses:
        return CONFIRMED if all(s == OK for s in statuses) else PARTLY
    return DOUBTFUL if failed or not statuses else LOOK


def check_answer(question: str, reply: Answer, pdf_path: Path, version: str = CHECKS_V2) -> CheckedAnswer:
    """Run every check on *reply* and return what the app should show."""
    if not reply.found:
        return CheckedAnswer(False, "", NOT_FOUND)
    if is_really_not_found(reply.answer):
        return CheckedAnswer(False, "", NOT_FOUND, note=reply.answer)
    citations = tuple(check_citation(question, c, Path(pdf_path), reply.answer, version) for c in reply.citations)
    return CheckedAnswer(True, reply.answer, verdict_of(citations), citations)


# --------------------------------------------------------------------------
# Asking again when a quote was invented
# --------------------------------------------------------------------------

def retry_note(checked: CheckedAnswer) -> str | None:
    """The note for a second try, or None if no quote was missing from its page.

    Team rule: the note may hold only the model's own quote, the page number and
    the fact that the quote wasn't found there. Never any text from the page.
    """
    missing = [c for c in checked.citations if c.status == INVENTED]
    if not missing:
        return None
    parts = "; ".join(f'"{c.quote}" was not found on page {c.page}' for c in missing)
    return (f"Your previous answer quoted text that could not be found: {parts}. "
            "Look at the pages again and answer from what is really there.")


_RANK = {CONFIRMED: 0, PARTLY: 1, LOOK: 2, NOT_FOUND: 3, DOUBTFUL: 4}


@dataclass
class VerifiedReply:
    """The answer that is kept, and every model reply behind it."""

    checked: CheckedAnswer
    reply: Answer  # the reply `checked` came from
    replies: list[Answer] = field(default_factory=list)
    retried: bool = False


def answer_and_check(
    question: str,
    results: list[SearchResult],
    pdf_path: Path,
    provider: AnswerProvider | None = None,
    retry: bool = False,
    ask: Callable[..., Answer] = answer,
) -> VerifiedReply:
    """Answer, check, and (with ``retry``) ask once more if a quote isn't on its page.

    The second answer is kept only if its verdict is better than the first's;
    otherwise the first one stays, with its warnings.
    """
    first = ask(question, results, provider)
    checked = check_answer(question, first, pdf_path)
    out = VerifiedReply(checked, first, [first])
    note = retry_note(checked) if retry and checked.verdict == DOUBTFUL else None
    if note is None:
        return out
    second = ask(question, results, provider, note)
    rechecked = check_answer(question, second, pdf_path)
    out.replies.append(second)
    out.retried = True
    if _RANK[rechecked.verdict] < _RANK[checked.verdict]:
        out.checked, out.reply = rechecked, second
    return out
