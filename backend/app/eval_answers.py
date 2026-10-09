"""
eval_answers.py
---------------
Answer accuracy on the hand-written questions (First real answer, task 8,
part 2b). Every question goes through the real pipeline, unchanged:

  search() (v4 + MaxSim, top 3) -> answer() (Groq) -> saved to a checkpoint
  checkpoint + questions.json + judgments -> scored -> eval/results/answers_*.{json,md}

Checkpoint (eval/runs/answers_<model>.jsonl, committed): a header line with
the run's settings, then one line per question, appended as soon as its answer
arrives. A rerun skips questions already saved (same id, question text and PDF
hash), so a run stopped by Groq's daily limit continues where it stopped.
Scoring reads only the checkpoint, so ``--rescore`` changes nothing at Groq.

Scoring (rule ANSWER_RULE; the parts of expected_answer in parentheses are
optional context or an equal alternative, the rest is the "core"):
  numbers  every core number must be in the answer. Commas, scale words
           (crore, lakh, Mn, Bn, K...), %, ranges ("1.5-3%") and 10^N notation
           are understood; "FY 2021", "Table 3"... are labels, not numbers.
           A different currency, scale word, unit or time unit makes it wrong.
           Rounded with >= 3 significant digits: correct (flagged). Coarser,
           or more precise than expected, or a missing %: borderline.
  words    (core without numbers) all core words present: correct; some:
           borderline; none: wrong.
  unanswerable  correct if found is false.
Borderline answers wait for a human judgment in eval/answer_judgments.json.

Citations are checked after the answer exists: (a) is the cited page an
expected page, (b) is the quote on the cited page's text layer
(quote_check.py, the only module that reads it). A quote not found on a page
with embedded pictures is "unclear" until a person judges it "seen" (visible in
a picture) or "invented", in the same judgments file. The results are final
only with no pending answer and no unjudged unclear quote.

Run from the repo root:
    python -m backend.app.eval_answers --dry-run          # no Groq: parsed answers, pages, token estimate
    python -m backend.app.eval_answers                    # ask what is missing, score, save
    python -m backend.app.eval_answers --ids infy-08      # only these questions
    python -m backend.app.eval_answers --rescore          # score the saved answers again: 0 API calls
"""

import argparse
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable

from .answer import (
    ANSWER_SCHEMA,
    MAX_COMPLETION_TOKENS,
    MAX_PAGES,
    SYSTEM_PROMPT,
    AnswerError,
    AnswerProvider,
    DailyLimitError,
    DEFAULT_GROQ_TPD,
    ProviderReply,
    answer,
    build_messages,
    estimate_input_tokens,
    get_provider,
    validate_reply,
)
from .ask import REQUIRED_SETTINGS, check_settings
from .config import MissingConfigError, get_int, require
from .doc_store import RENDER_DPI, file_sha256, index_pdf, load_store
from .embed_v4 import stats as jina_stats
from .eval_retrieval import git_info
from .eval_set import DEFAULT_QUESTIONS, EVAL_DIR, PDF_DIRS, QUESTION_TYPES, EvalQuestion, EvalSet, EvalSetError, load_eval_set
from .quote_check import FUZZY_MIN_LEN, FUZZY_MIN_RATIO, QUOTE_RULE, check_quote, read_page
from .ratelimit import ApiError, RetriesExhaustedError
from .search import DEFAULT_CANDIDATES, SearchResult, check_model, search

log = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = EVAL_DIR / "runs"
RESULTS_DIR = EVAL_DIR / "results"
JUDGMENTS_FILE = EVAL_DIR / "answer_judgments.json"

# Files this evaluation writes itself; they never make the git tree "dirty".
EVAL_WRITES = ("eval/runs/", "eval/results/", "eval/answer_judgments.json")

ANSWER_RULE = "answers-v1"
CHECKPOINT_VERSION = 1
JINA_SETTINGS = ("JINA_API_KEY", "JINA_EMBED_URL", "JINA_EMBED_MODEL")
ERROR_BODY_MAX = 4000  # characters of a provider error body kept in the checkpoint
MAX_EXTRA_NUMBERS = 3  # more unrelated numbers than this in an answer makes it borderline
# Groq's daily count for a 3-page call was 6,508 where ours is 6,304 (2026-10-08 429 body).
GROQ_TPD_EXTRA_PER_CALL = 204

# The request settings GroqProvider.generate sends (a test checks they match).
GROQ_REQUEST = {"temperature": 0, "max_completion_tokens": MAX_COMPLETION_TOKENS,
                "reasoning_effort": "none", "response_format": "json_schema (strict)"}

CORRECT, WRONG, BORDERLINE, PENDING = "correct", "wrong", "borderline", "pending"


# --------------------------------------------------------------------------
# Reading numbers and words in answers (pure)
# --------------------------------------------------------------------------

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_SUPERSCRIPT_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+")

SCALES = {
    "crore": 10**7, "crores": 10**7, "cr": 10**7,
    "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
    "k": 10**3, "thousand": 10**3, "thousands": 10**3,
    "mn": 10**6, "million": 10**6, "millions": 10**6,
    "bn": 10**9, "billion": 10**9, "billions": 10**9,
    "tn": 10**12, "trillion": 10**12, "trillions": 10**12,
}
UNITS = {"%": "%", "percent": "%", "per cent": "%", "percentage points": "pp", "pp": "pp", "bps": "bps", "bp": "bps"}
CURRENCIES = {"usd": "USD", "us$": "USD", "$": "USD", "dollar": "USD", "dollars": "USD",
              "inr": "INR", "rs": "INR", "rs.": "INR", "₹": "INR", "rupee": "INR", "rupees": "INR",
              "eur": "EUR", "€": "EUR", "euro": "EUR", "euros": "EUR", "gbp": "GBP", "£": "GBP"}
TIME_UNITS = {"s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
              "min": "min", "mins": "min", "minute": "min", "minutes": "min",
              "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h", "day": "day", "days": "day"}
LABEL_WORDS = ("fy", "cy", "table", "tables", "figure", "fig", "exhibit", "section", "page", "pages",
               "layer", "row", "column", "equation", "eq", "chapter", "appendix")
APPROX_WORDS = ("about", "approximately", "approx", "around", "roughly", "nearly", "~", "≈")
STOPWORDS = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was", "were", "it",
             "its", "by", "with", "from", "as", "that", "this", "about", "approximately", "around", "roughly",
             "word", "step", "value"}

_NUM = r"\d+(?:,\d{2,3})*(?:\.\d+)?"
_START = r"(?<![\w,])(?<!\d\.)"  # not glued to a letter, digit or comma before it ("Q3FY26" is a label)
_NUMBER_RE = re.compile(
    _START + r"(?:(?P<mant>\d+(?:\.\d+)?)\s*(?:x|×|·|⋅|\*|\\times)\s*10\s*(?:\^|\*\*)?\s*(?P<exp>[-−]?\d{1,3})(?!\d)"
    r"|(?P<emant>\d+(?:\.\d+)?)e(?P<eexp>[+-]?\d{1,3})\b"
    r"|(?P<num>" + _NUM + r"))"
)
_UNIT_AFTER = re.compile(r"\s*(%|percentage points\b|per cent\b|percent\b|pp\b|bps\b|bp\b)")
_SCALE_AFTER = re.compile(r"\s*(" + "|".join(sorted(SCALES, key=len, reverse=True)) + r")\b\.?")
_LABEL_BEFORE = re.compile(r"\b(?:" + "|".join(LABEL_WORDS) + r")\.?\s*(?:no\.?\s*)?$")
_RANGE_BETWEEN = re.compile(r"^\s*(?:-|–|—|−|to)\s*$")
_CURRENCY_RE = re.compile(r"(?<![a-z])(us\$|usd|inr|rs\.?|eur|gbp|dollars?|rupees?|euros?)(?![a-z])|[$₹€£]")
_TIME_RE = re.compile(r"(?<=\d)\s*(" + "|".join(sorted(TIME_UNITS, key=len, reverse=True)) + r")\b")
_PAREN = re.compile(r"\(([^)]*)\)")


@dataclass(frozen=True)
class Num:
    """One number read from an answer."""

    text: str  # as written
    value: Decimal  # the number as written (the mantissa for 3.3 x 10^18)
    sig: int  # significant digits
    scale: int | None = None  # from a scale word (crore = 10^7), None if there is none
    exp: int | None = None  # the power of ten in 3.3 x 10^18 or 3.3e18
    unit: str | None = None  # "%", "pp", "bps" or None

    @property
    def full(self) -> Decimal:
        """The value with its scale word and power of ten applied."""
        v = self.value * (self.scale or 1)
        return v.scaleb(self.exp) if self.exp is not None else v


@dataclass
class Parsed:
    """Everything the scorer reads from one piece of text."""

    numbers: list[Num] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)  # e.g. "FY 2021", skipped as numbers
    currencies: set[str] = field(default_factory=set)
    time_units: set[str] = field(default_factory=set)
    words: list[str] = field(default_factory=list)


def _prepare(text: str) -> str:
    """Superscript powers become "^N", then NFKC and lower case."""
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group().translate(_SUPERSCRIPTS), text)
    return unicodedata.normalize("NFKC", text).casefold()


def _sig_digits(digits: str, keep_trailing_zeros: bool) -> int:
    """Significant digits of a number written as *digits* (no commas)."""
    if "." in digits:
        return max(len(digits.replace(".", "").lstrip("0")), 1)
    stripped = digits.lstrip("0")
    if not keep_trailing_zeros:
        stripped = stripped.rstrip("0")
    return max(len(stripped), 1)


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def parse_text(text: str, exact_integers: bool = False) -> Parsed:
    """Read the numbers, labels, currencies, time units and key words in *text*.

    Args:
        text (str): An answer, or the core of an expected answer.
        exact_integers (bool): Count an integer's trailing zeros as significant
            ("1,800" has 4 digits). Used for expected answers that don't say
            "about"; a model's answer may have rounded, so there they don't count.

    Returns:
        Parsed: numbers in order, plus the rest.
    """
    t = _prepare(text)
    out = Parsed()
    out.currencies = {CURRENCIES[m.group()] for m in _CURRENCY_RE.finditer(t)}
    out.time_units = {TIME_UNITS[m.group(1)] for m in _TIME_RE.finditer(t)}
    out.words = [_stem(w) for w in re.findall(r"[^\W_]+", t) if not w.isdigit() and w not in STOPWORDS]

    raw: list[tuple[re.Match, Num | None]] = []
    for m in _NUMBER_RE.finditer(t):
        label = _LABEL_BEFORE.search(t[:m.start()])
        prev_label = bool(raw) and raw[-1][1] is None and _RANGE_BETWEEN.match(t[raw[-1][0].end():m.start()])
        if m.group("num") and (label or prev_label):
            out.labels.append((label.group() if label else "") + m.group())
            raw.append((m, None))
            continue
        if m.group("mant") or m.group("emant"):
            mant = m.group("mant") or m.group("emant")
            exp = int((m.group("exp") or m.group("eexp")).replace("−", "-"))
            num = Num(m.group(), Decimal(mant), _sig_digits(mant, True), exp=exp)
        else:
            digits = m.group("num").replace(",", "")
            num = Num(m.group(), Decimal(digits), _sig_digits(digits, exact_integers))
        rest = t[m.end():]
        unit = _UNIT_AFTER.match(rest)
        scale = None if unit else _SCALE_AFTER.match(rest)
        if scale and num.exp is None:
            num = Num(num.text, num.value, num.sig, scale=SCALES[scale.group(1)])
        if unit:
            num = Num(num.text, num.value, num.sig, num.scale, num.exp, UNITS[unit.group(1)])
        raw.append((m, num))

    # "1.5-3%": the first number of a range takes the second one's unit and scale word.
    nums = [(m, n) for m, n in raw if n is not None]
    for i in range(len(nums) - 1):
        (m1, a), (m2, b) = nums[i], nums[i + 1]
        if (a.unit is None and a.scale is None and a.exp is None and (b.unit or b.scale)
                and _RANGE_BETWEEN.match(t[m1.end():m2.start()])):
            nums[i] = (m1, Num(a.text, a.value, a.sig, b.scale, None, b.unit))
    out.numbers = [n for _, n in nums]
    return out


def split_expected(expected: str) -> tuple[str, list[str]]:
    """Split an expected answer into its core and its parenthesised optional parts."""
    return _PAREN.sub(" ", expected).strip(), [p.strip() for p in _PAREN.findall(expected)]


def is_approximate(text: str) -> bool:
    """True if *text* says its value is approximate ("about", "~"...)."""
    t = _prepare(text)
    return any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t) for w in APPROX_WORDS)


def parse_expected(expected: str) -> tuple[Parsed, Parsed]:
    """Parse an expected answer: (core, optional parts). Integers are exact unless it says "about"."""
    core, extras = split_expected(expected)
    exact = not is_approximate(expected)
    return parse_text(core, exact_integers=exact), parse_text(" ; ".join(extras), exact_integers=exact)


def describe_number(n: Num) -> str:
    """A short description of a parsed number, e.g. "7775 x cr(10^7) INR" or "18.37 %"."""
    parts = [f"{n.value}"]
    if n.exp is not None:
        parts.append(f"x 10^{n.exp}")
    if n.scale is not None:
        parts.append(f"x 10^{round(math.log10(n.scale))}")
    if n.unit:
        parts.append(n.unit)
    return " ".join(parts) + f" [{n.sig} sig]"


def describe_expected(expected: str) -> str:
    """What the scorer reads from an expected answer, in one line (for --dry-run)."""
    if not expected:
        return "unanswerable: correct if found is false"
    core, extras = parse_expected(expected)
    if core.numbers:
        text = "numbers: " + ", ".join(describe_number(n) for n in core.numbers)
    else:
        text = "words: " + " ".join(core.words)
    if core.currencies:
        text += " | currency " + "/".join(sorted(core.currencies))
    if core.time_units:
        text += " | time " + "/".join(sorted(core.time_units))
    if core.labels:
        text += " | labels ignored: " + ", ".join(core.labels)
    if is_approximate(expected):
        text += " | approximate"
    if extras.numbers:
        text += " | optional: " + ", ".join(describe_number(n) for n in extras.numbers)
    return text


# --------------------------------------------------------------------------
# Judging one answer (pure)
# --------------------------------------------------------------------------

# How one expected number matched one answer number, best first.
_KIND_CLASS = {
    "exact": CORRECT, "rounded": CORRECT,
    "more precise": BORDERLINE, "coarse rounding": BORDERLINE, "unit missing": BORDERLINE,
    "unit added": BORDERLINE, "power of ten missing": BORDERLINE,
    "scale conflict": WRONG, "unit conflict": WRONG, "power of ten conflict": WRONG,
}
_KIND_ORDER = list(_KIND_CLASS)
_CLASS_ORDER = [CORRECT, BORDERLINE, WRONG]


def round_sig(x: Decimal, digits: int) -> Decimal:
    """Round *x* to *digits* significant digits (half up)."""
    if x == 0:
        return x
    return x.quantize(Decimal(1).scaleb(x.adjusted() - digits + 1), rounding=ROUND_HALF_UP)


def compare_values(x: Decimal, y: Decimal, sig_x: int, sig_y: int) -> str | None:
    """How answer value *y* matches expected value *x*: "exact", "rounded" (answer
    has >= 3 significant digits), "coarse rounding", "more precise", or None."""
    if x == y:
        return "exact"
    if sig_y < sig_x and round_sig(x, sig_y) == y:
        return "rounded" if sig_y >= 3 else "coarse rounding"
    if sig_x < sig_y and round_sig(y, sig_x) == x:
        return "more precise"
    return None


def match_number(e: Num, a: Num) -> list[str]:
    """Return how answer number *a* matches expected number *e*: a list of kinds, or [] for no match."""
    if e.exp is not None or a.exp is not None:
        kind = compare_values(e.full, a.full, e.sig, a.sig)
        if kind is None:
            if e.exp is not None and a.exp is None and a.scale is None and a.value == e.value:
                kind = "power of ten missing"
            elif e.exp is not None and a.exp is not None and a.value == e.value:
                kind = "power of ten conflict"
    elif e.scale is not None and a.scale is not None:
        kind = compare_values(e.full, a.full, e.sig, a.sig)
        if kind is None and e.scale != a.scale and a.value == e.value:
            kind = "scale conflict"
    else:
        kinds = [k for k in (compare_values(e.value, a.value, e.sig, a.sig),
                             compare_values(e.full, a.full, e.sig, a.sig)) if k]
        kind = min(kinds, key=_KIND_ORDER.index) if kinds else None
    if kind is None:
        return []
    kinds = [kind]
    if e.unit and not a.unit:
        kinds.append("unit missing")
    elif e.unit and a.unit and e.unit != a.unit:
        kinds.append("unit conflict")
    elif a.unit and not e.unit:
        kinds.append("unit added")
    return kinds


def _class_of(kinds: list[str]) -> str:
    return max((_KIND_CLASS[k] for k in kinds), key=_CLASS_ORDER.index) if kinds else WRONG


@dataclass(frozen=True)
class AutoVerdict:
    verdict: str  # correct / wrong / borderline
    reason: str


def judge_answer(expected: str, answer_text: str) -> AutoVerdict:
    """Compare a found answer with the expected answer (rule ANSWER_RULE, see the module docstring)."""
    core, extras = parse_expected(expected)
    got = parse_text(answer_text)

    if core.currencies and got.currencies and not core.currencies & got.currencies:
        return AutoVerdict(WRONG, f"currency conflict ({'/'.join(sorted(core.currencies))} expected, "
                                  f"answer says {'/'.join(sorted(got.currencies))})")
    if core.time_units and got.time_units and not core.time_units & got.time_units:
        return AutoVerdict(WRONG, f"time unit conflict ({'/'.join(sorted(core.time_units))} expected, "
                                  f"answer says {'/'.join(sorted(got.time_units))})")

    if not core.numbers:
        wanted = list(dict.fromkeys(core.words))
        have = set(got.words)
        hits = sum(1 for w in wanted if w in have)
        verdict = CORRECT if hits == len(wanted) else BORDERLINE if hits else WRONG
        return AutoVerdict(verdict, f"words {hits} of {len(wanted)}")

    results = []  # (expected number, class, kinds, answer number)
    for e in core.numbers:
        best = None
        for a in got.numbers:
            kinds = match_number(e, a)
            if not kinds:
                continue
            key = (_CLASS_ORDER.index(_class_of(kinds)), max(_KIND_ORDER.index(k) for k in kinds))
            if best is None or key < best[0]:
                best = (key, kinds, a)
        if best is None:
            results.append((e, WRONG, ["missing"], None))
        else:
            results.append((e, _class_of(best[1]), best[1], best[2]))

    verdict = max((r[1] for r in results), key=_CLASS_ORDER.index)
    if all(r[2] == ["exact"] for r in results):
        reason = "exact"
    else:
        reason = "; ".join(f"{e.text}: {', '.join(kinds)}" + (f" ({a.text})" if a is not None and kinds != ["exact"] else "")
                           for e, _, kinds, a in results)

    known = core.numbers + extras.numbers
    others = [a for a in got.numbers if not any(match_number(e, a) for e in known)]
    if verdict == CORRECT and len(others) > MAX_EXTRA_NUMBERS:
        return AutoVerdict(BORDERLINE, f"{reason}; answer lists {len(others)} other numbers")
    return AutoVerdict(verdict, reason)


# A found answer whose own text says the document lacks the information (report-only warning;
# the real fix is milestone 4's not-found guard). Matched case-insensitively.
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


def says_not_in_document(answer_text: str) -> str | None:
    """Return the phrase if *answer_text* says the document doesn't have the information, else None.

    "The document does not state the GPU memory..." -> "does not state".
    Curly apostrophes count as straight ones.
    """
    text = answer_text.replace("\u2019", "'")
    for pattern in _NOT_IN_DOCUMENT:
        match = pattern.search(text)
        if match:
            return match.group()
    return None


def auto_verdict(expected: str, status: str, found: bool | None, answer_text: str) -> AutoVerdict:
    """The automatic verdict for one saved question (before any human judgment)."""
    if not expected:  # unanswerable
        if status != "answered":
            return AutoVerdict(WRONG, "answer error")
        return AutoVerdict(CORRECT, "said not found") if not found else AutoVerdict(WRONG, "answered an unanswerable question")
    if status != "answered":
        return AutoVerdict(WRONG, "answer error")
    if not found:
        return AutoVerdict(WRONG, "said not found")
    return judge_answer(expected, answer_text)


# --------------------------------------------------------------------------
# Human judgments
# --------------------------------------------------------------------------

class JudgmentsError(ValueError):
    """The judgments file has problems."""


SEEN, INVENTED = "seen", "invented"
QUOTE_VERDICTS = (SEEN, INVENTED)


@dataclass
class Judgments:
    """The team's hand judgments: of borderline answers, and of unclear quotes."""

    answers: dict[str, dict] = field(default_factory=dict)  # question id -> {answer, verdict, note}
    quotes: dict[tuple[str, int, str], dict] = field(default_factory=dict)  # (id, page, quote) -> {verdict, note}


def load_judgments(path: Path) -> Judgments:
    """Read eval/answer_judgments.json. A missing file means no judgments.

    Format::

        {"answers": {"<id>": {"answer": "<exact answer text>", "verdict": "correct" | "wrong", "note": "..."}},
         "quotes":  [{"id": "<id>", "page": 4, "quote": "<exact quote text>", "verdict": "seen" | "invented", "note": "..."}]}

    Both parts are optional. "seen" means the quote is visible in a picture on
    that page; "invented" means it is not on the page at all.

    Raises:
        JudgmentsError: Invalid JSON, an unknown top-level key, a judgment with a
            missing or wrong field, or the same (id, page, quote) judged twice.
    """
    if not path.exists():
        return Judgments()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise JudgmentsError(f"{path.name}: invalid JSON ({e})") from e
    if not isinstance(data, dict) or set(data) - {"answers", "quotes"}:
        raise JudgmentsError(f'{path.name}: expected an object with "answers" and/or "quotes" (see eval/README.md)')
    answers, quotes_in = data.get("answers", {}), data.get("quotes", [])
    if not isinstance(answers, dict) or not isinstance(quotes_in, list):
        raise JudgmentsError(f'{path.name}: "answers" must be an object keyed by question id, "quotes" a list')

    problems = []
    for qid, j in answers.items():
        if not (isinstance(j, dict) and isinstance(j.get("answer"), str) and j.get("verdict") in (CORRECT, WRONG)):
            problems.append(f'answers.{qid}: needs "answer" (the exact answer text judged) and "verdict" ("correct" or "wrong")')
    quotes: dict[tuple[str, int, str], dict] = {}
    for i, j in enumerate(quotes_in, start=1):
        ok = (isinstance(j, dict) and isinstance(j.get("id"), str) and isinstance(j.get("quote"), str)
              and isinstance(j.get("page"), int) and not isinstance(j.get("page"), bool)
              and j.get("verdict") in QUOTE_VERDICTS)
        if not ok:
            problems.append(f'quotes[{i}]: needs "id", "page" (whole number), "quote" (the exact quote text) '
                            f'and "verdict" ("seen" or "invented")')
            continue
        key = (j["id"], j["page"], j["quote"])
        if key in quotes:
            problems.append(f"quotes[{i}]: {j['id']} page {j['page']} {j['quote']!r} is judged twice")
        quotes[key] = j
    if problems:
        raise JudgmentsError(f"{path.name}: " + "; ".join(problems))
    return Judgments(answers, quotes)


# --------------------------------------------------------------------------
# Checkpoint
# --------------------------------------------------------------------------

class CheckpointError(RuntimeError):
    """The checkpoint can't be used for this run (other settings, or unreadable)."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_config(model: str, embed_model: str) -> dict:
    """The settings that must stay the same for every answer in one checkpoint."""
    return {
        "provider": "groq",
        "model": model,
        "embed_model": embed_model,
        "render_dpi": RENDER_DPI,
        "top_k": MAX_PAGES,
        "candidates": DEFAULT_CANDIDATES,
        "rerank": True,
        **GROQ_REQUEST,
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "schema_sha256": _sha256_text(json.dumps(ANSWER_SCHEMA, sort_keys=True)),
    }


def default_checkpoint(model: str) -> Path:
    """eval/runs/answers_<model>.jsonl, with the model name made file-safe."""
    return RUNS_DIR / f"answers_{re.sub(r'[^A-Za-z0-9.]+', '-', model).strip('-')}.jsonl"


def read_checkpoint(path: Path) -> tuple[dict | None, dict[str, dict], int]:
    """Read a checkpoint: (header, records by question id with the last line winning, bad lines skipped).

    A line that isn't valid JSON (a run killed mid-write) is skipped with a warning.
    """
    if not path.exists():
        return None, {}, 0
    header, records, bad = None, {}, 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            log.warning("Checkpoint %s line %d is not valid JSON (an interrupted write?); skipped.", path.name, number)
            bad += 1
            continue
        if item.get("kind") == "header":
            header = item
        elif item.get("kind") == "answer":
            records[item["id"]] = item
    return header, records, bad


def _append_line(path: Path, item: dict) -> None:
    """Append one JSON line and force it to disk, starting a new line if the file ends mid-line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            prefix = "" if f.read(1) == b"\n" else "\n"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(prefix + json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def open_checkpoint(path: Path, config: dict) -> dict[str, dict]:
    """Start a checkpoint with a header line, or check an existing one has the same settings.

    Returns:
        dict: The saved records by question id.

    Raises:
        CheckpointError: If the existing header's settings differ from *config*.
    """
    header, records, _ = read_checkpoint(path)
    if header is None:
        if records:
            raise CheckpointError(f"{path} has answers but no header line; use another --checkpoint.")
        _append_line(path, {"kind": "header", "version": CHECKPOINT_VERSION, "config": config,
                            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "git": git_info(EVAL_WRITES)})
        return {}
    if header.get("config") != config:
        old = header.get("config") or {}
        diff = sorted(k for k in set(old) | set(config) if old.get(k) != config.get(k))
        raise CheckpointError(
            f"{path.name} was made with other settings ({', '.join(f'{k}: {old.get(k)!r} -> {config.get(k)!r}' for k in diff)}). "
            "One checkpoint holds one model and one set of settings; pass another --checkpoint to start a new one.")
    return records


def record_is_current(record: dict, question: EvalQuestion, pdf_sha256: str) -> bool:
    """True if a saved record answers this exact question (same text and PDF file)."""
    return (record.get("question") == question.question and record.get("pdf") == question.pdf
            and record.get("pdf_sha256") == pdf_sha256)


# --------------------------------------------------------------------------
# Asking (Groq calls)
# --------------------------------------------------------------------------

class RecordingProvider(AnswerProvider):
    """Wraps the real provider (same pacer) and keeps every raw reply, so the
    checkpoint has each attempt, not just the checked final answer."""

    def __init__(self, inner: AnswerProvider) -> None:
        self.inner = inner
        self.name = inner.name
        self.replies: list[tuple[ProviderReply, int]] = []  # (reply, our counted input tokens)

    @property
    def model(self) -> str:
        return self.inner.model

    def generate(self, question: str, pages: list[tuple[int, Path]], retry_note: str | None = None) -> ProviderReply:
        counted = estimate_input_tokens(build_messages(question, pages, retry_note))
        reply = self.inner.generate(question, pages, retry_note)
        self.replies.append((reply, counted))
        return reply


def failed_generation(error_body: str | None) -> tuple[bool, str | None]:
    """Return (present, text) for Groq's ``failed_generation`` in an error body.

    Only reported when the body really has the field (under "error" or at the
    top level); nothing is assumed about its shape.
    """
    if not error_body:
        return False, None
    try:
        body = json.loads(error_body)
    except json.JSONDecodeError:
        return False, None
    for place in (body.get("error") if isinstance(body, dict) else None, body):
        if isinstance(place, dict) and "failed_generation" in place:
            value = place["failed_generation"]
            return True, value if isinstance(value, str) else json.dumps(value)
    return False, None


def attempt_entry(reply: ProviderReply, counted: int, pages_sent: list[int]) -> dict:
    """One attempt as saved in the checkpoint: the raw reply, its problems and its cost."""
    if reply.rejected:
        problems = [reply.rejected]
        obj = None
    else:
        obj, problems = validate_reply(reply.content, pages_sent)
        if reply.finish_reason == "length":
            problems = problems + [f"the reply was cut off at {MAX_COMPLETION_TOKENS} tokens"]
    present, generation = failed_generation(reply.error_body)
    return {
        "content": reply.content,
        "finish_reason": reply.finish_reason,
        "usage": asdict(reply.usage),
        "counted_input_tokens": counted,
        "wait_seconds": round(reply.wait_seconds, 1),
        "rejected": reply.rejected,
        "problems": problems,
        "found_false_with_citations": bool(isinstance(obj, dict) and obj.get("found") is False and obj.get("citations")),
        "error_body": reply.error_body[:ERROR_BODY_MAX] if reply.error_body else None,
        "failed_generation_present": present,
        "failed_generation": generation,
    }


def ask_question(question: EvalQuestion, pdf_sha256: str, doc_id: str,
                 search_fn: Callable[[EvalQuestion], list[SearchResult]], recorder: RecordingProvider) -> dict:
    """Search and answer one question; return its checkpoint record.

    An answer that stayed invalid after its retry (``AnswerError``) is a final
    outcome and is recorded. ``DailyLimitError`` and network / API errors are
    not caught: the caller decides.
    """
    results = search_fn(question)
    pages_sent = [r.page for r in results[:MAX_PAGES]]
    recorder.replies = []
    t0 = time.monotonic()
    status, error, final = "answered", None, None
    try:
        final = answer(question.question, results, recorder)
    except AnswerError as e:
        status, error = "answer_error", str(e)
    attempts = [attempt_entry(r, counted, pages_sent) for r, counted in recorder.replies]
    usage = {k: sum(a["usage"][k] for a in attempts) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return {
        "kind": "answer",
        "id": question.id,
        "pdf": question.pdf,
        "pdf_sha256": pdf_sha256,
        "doc_id": doc_id,
        "question": question.question,
        "asked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(EVAL_WRITES),
        "search": [{"page": r.page, "faiss_score": round(r.faiss_score, 6), "faiss_rank": r.faiss_rank,
                    "maxsim": round(r.maxsim, 6), "maxsim_per_token": round(r.maxsim_per_token, 6)}
                   for r in results[:MAX_PAGES]],
        "pages_sent": pages_sent,
        "status": status,
        "error": error,
        "answer": None if final is None else {
            "found": final.found,
            "answer": final.answer,
            "citations": [{"page": c.page, "quote": c.quote} for c in final.citations],
            "attempts": final.attempts,
            "provider": final.provider,
            "model": final.model,
        },
        "attempts": len(attempts),
        "usage": usage,
        "counted_input_tokens": sum(a["counted_input_tokens"] for a in attempts),
        "seconds": round(final.seconds if final else time.monotonic() - t0, 1),
        "wait_seconds": round(final.wait_seconds if final else sum(a["wait_seconds"] for a in attempts), 1),
        "attempt_log": attempts,
    }


@dataclass
class RunReport:
    asked: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # not saved; retried on the next run
    stopped: str | None = None  # why the run stopped early (daily limit, rejected key)


def run_answers(eval_set: EvalSet, selected: list[EvalQuestion], checkpoint: Path, config: dict,
                doc_ids: dict[str, str], search_fn: Callable[[EvalQuestion], list[SearchResult]],
                provider: AnswerProvider) -> RunReport:
    """Ask every selected question that has no current saved answer, appending each record at once.

    Stops cleanly on ``DailyLimitError`` or a rejected API key (401/403). Other
    API or network failures are reported and left for the next run.

    Raises:
        CheckpointError: If the checkpoint was made with other settings.
    """
    records = open_checkpoint(checkpoint, config)
    recorder = RecordingProvider(provider)
    report = RunReport()
    todo = [q for q in selected
            if not (q.id in records and record_is_current(records[q.id], q, eval_set.pdfs[q.pdf].sha256))]
    report.reused = [q.id for q in selected if q not in todo]
    for number, q in enumerate(todo, start=1):
        log.info("[%d/%d] %s: %s", number, len(todo), q.id, q.question)
        try:
            record = ask_question(q, eval_set.pdfs[q.pdf].sha256, doc_ids[q.pdf], search_fn, recorder)
        except DailyLimitError as e:
            report.stopped = f"daily limit: {e}"
            break
        except ApiError as e:
            if e.status in (401, 403):
                report.stopped = f"API key rejected: {e}"
                break
            report.failed.append((q.id, str(e)[:300]))
            continue
        except RetriesExhaustedError as e:
            report.failed.append((q.id, str(e)))
            continue
        _append_line(checkpoint, record)
        report.asked.append(q.id)
        a = record["answer"] or {}
        log.info("    saved: %s, found %s, %r (attempts %d, %.0fs)", record["status"], a.get("found"),
                 (a.get("answer") or "")[:80], record["attempts"], record["seconds"])
    return report


def estimate_budget(items: list[tuple[str, list[tuple[int, Path]]]]) -> dict:
    """Groq token estimate for asking these (question, pages) once each, before any call."""
    counted = [estimate_input_tokens(build_messages(q, pages)) for q, pages in items]
    per_call = statistics.fmean(counted) if counted else 0.0
    return {
        "questions": len(items),
        "counted_input": sum(counted),
        "pacer_reserved": sum(counted) + len(items) * MAX_COMPLETION_TOKENS,
        "groq_daily_count": sum(counted) + len(items) * GROQ_TPD_EXTRA_PER_CALL,
        "per_retry": round(per_call + GROQ_TPD_EXTRA_PER_CALL),
        "daily_limit": get_int("GROQ_TPD_LIMIT", DEFAULT_GROQ_TPD),
    }


def format_budget(b: dict) -> str:
    limit = b["daily_limit"]
    lines = [f"Groq budget for {b['questions']} question(s), 3 page images each:",
             f"  our count of input tokens   {b['counted_input']:>9,}",
             f"  pacer reservation (+{MAX_COMPLETION_TOKENS} completion cap each) {b['pacer_reserved']:>9,}",
             f"  Groq's daily count, about   {b['groq_daily_count']:>9,}  ({100 * b['groq_daily_count'] / limit:.0f}% of {limit:,} per rolling 24 h)",
             f"  each retry adds about       {b['per_retry']:>9,}"]
    for retries in (2, 4):
        total = b["groq_daily_count"] + retries * b["per_retry"]
        lines.append(f"  with {retries} retries               {total:>9,}  ({100 * total / limit:.0f}%)")
    lines.append("  Check console.groq.com -> Usage for what this key already used in the last 24 h.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Scoring (no API calls)
# --------------------------------------------------------------------------

def expected_position(pages_sent: list[int], expected_pages) -> int | None:
    """1-based position of the first expected page among the pages sent, or None if none was sent."""
    expected = set(expected_pages)
    return next((i for i, p in enumerate(pages_sent, start=1) if p in expected), None)


def _retry_reason(problem: str) -> str:
    if "JSON schema" in problem:
        return "json_validate_failed"
    if "cut off" in problem:
        return "cut off"
    if "found is false but there are citations" in problem:
        return "found false with citations"
    return problem


def quote_outcome(auto_status: str, judgment: dict | None) -> tuple[str, str]:
    """The final status of one quote and where it came from.

    Returns:
        tuple: (status, source). Status is "verified", "seen", "invented",
            "unclear" (on a page with pictures, not judged yet) or
            "no_text_layer"; source is "text layer", "judged" or "auto".
            A judgment only counts for an unclear quote.
    """
    if auto_status == "verified":
        return "verified", "text layer"
    if auto_status == "not_found":
        return INVENTED, "auto"
    if auto_status == "unclear":
        return (judgment["verdict"], "judged") if judgment else ("unclear", "auto")
    return auto_status, "auto"


def score_record(q: EvalQuestion, pdf_path: Path, record: dict, judgments: Judgments,
                 page_reader: Callable[[Path, int], object] = read_page) -> dict:
    """Score one saved answer: verdict (with any human judgment), citation pages and quotes."""
    a = record.get("answer") or {}
    found, answer_text = a.get("found"), a.get("answer") or ""
    auto = auto_verdict(q.expected_answer, record["status"], found, answer_text)

    judgment = judgments.answers.get(q.id)
    stale = judgment is not None and judgment["answer"].strip() != answer_text.strip()
    if judgment is not None and not stale:
        verdict, source = judgment["verdict"], "judged"
    else:
        verdict, source = (PENDING if auto.verdict == BORDERLINE else auto.verdict), "auto"

    citations = []
    for c in a.get("citations", []):
        check = check_quote(page_reader(pdf_path, c["page"]), c["quote"])
        quote_judgment = judgments.quotes.get((q.id, c["page"], c["quote"]))
        quote_final, quote_source = quote_outcome(check.status, quote_judgment)
        citations.append({
            "page": c["page"], "quote": c["quote"],
            "page_expected": c["page"] in q.expected_pages,
            "quote_auto": check.status, "match": check.match, "similarity": check.similarity,
            "missing_numbers": list(check.missing_numbers), "changed_tokens": list(check.changed_tokens),
            "page_has_pictures": check.page_has_pictures,
            "page_picture_count": check.page_picture_count, "page_picture_cover": check.page_picture_cover,
            "quote_judgment": quote_judgment["verdict"] if quote_judgment else None,
            "quote_judgment_unused": quote_judgment is not None and check.status != "unclear",
            "quote_status": quote_final, "quote_source": quote_source,
            "invented": quote_final == INVENTED,
        })

    log_ = record.get("attempt_log", [])
    retry_reasons = [_retry_reason(p) for att in log_[:-1] for p in att["problems"]] if len(log_) > 1 else []
    if record["status"] != "answered" and log_:
        retry_reasons += [_retry_reason(p) for p in log_[-1]["problems"]]
    return {
        "id": q.id, "pdf": q.pdf, "type": q.type, "question": q.question,
        "expected_pages": list(q.expected_pages), "expected_answer": q.expected_answer,
        "pages_sent": record["pages_sent"],
        "expected_position": expected_position(record["pages_sent"], q.expected_pages) if q.expected_pages else None,
        "status": record["status"], "found": found, "answer": answer_text,
        "answer_says_not_found": says_not_in_document(answer_text) if found else None,
        "auto": {"verdict": auto.verdict, "reason": auto.reason},
        "judgment": judgment, "judgment_stale": stale,
        "verdict": verdict, "verdict_source": source,
        "judgment_overrides_auto": source == "judged" and auto.verdict != BORDERLINE and auto.verdict != verdict,
        "citations": citations,
        "supported_correct": verdict == CORRECT and bool(q.expected_pages)
        and any(c["page_expected"] and c["quote_status"] in ("verified", SEEN) for c in citations),
        "attempts": record["attempts"],
        "retry_reasons": retry_reasons,
        "found_false_with_citations_attempts": sum(1 for att in log_ if att["found_false_with_citations"]),
        "json_validate_failed": sum(1 for att in log_ if att["rejected"]),
        "failed_generation_present": sum(1 for att in log_ if att["failed_generation_present"]),
        "usage": record["usage"], "counted_input_tokens": record["counted_input_tokens"],
        "seconds": record["seconds"], "wait_seconds": record["wait_seconds"],
        "git": record.get("git"), "asked_utc": record.get("asked_utc"),
    }


def accuracy(rows: list[dict]) -> dict:
    """Counts and accuracy of scored rows; with pending rows, accuracy is a range (all wrong .. all correct)."""
    n = len(rows)
    correct = sum(r["verdict"] == CORRECT for r in rows)
    wrong = sum(r["verdict"] == WRONG for r in rows)
    pending = sum(r["verdict"] == PENDING for r in rows)
    return {"n": n, "correct": correct, "wrong": wrong, "pending": pending,
            "accuracy_low": correct / n if n else None, "accuracy_high": (correct + pending) / n if n else None}


def _groups(rows: list[dict], key: str, order: list[str]) -> dict:
    names = [g for g in order if any(r[key] == g for r in rows)]
    names += sorted({r[key] for r in rows} - set(names))
    return {g: accuracy([r for r in rows if r[key] == g]) for g in names}


def summarize_scores(rows: list[dict], pdf_order: list[str]) -> dict:
    """Every summary number of the results (see the module docstring)."""
    answerable = [r for r in rows if r["expected_pages"]]
    citations = [c for r in rows for c in r["citations"]]
    answerable_citations = [c for r in answerable for c in r["citations"]]
    checkable = [c for c in citations if c["quote_status"] != "no_text_layer"]
    decided = [c for c in checkable if c["quote_status"] != "unclear"]

    def count(status: str, source: str | None = None) -> int:
        return sum(c["quote_status"] == status and (source is None or c["quote_source"] == source) for c in citations)

    positions = {}
    for label, pos in (("1st", 1), ("2nd", 2), ("3rd", 3), ("not sent", None)):
        group = [r for r in answerable if r["expected_position"] == pos]
        if group:
            positions[label] = accuracy(group)
    usage = {k: sum(r["usage"][k] for r in rows) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    reasons = Counter(reason for r in rows for reason in r["retry_reasons"])
    return {
        "overall": accuracy(rows),
        "answerable": accuracy(answerable),
        "unanswerable": accuracy([r for r in rows if not r["expected_pages"]]),
        "by_type": _groups(rows, "type", list(QUESTION_TYPES)),
        "by_pdf": _groups(rows, "pdf", pdf_order),
        "by_expected_position": positions,
        "supported_correct": sum(r["supported_correct"] for r in answerable),
        "found_but_says_not_found": [r["id"] for r in rows if r["answer_says_not_found"]],
        "citations": {
            "total": len(citations),
            "answerable_total": len(answerable_citations),
            "on_expected_page": sum(c["page_expected"] for c in answerable_citations),
            "cited_page_accuracy": (sum(c["page_expected"] for c in answerable_citations) / len(answerable_citations)
                                    if answerable_citations else None),
            "verified_text_layer": count("verified"),
            "verified_exact": sum(c["match"] == "exact" for c in citations),
            "verified_fuzzy": sum(c["match"] == "fuzzy" for c in citations),
            "seen_by_eye": count(SEEN),
            "invented": count(INVENTED),
            "invented_auto": count(INVENTED, "auto"),
            "invented_judged": count(INVENTED, "judged"),
            "unclear_unjudged": count("unclear"),
            "unclear_total": sum(c["quote_auto"] == "unclear" for c in citations),
            "no_text_layer": count("no_text_layer"),
            # verified by the text layer, out of every quote on a page with a text layer
            "quote_verified_rate": count("verified") / len(checkable) if checkable else None,
            # verified or seen, out of the quotes already decided (unjudged unclear ones left out)
            "quote_supported_rate": (sum(c["quote_status"] in ("verified", SEEN) for c in decided) / len(decided)
                                     if decided else None),
        },
        "retries": {
            "questions_retried": sum(r["attempts"] > 1 for r in rows),
            "calls": sum(r["attempts"] for r in rows),
            "reasons": dict(reasons),
            "answer_errors": sum(r["status"] != "answered" for r in rows),
            "json_validate_failed": sum(r["json_validate_failed"] for r in rows),
            "failed_generation_present": sum(r["failed_generation_present"] for r in rows),
            "found_false_with_citations_attempts": sum(r["found_false_with_citations_attempts"] for r in rows),
        },
        "groq_usage": {**usage, "counted_input_tokens": sum(r["counted_input_tokens"] for r in rows)},
        "seconds": round(sum(r["seconds"] for r in rows), 1),
        "wait_seconds": round(sum(r["wait_seconds"] for r in rows), 1),
    }


def score_run(eval_set: EvalSet, selected: list[EvalQuestion], checkpoint: Path, judgments_path: Path,
              questions_path: Path, page_reader: Callable[[Path, int], object] = read_page) -> dict:
    """Score the saved answers of the selected questions; no API calls.

    Returns:
        dict: the full result. ``final`` is True only when every selected
            question has a current saved answer, no answer is pending and no
            unclear quote is unjudged.

    Raises:
        CheckpointError: If the checkpoint doesn't exist.
        JudgmentsError: If the judgments file is invalid.
    """
    header, records, bad_lines = read_checkpoint(checkpoint)
    if header is None:
        raise CheckpointError(f"No checkpoint at {checkpoint}; run without --rescore first.")
    judgments = load_judgments(judgments_path)
    rows, missing = [], []
    for q in selected:
        pdf = eval_set.pdfs[q.pdf]
        record = records.get(q.id)
        if record is None or not record_is_current(record, q, pdf.sha256):
            missing.append(q.id)
            continue
        rows.append(score_record(q, pdf.path, record, judgments, page_reader))
    pending = [r["id"] for r in rows if r["verdict"] == PENDING]
    unclear = [{"id": r["id"], "page": c["page"], "quote": c["quote"]}
               for r in rows for c in r["citations"] if c["quote_status"] == "unclear"]
    all_ids = {q.id for q in eval_set.questions}
    scored_ids = {r["id"] for r in rows}
    cited = {(r["id"], c["page"], c["quote"]) for r in rows for c in r["citations"]}
    # A quote judgment is stale when its question was scored but no citation has that exact page and quote.
    stale_quotes = [{"id": i, "page": p, "quote": t} for (i, p, t) in judgments.quotes
                    if i in scored_ids and (i, p, t) not in cited]
    answer_git = [{"commit": c, "dirty_paths": list(p)} for c, p in
                  dict.fromkeys((r["git"]["commit"], tuple(r["git"]["dirty_paths"] or ())) for r in rows if r["git"])]
    return {
        "kind": "answers",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "final": not missing and not pending and not unclear,
        "missing": missing,
        "pending": pending,
        "unclear_quotes": unclear,
        "git": git_info(EVAL_WRITES),
        "git_ignored_paths": list(EVAL_WRITES),
        "answer_git": answer_git,
        "questions_file": _rel(questions_path),
        "questions_sha256": file_sha256(questions_path),
        "checkpoint": {"path": _rel(checkpoint), "sha256": file_sha256(checkpoint), "bad_lines": bad_lines,
                       "created_utc": header.get("created_utc"), "config": header.get("config")},
        "judgments": {"path": _rel(judgments_path),
                      "sha256": file_sha256(judgments_path) if judgments_path.exists() else None,
                      "count": len(judgments.answers),
                      "applied": [r["id"] for r in rows if r["verdict_source"] == "judged"],
                      "stale": [r["id"] for r in rows if r["judgment_stale"]],
                      "overrides": [r["id"] for r in rows if r["judgment_overrides_auto"]],
                      "quote_count": len(judgments.quotes),
                      "quotes_applied": [{"id": r["id"], "page": c["page"], "quote": c["quote"]}
                                         for r in rows for c in r["citations"] if c["quote_source"] == "judged"],
                      "quotes_stale": stale_quotes,
                      "quotes_unused": [{"id": r["id"], "page": c["page"], "quote": c["quote"]}
                                        for r in rows for c in r["citations"] if c["quote_judgment_unused"]],
                      "unknown_ids": sorted((set(judgments.answers) | {k[0] for k in judgments.quotes}) - all_ids)},
        "scoring": {"answer_rule": ANSWER_RULE, "quote_rule": quote_rule()},
        "counts": {"selected": len(selected), "scored": len(rows), "all_questions": len(eval_set.questions)},
        "summary": summarize_scores(rows, list(eval_set.pdfs)),
        "questions": rows,
    }


def quote_rule() -> dict:
    """The quote-check settings, as recorded in the results file."""
    return {"version": QUOTE_RULE, "fuzzy_min_len": FUZZY_MIN_LEN, "fuzzy_min_ratio": FUZZY_MIN_RATIO,
            "numbers": "every quote number must be on the page as a whole number (exact and fuzzy)",
            "protected_tokens": "numbers and code words (2+ capitals, or letters and digits mixed) must sit inside "
                                "one equal block of the alignment, unglued, where the quote matched (exact and fuzzy)",
            "pictures": "a not-found quote on a page with any embedded picture is unclear until judged by eye"}


def _rel(path: Path) -> str:
    p = Path(path).resolve()
    return p.relative_to(_REPO).as_posix() if p.is_relative_to(_REPO) else str(path)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def _acc(group: dict) -> str:
    n = group["n"]
    if not n:
        return "–"
    low, high = group["accuracy_low"], group["accuracy_high"]
    if group["pending"]:
        return f"{100 * low:.0f}–{100 * high:.0f}% ({group['correct']}–{group['correct'] + group['pending']}/{n})"
    return f"{100 * low:.0f}% ({group['correct']}/{n})"


def _acc_table(groups: dict, label: str) -> list[str]:
    lines = [f"| {label} | n | correct | wrong | pending | accuracy |", "|---|---|---|---|---|---|"]
    for name, g in groups.items():
        lines.append(f"| {name} | {g['n']} | {g['correct']} | {g['wrong']} | {g['pending']} | {_acc(g)} |")
    return lines


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _pictures_text(c: dict) -> str:
    return f"{c['page_picture_count']} picture(s), {100 * c['page_picture_cover']:.1f}% of the page"


def _quote_label(c: dict) -> str:
    status = c["quote_status"]
    if status == "verified":
        return "verified (exact)" if c["match"] == "exact" else f"verified (fuzzy {c['similarity']:.2f})"
    if status == "no_text_layer":
        return "no text layer"
    if status == SEEN:
        return "seen by eye (judged)"
    if status == "unclear":
        return f"unclear (page has pictures: {_pictures_text(c)})"
    missing = f", missing numbers {', '.join(c['missing_numbers'])}" if c["missing_numbers"] else ""
    changed = [t for t in c.get("changed_tokens", []) if t not in c["missing_numbers"]]
    if changed:
        missing += f", {', '.join(changed)} differs where the quote matched"
    return ("**invented (judged)**" if c["quote_source"] == "judged" else "**invented**") + missing


def to_markdown(result: dict) -> str:
    """Return the results as Markdown (the .md file and the printed report)."""
    s = result["summary"]
    cfg = result["checkpoint"]["config"] or {}
    git = result["git"]
    cit = s["citations"]
    ret = s["retries"]
    usage = s["groq_usage"]
    if result["final"]:
        status = "**final**"
    else:
        parts = [f"{len(result['pending'])} pending answer(s)", f"{len(result['unclear_quotes'])} unjudged unclear quote(s)"]
        if result["missing"]:
            parts.append(f"{len(result['missing'])} question(s) without a saved answer")
        status = "**not final: " + ", ".join(parts) + "**"
    j = result["judgments"]
    answer_commits = ", ".join(f"`{g['commit']}`" + (f" (uncommitted: {', '.join(g['dirty_paths'])})" if g["dirty_paths"] else "")
                               for g in result["answer_git"]) or "–"
    out = [
        f"# Answer accuracy, {result['created_utc']}",
        "",
        f"- Status: {status}. {result['counts']['scored']} of {result['counts']['selected']} selected questions scored "
        f"({result['counts']['all_questions']} in the file).",
        f"- Answers made with commit(s) {answer_commits}; scored with `{git['commit']}`"
        + (f" (uncommitted: {', '.join(git['dirty_paths'])})" if git["dirty"] else "")
        + f". Files the evaluation writes ({', '.join(result['git_ignored_paths'])}) don't count as uncommitted.",
        f"- Model `{cfg.get('model')}` ({cfg.get('provider')}), temperature {cfg.get('temperature')}, "
        f"reasoning `{cfg.get('reasoning_effort')}`, max {cfg.get('max_completion_tokens')} completion tokens; "
        f"pages: v4 (`{cfg.get('embed_model')}`) + MaxSim, FAISS top {cfg.get('candidates')}, top {cfg.get('top_k')} sent, "
        f"{cfg.get('render_dpi')} DPI.",
        f"- Questions `{result['questions_file']}` (sha256 `{result['questions_sha256'][:12]}…`); checkpoint "
        f"`{result['checkpoint']['path']}`; judgments `{j['path']}` "
        f"({j['count']} answer(s), {len(j['applied'])} applied; {j['quote_count']} quote(s), "
        f"{len(j['quotes_applied'])} applied).",
        f"- Scoring rules `{result['scoring']['answer_rule']}` and `{result['scoring']['quote_rule'].get('version', 'quotes-v1')}`. "
        "Quotes: numbers must be whole numbers on the page, and numbers and code words must match unchanged and "
        "unglued where the quote matched; "
        f"fuzzy needs ≥ {result['scoring']['quote_rule']['fuzzy_min_len']} characters and similarity ≥ "
        f"{result['scoring']['quote_rule']['fuzzy_min_ratio']}; a quote not found on a page with any embedded "
        "picture is unclear until judged by eye.",
        "",
        "## Answer accuracy", "",
        *_acc_table({"all": s["overall"], "answerable": s["answerable"], "unanswerable": s["unanswerable"]}, "group"), "",
        "### Per question type", "", *_acc_table(s["by_type"], "type"), "",
        "### Per PDF", "", *_acc_table(s["by_pdf"], "PDF"), "",
        "### By position of the first expected page among the pages sent (answerable)", "",
        *_acc_table(s["by_expected_position"], "position"), "",
        f"Supported correct (correct, with a quote on an expected page verified by the text layer or seen by eye): "
        f"{s['supported_correct']} of {s['answerable']['n']} answerable.", "",
        "## Verdicts", "",
        "| id | type | expected | answer | verdict | reason |", "|---|---|---|---|---|---|",
    ]
    for r in result["questions"]:
        answer_cell = "*(not found)*" if r["status"] == "answered" and not r["found"] else (
            "*(answer error)*" if r["status"] != "answered" else _short(r["answer"], 60))
        verdict = r["verdict"] + (" (judged)" if r["verdict_source"] == "judged" else "")
        out.append(f"| {r['id']} | {r['type']} | {_short(r['expected_answer'] or '–', 40)} | {answer_cell} | "
                   f"{verdict} | {_short(r['auto']['reason'], 60)} |")

    out += ["", "## Citations", "",
            f"- Cited-page accuracy (answerable questions): "
            + (f"{cit['on_expected_page']}/{cit['answerable_total']} ({100 * cit['cited_page_accuracy']:.0f}%)"
               if cit["answerable_total"] else "–"),
            f"- Quotes ({cit['total']}): verified by text layer {cit['verified_text_layer']} "
            f"({cit['verified_exact']} exact, {cit['verified_fuzzy']} fuzzy); seen by eye {cit['seen_by_eye']}; "
            f"**invented {cit['invented']}** ({cit['invented_auto']} automatic, {cit['invented_judged']} judged); "
            f"unclear, not judged yet {cit['unclear_unjudged']}; no text layer {cit['no_text_layer']}.",
            "- Verified by text layer: " + (f"{100 * cit['quote_verified_rate']:.0f}%" if cit["quote_verified_rate"] is not None
                                           else "–")
            + " of quotes on pages with a text layer. Verified or seen: "
            + (f"{100 * cit['quote_supported_rate']:.0f}%" if cit["quote_supported_rate"] is not None else "–")
            + " of the quotes already decided.",
            "", "| id | page | expected page? | quote | quote check |", "|---|---|---|---|---|"]
    for r in result["questions"]:
        for c in r["citations"]:
            out.append(f"| {r['id']} | {c['page']} | {'yes' if c['page_expected'] else 'no'} | {_short(c['quote'], 50)} | "
                       f"{_quote_label(c)} |")

    unclear_rows = [(r, c) for r in result["questions"] for c in r["citations"] if c["quote_auto"] == "unclear"]
    if unclear_rows:
        out += ["", "## Unclear quotes (page has pictures)", "",
                "Not found on the text layer, but the page has embedded pictures, so the quote may be inside one. "
                "Judge each by looking at the page.", "",
                "| id | page | quote | pictures | coverage | judgment |", "|---|---|---|---|---|---|"]
        for r, c in unclear_rows:
            out.append(f"| {r['id']} | {c['page']} | {_short(c['quote'], 60)} | {c['page_picture_count']} | "
                       f"{100 * c['page_picture_cover']:.1f}% | {c['quote_judgment'] or '**not judged**'} |")

    flagged = [r for r in result["questions"] if r["answer_says_not_found"]]
    if flagged:
        out += ["", "## Found answers that say the information is missing", "",
                "Warning only, verdicts unchanged: `found` is true, but the answer text says the document "
                "doesn't have the information (milestone 4's not-found guard should catch these).", "",
                "| id | verdict | phrase | answer |", "|---|---|---|---|"]
        for r in flagged:
            out.append(f"| {r['id']} | {r['verdict']} | {r['answer_says_not_found']} | {_short(r['answer'], 80)} |")

    out += ["", "## Pages sent", "", "| id | pages sent | expected | position |", "|---|---|---|---|"]
    for r in result["questions"]:
        pos = "–" if not r["expected_pages"] else (r["expected_position"] or "not sent")
        out.append(f"| {r['id']} | {', '.join(map(str, r['pages_sent']))} | "
                   f"{', '.join(map(str, r['expected_pages'])) or '–'} | {pos} |")

    out += ["", "## Retries and errors", "",
            f"- {ret['questions_retried']} question(s) retried, {ret['calls']} Groq calls in all, "
            f"{ret['answer_errors']} answer error(s).",
            f"- `json_validate_failed`: {ret['json_validate_failed']} (with `failed_generation` in the body: "
            f"{ret['failed_generation_present']}). Attempts with found: false but citations: "
            f"{ret['found_false_with_citations_attempts']}.",
            "- Reasons: " + (", ".join(f"{k} ×{v}" for k, v in ret["reasons"].items()) or "none") + "."]

    pending = [r for r in result["questions"] if r["verdict"] == PENDING]
    if pending or result["unclear_quotes"] or j["stale"] or j["overrides"] or j["quotes_stale"] or j["quotes_unused"]:
        out += ["", "## Waiting for a human judgment", ""]
        for r in pending:
            out.append(f"- Answer **{r['id']}**: expected {r['expected_answer']!r}, answer {r['answer']!r} "
                       f"({r['auto']['reason']}){' — the saved judgment is for another answer' if r['judgment_stale'] else ''}.")
        for u in result["unclear_quotes"]:
            out.append(f"- Quote **{u['id']}** page {u['page']}: {u['quote']!r} (unclear, page has pictures).")
        for u in j["quotes_stale"]:
            out.append(f"- Stale quote judgment: {u['id']} page {u['page']} {u['quote']!r} matches no citation now.")
        for u in j["quotes_unused"]:
            out.append(f"- Quote judgment not used (the quote is not unclear): {u['id']} page {u['page']} {u['quote']!r}.")
        if j["overrides"]:
            out.append(f"- Answer judgments overriding a clear automatic verdict: {', '.join(j['overrides'])}.")
        out += ["", "Add to `eval/answer_judgments.json` (both parts optional):", "", "```json",
                '{"answers": {"<id>": {"answer": "<the answer text exactly>", "verdict": "correct", "note": "..."}},',
                ' "quotes": [{"id": "<id>", "page": 4, "quote": "<the quote text exactly>", "verdict": "seen", "note": "..."}]}',
                "```"]

    out += ["", "## Groq usage", "",
            f"- Tokens: prompt {usage['prompt_tokens']:,}, completion {usage['completion_tokens']:,}, total "
            f"{usage['total_tokens']:,} (`usage`); our input count {usage['counted_input_tokens']:,} "
            "(2,048 per image + characters / 4, how Groq's limits count).",
            f"- Time: {s['seconds']:,.0f} s, of which {s['wait_seconds']:,.0f} s waiting on pacing and rate limits.", ""]
    return "\n".join(out)


def save(result: dict, results_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    """Write ``answers_<UTC stamp>.json`` and ``.md`` into *results_dir*; return both paths."""
    stamp = datetime.fromisoformat(result["created_utc"]).strftime("%Y%m%d-%H%M%SZ")
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"answers_{stamp}.json"
    md_path = results_dir / f"answers_{stamp}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(to_markdown(result), encoding="utf-8", newline="\n")
    return json_path, md_path


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def select_questions(eval_set: EvalSet, ids: str | None) -> list[EvalQuestion]:
    """The questions named in *ids* ("a,b,c"), in file order; all of them when *ids* is None.

    Raises:
        ValueError: If an id is not in the question file.
    """
    if not ids:
        return list(eval_set.questions)
    wanted = [i.strip() for i in ids.split(",") if i.strip()]
    unknown = sorted(set(wanted) - {q.id for q in eval_set.questions})
    if unknown:
        raise ValueError(f"Unknown question id(s): {', '.join(unknown)}.")
    return [q for q in eval_set.questions if q.id in wanted]


def _index(eval_set: EvalSet, selected: list[EvalQuestion]) -> dict[str, str]:
    """Index (cached) every PDF the selected questions use; return doc_id per PDF name."""
    embed_model = require("JINA_EMBED_MODEL")
    doc_ids = {}
    for name in dict.fromkeys(q.pdf for q in selected):
        doc_ids[name] = index_pdf(eval_set.pdfs[name].path)
        check_model(load_store(doc_ids[name]), embed_model)
    return doc_ids


def dry_run(eval_set: EvalSet, selected: list[EvalQuestion], checkpoint: Path) -> None:
    """Print the parsed expected answers, the pages each question would send and the Groq estimate. No Groq calls."""
    print(f"Scoring rule {ANSWER_RULE}: what the scorer reads from each expected answer")
    for q in selected:
        print(f"  {q.id:<10} {q.type:<12} {q.expected_answer!r:<52} -> {describe_expected(q.expected_answer)}")

    doc_ids = _index(eval_set, selected)
    _, records, _ = read_checkpoint(checkpoint)
    print(f"\nPages to send (search v4 + MaxSim, top {MAX_PAGES}); checkpoint {_rel(checkpoint)}")
    todo = []
    for q in selected:
        results = search(doc_ids[q.pdf], q.question, top_k=MAX_PAGES, candidates=DEFAULT_CANDIDATES, rerank=True)
        pages = [(r.page, Path(r.image)) for r in results[:MAX_PAGES]]
        saved = q.id in records and record_is_current(records[q.id], q, eval_set.pdfs[q.pdf].sha256)
        if not saved:
            todo.append((q.question, pages))
        counted = estimate_input_tokens(build_messages(q.question, pages))
        pos = expected_position([p for p, _ in pages], q.expected_pages) if q.expected_pages else None
        print(f"  {q.id:<10} sent {', '.join(str(p) for p, _ in pages):<9} expected "
              f"{', '.join(map(str, q.expected_pages)) or '-':<8} position {pos or ('-' if not q.expected_pages else 'not sent'):<9} "
              f"input {counted:,}{'  (saved, skipped)' if saved else ''}")
    print()
    print(format_budget(estimate_budget(todo)))
    print(f"\nJina (search): {jina_stats.api_calls} API calls, {jina_stats.cache_hits} cache hits, "
          f"{jina_stats.tokens} tokens. Groq: 0 calls (dry run).")


def main(argv: list[str] | None = None) -> int:
    """Ask (unless --rescore or --dry-run), score and save. Exit 0 when results were saved (or a dry run), else 1."""
    parser = argparse.ArgumentParser(description="Answer accuracy with Groq on the evaluation questions.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="question file (default: eval/questions.json)")
    parser.add_argument("--ids", help="comma-separated question ids to run (default: all)")
    parser.add_argument("--checkpoint", help="checkpoint file (default: eval/runs/answers_<GROQ_VLM_MODEL>.jsonl)")
    parser.add_argument("--judgments", default=str(JUDGMENTS_FILE), help="human judgments (default: eval/answer_judgments.json)")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="where results go (default: eval/results)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="no Groq calls: print parsed answers, pages and the token estimate")
    mode.add_argument("--rescore", action="store_true", help="score the saved answers only: no API calls at all")
    parser.add_argument("--no-save", action="store_true", help="print the results but write no results files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    questions_path = Path(args.questions)
    try:
        eval_set = load_eval_set(questions_path, pdf_dirs=PDF_DIRS)
        selected = select_questions(eval_set, args.ids)
        checkpoint = Path(args.checkpoint) if args.checkpoint else default_checkpoint(require("GROQ_VLM_MODEL"))
        if args.dry_run:
            check_settings(JINA_SETTINGS)
            dry_run(eval_set, selected, checkpoint)
            return 0
        if not args.rescore:
            check_settings(REQUIRED_SETTINGS)
            config = run_config(require("GROQ_VLM_MODEL"), require("JINA_EMBED_MODEL"))
            doc_ids = _index(eval_set, selected)
            _, records, _ = read_checkpoint(checkpoint)
            todo = [q for q in selected if not (q.id in records and record_is_current(
                records[q.id], q, eval_set.pdfs[q.pdf].sha256))]
            if todo:
                items = []
                for q in todo:
                    results = search(doc_ids[q.pdf], q.question, top_k=MAX_PAGES, candidates=DEFAULT_CANDIDATES)
                    items.append((q.question, [(r.page, Path(r.image)) for r in results[:MAX_PAGES]]))
                print(format_budget(estimate_budget(items)), file=sys.stderr)

            def search_fn(q: EvalQuestion) -> list[SearchResult]:
                return search(doc_ids[q.pdf], q.question, top_k=MAX_PAGES, candidates=DEFAULT_CANDIDATES, rerank=True)

            report = run_answers(eval_set, selected, checkpoint, config, doc_ids, search_fn, get_provider())
            print(f"Asked {len(report.asked)}, reused {len(report.reused)} saved, "
                  f"{len(report.failed)} failed (retried on the next run).", file=sys.stderr)
            for qid, message in report.failed:
                print(f"  {qid}: {message}", file=sys.stderr)
            if report.stopped:
                print(f"Stopped early ({report.stopped}). Rerun the same command to continue from the checkpoint.",
                      file=sys.stderr)
        result = score_run(eval_set, selected, checkpoint, Path(args.judgments), questions_path)
    except (FileNotFoundError, EvalSetError, JudgmentsError, MissingConfigError, ValueError, CheckpointError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(to_markdown(result))
    if result["missing"]:
        print(f"Not saved: {len(result['missing'])} selected question(s) have no saved answer yet "
              f"({', '.join(result['missing'])}).", file=sys.stderr)
        return 1
    if not args.no_save:
        json_path, md_path = save(result, Path(args.results_dir))
        print(f"Saved {_rel(json_path)} and {md_path.name}"
              + ("" if result["final"] else f" (not final: {len(result['pending'])} pending answer(s), "
                                            f"{len(result['unclear_quotes'])} unjudged unclear quote(s))"), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
