"""
quote_check.py
--------------
Check that a cited quote really appears on the cited page, using the PDF's
native (embedded) text layer (First real answer, task 8, parts 2b and 2c).

Image-only rule: this is the ONLY module that reads a PDF's text layer, and
it is used only AFTER an answer exists, to check its quotes. It never feeds
search or the model's input. Today only eval_answers.py imports it; milestone
4 will add the same check to the app. A test scans backend/app/ to keep it so.

Matching rule (both the quote and the page text get the same treatment):
  1. normalize: NFKC (superscript digits become plain digits, as the text
     layer writes them: 10^18 appears as "1018"), "^" between digits removed,
     lower case, and "x" between two digits (a multiplication sign) dropped.
  2. squash: keep only letters and digits, plus "." between two digits. So
     spaces, line breaks, commas, %, +, -, brackets and glyphs such as the
     missing-glyph "■" (where ₹ should be) all vanish, and a table row the model
     joined with spaces matches the text layer's one-cell-per-line order.
  3. a quote is verified when every number in it appears as a whole number on
     the page (so "450" is not found inside "1450") AND either
       exact: the squashed quote is part of the squashed page, or
       fuzzy: the squashed quote has at least FUZZY_MIN_LEN characters and some
              stretch of the page of about the same length is at least
              FUZZY_MIN_RATIO similar (difflib),
     AND, at the place where it matched (rule quotes-v2), every protected token
     of the quote is there unchanged and unglued:
       protected  numbers (11,028, 18.5) and code words: 2+ capital letters
                  (PAT, PBT, EBITDA, USD, CC) or letters and digits mixed
                  (Q3FY26, FY2020).
       unchanged  in the difflib alignment of quote and page stretch, the token
                  lies inside one "equal" block: the differences fuzzy matching
                  forgives never touch it. "Adjusted PAT 11,028" vs the page's
                  "Adjusted PBT 11,028" is 94% similar, but the one changed
                  letter is inside PAT, so it is not found.
       unglued    a code word's page token doesn't go on with the same kind of
                  character (digit after digit, letter after letter): "Q3FY2"
                  inside "Q3FY26" and "PAT" inside "compatible" are not found;
                  "INR" in "INR48,211" is fine. A number must lie in one page
                  token ("5.2" across the cells "18.5" and "21.0" is not found)
                  and the page's whole digit run there must be the same number
                  ("450" inside "1450" is not found; "21" in "21.0" is).
     This local check applies to exact matches too.
  4. a quote with "..." is split there, and every piece must be verified.

Statuses:
  verified       found on the page's text layer
  not_found      not found, and the page has no embedded pictures: invented
  unclear        not found, but the page has embedded pictures (any size): the
                 quote may be inside one, and we can't look without OCR, so a
                 person decides by looking at the page
  no_text_layer  the page has no letters or digits in its text layer (a scan)
Any picture counts, whatever its size: on the eval PDFs a diagram holding a
real quote covers 1.7% of its page, exactly as much as a logo, so no area
threshold can tell them apart. Picture count and coverage are still recorded.
"""

import os
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from functools import lru_cache

import pymupdf

QUOTE_RULE = "quotes-v2"  # v1: fuzzy similarity alone; v2: numbers and code words must match locally, unglued
FUZZY_MIN_LEN = 12  # squashed characters; shorter quotes must match exactly
FUZZY_MIN_RATIO = 0.90
WINDOW_SLACK = 0.2  # fuzzy windows are len(quote) +/- 20%
STATUSES = ("verified", "not_found", "unclear", "no_text_layer")

_NUMBER = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")
_CARET = re.compile(r"(?<=\d)\s*\^\s*(?=\d)")
_TIMES = re.compile(r"(?<=\d)\s*[xX×]\s*(?=\d)")  # "3.3 x 10^18": x as a multiplication sign
_DECIMAL_DOT = re.compile(r"(?<=\d)\.(?=\d)")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_ELLIPSIS = re.compile(r"\.{3,}")
_KEEP_DOT = "\x01"  # a "." between digits: kept, part of the token
_JOIN = "\x02"  # a "," between digits: dropped, but does not end the token


@dataclass(frozen=True)
class PageText:
    """What the quote check needs from one page's text layer."""

    has_text: bool  # any letter or digit at all
    squashed: str
    numbers: frozenset[Decimal]
    picture_count: int = 0
    picture_cover: float = 0.0  # share of the page area covered by embedded pictures, 0..1
    token_ids: tuple[int, ...] = ()  # for each squashed character, which page token it came from

    @property
    def has_pictures(self) -> bool:
        """True if the page has any embedded picture, of any size (a quote could be inside it)."""
        return self.picture_count > 0


@dataclass(frozen=True)
class QuoteCheck:
    """The result of checking one quote."""

    status: str  # one of STATUSES
    match: str | None  # "exact" or "fuzzy" when verified
    similarity: float  # best similarity found (1.0 for exact; the lowest piece for "...")
    missing_numbers: tuple[str, ...]  # quote numbers not on the page as whole numbers
    page_has_pictures: bool  # the page has at least one embedded picture
    page_picture_count: int = 0
    page_picture_cover: float = 0.0  # share of the page area the pictures cover, 0..1
    changed_tokens: tuple[str, ...] = ()  # numbers / code words that differ (or are glued) where the quote matched

    @property
    def invented(self) -> bool:
        """Not found on a page that has a text layer and no picture it could hide in."""
        return self.status == "not_found"


@dataclass(frozen=True)
class Token:
    """One token of a text: a run of letters and digits (a "," or "." between digits stays inside)."""

    text: str  # as written, case kept (used to spot code words)
    squashed: str  # lower case, commas dropped, as it appears in the squashed text

    @property
    def is_number(self) -> bool:
        return all(ch.isdigit() or ch == "." for ch in self.squashed)

    @property
    def is_code(self) -> bool:
        """A code word: 2+ capital letters (PAT, EBITDA, USD) or letters and digits mixed (Q3FY26)."""
        letters = any(ch.isalpha() for ch in self.text)
        digits = any(ch.isdigit() for ch in self.text)
        return sum(ch.isupper() for ch in self.text) >= 2 or (letters and digits)

    @property
    def protected(self) -> bool:
        """Numbers and code words: fuzzy matching may never change them."""
        return self.is_number or self.is_code


# --------------------------------------------------------------------------
# Text handling (pure)
# --------------------------------------------------------------------------

def _prepare(text: str) -> str:
    """NFKC, "^" between digits removed, "x" / "×" between digits made a space; case kept."""
    return _TIMES.sub(" ", _CARET.sub("", unicodedata.normalize("NFKC", text)))


def normalize(text: str) -> str:
    """``_prepare`` plus lower case."""
    return _prepare(text).casefold()


def tokens(text: str) -> list[Token]:
    """Split *text* into tokens (see ``Token``); everything else (spaces, %, brackets, ₹, ■...) separates them."""
    marked = _DIGIT_COMMA.sub(_JOIN, _DECIMAL_DOT.sub(_KEEP_DOT, _prepare(text)))
    out, written, kept = [], [], []  # written keeps the commas; kept is what squashing keeps
    for ch in marked + " ":
        if ch.isalnum() or ch == _KEEP_DOT:
            written.append("." if ch == _KEEP_DOT else ch)
            kept.append(written[-1])
        elif ch == _JOIN and kept:
            written.append(",")
        elif kept:
            out.append(Token("".join(written), "".join(kept).casefold()))
            written, kept = [], []
    return out


def squash(text: str) -> str:
    """Keep only letters and digits of normalized *text*, plus "." between two digits."""
    return "".join(t.squashed for t in tokens(text))


def numbers_in(text: str) -> list[str]:
    """Return the numbers in *text* as written after normalizing, commas removed (e.g. "1,450" -> "1450")."""
    return [m.group().replace(",", "") for m in _NUMBER.finditer(normalize(text))]


def page_from_text(text: str, picture_count: int = 0, picture_cover: float = 0.0) -> PageText:
    """Build a ``PageText`` from a page's text layer (and its picture numbers)."""
    toks = tokens(text)
    return PageText(
        has_text=any(ch.isalnum() for ch in text),
        squashed="".join(t.squashed for t in toks),
        numbers=frozenset(Decimal(n) for n in numbers_in(text)),
        picture_count=picture_count,
        picture_cover=picture_cover,
        token_ids=tuple(i for i, t in enumerate(toks) for _ in t.squashed),
    )


def _kind(ch: str) -> str:
    return "digit" if ch.isdigit() or ch == "." else "letter"


def _glued(page: PageText, start: int, end: int, token: Token) -> bool:
    """True if page characters [start, end) are not a stand-alone match of *token*.

    Code word: glued when the page token goes on, before or after, with a
    character of the same kind (digit after digit, letter after letter), so
    "PAT" inside "PATENT" and "Q3FY2" inside "Q3FY26" are glued; a letter-digit
    change is fine ("INR" in "INR48,211").
    Number: it must lie in one page token, and the whole run of digits around
    it on the page must be the same number, so "450" inside "1450" is glued but
    "21" in "21.0" is not.
    """
    ids, text = page.token_ids, page.squashed
    if token.is_number:
        if ids[start] != ids[end - 1]:
            return True
        a, b = start, end
        while a > 0 and ids[a - 1] == ids[start] and _kind(text[a - 1]) == "digit":
            a -= 1
        while b < len(text) and ids[b] == ids[start] and _kind(text[b]) == "digit":
            b += 1
        try:
            return Decimal(text[a:b]) != Decimal(token.squashed)
        except ArithmeticError:
            return text[a:b] != token.squashed
    if start > 0 and ids[start - 1] == ids[start] and _kind(text[start - 1]) == _kind(text[start]):
        return True
    return end < len(text) and ids[end] == ids[end - 1] and _kind(text[end]) == _kind(text[end - 1])


def _spans(quote_tokens: list[Token]) -> list[tuple[int, int, Token]]:
    """Where each protected quote token sits in the squashed quote: (start, end, token)."""
    out, pos = [], 0
    for t in quote_tokens:
        if t.protected:
            out.append((pos, pos + len(t.squashed), t))
        pos += len(t.squashed)
    return out


def _local_problems(page: PageText, spans, mapping) -> list[str]:
    """The protected tokens that don't match, untouched and unglued, where the quote was matched.

    *mapping(start, end)* gives the page span for a quote span, or None when
    the alignment changes something inside it.
    """
    bad = []
    for start, end, token in spans:
        where = mapping(start, end)
        if where is None or _glued(page, where[0], where[1], token):
            bad.append(token.text)
    return bad


def _exact_problems(page: PageText, quote: str, spans) -> list[str] | None:
    """Check every exact occurrence of the squashed *quote*; [] if one passes, None if there is none."""
    first = None
    k = page.squashed.find(quote)
    while k != -1:
        bad = _local_problems(page, spans, lambda a, b, k=k: (k + a, k + b))
        if not bad:
            return []
        first = bad if first is None else first
        k = page.squashed.find(quote, k + 1)
    return first


def _aligned(opcodes, offset: int):
    """A mapping for ``_local_problems``: a quote span maps to the page only if one 'equal' block holds it."""
    def mapping(start: int, end: int):
        for tag, i1, i2, j1, _ in opcodes:
            if tag == "equal" and i1 <= start and end <= i2:
                return offset + j1 + (start - i1), offset + j1 + (end - i1)
        return None
    return mapping


def _fuzzy(page: PageText, quote: str, spans) -> tuple[float, float, list[str]]:
    """Best fuzzy match of the squashed *quote* in the page.

    Returns:
        tuple: (best similarity of any stretch, best similarity of a stretch that
            passes the local check (0.0 if none), the changed tokens of the best
            failing stretch at or above FUZZY_MIN_RATIO).
    """
    text, n = page.squashed, len(quote)
    gram = 4 if n >= 8 else 2
    starts = set()
    for j in range(n - gram + 1):
        piece = quote[j:j + gram]
        i = text.find(piece)
        while i != -1:
            starts.add(max(i - j, 0))
            i = text.find(piece, i + 1)
    lengths = range(max(1, int(n * (1 - WINDOW_SLACK))), int(n * (1 + WINDOW_SLACK)) + 1)
    best, best_ok, best_bad, changed = 0.0, 0.0, 0.0, []
    for start in starts:
        for shift in (-2, -1, 0, 1, 2):
            s = max(start + shift, 0)
            for length in lengths:
                matcher = SequenceMatcher(None, quote, text[s:s + length], autojunk=False)
                ratio = matcher.ratio()
                best = max(best, ratio)
                if ratio < FUZZY_MIN_RATIO or ratio <= best_ok:
                    continue
                bad = _local_problems(page, spans, _aligned(matcher.get_opcodes(), s))
                if not bad:
                    best_ok = ratio
                elif ratio > best_bad:
                    best_bad, changed = ratio, bad
    return best, best_ok, changed


def _check_piece(page: PageText, piece: str) -> tuple[bool, str | None, float, list[str], list[str]]:
    """Check one piece of a quote: (ok, "exact"/"fuzzy"/None, similarity, missing numbers, changed tokens)."""
    quote_tokens = tokens(piece)
    squashed = "".join(t.squashed for t in quote_tokens)
    spans = _spans(quote_tokens)
    missing = [n for n in numbers_in(piece) if Decimal(n) not in page.numbers]
    exact = _exact_problems(page, squashed, spans)
    if exact == [] and not missing:
        return True, "exact", 1.0, missing, []
    best, best_ok, changed = _fuzzy(page, squashed, spans)
    if len(squashed) >= FUZZY_MIN_LEN and best_ok >= FUZZY_MIN_RATIO and not missing:
        return True, "fuzzy", best_ok, missing, []
    if exact:  # an exact occurrence existed, but glued
        changed = exact
    return False, None, (1.0 if exact is not None else best), missing, changed


def check_quote(page: PageText, quote: str) -> QuoteCheck:
    """Check whether *quote* appears on *page* (rules in the module docstring).

    Args:
        page (PageText): The cited page's text layer (``read_page``).
        quote (str): The model's quote.

    Returns:
        QuoteCheck: status (``verified``, ``not_found``, ``unclear`` when not
            found on a page with pictures, ``no_text_layer``), how it matched,
            the similarity, missing numbers and changed numbers / code words.
    """
    pictures = dict(page_has_pictures=page.has_pictures, page_picture_count=page.picture_count,
                    page_picture_cover=round(page.picture_cover, 4))
    if not page.has_text:
        return QuoteCheck("no_text_layer", None, 0.0, (), **pictures)
    pieces = [p for p in _ELLIPSIS.split(_prepare(quote)) if squash(p)]
    if not pieces:
        return QuoteCheck("not_found", None, 0.0, (), **pictures)
    results = [_check_piece(page, p) for p in pieces]
    verified = all(r[0] for r in results)
    match = None
    if verified:
        match = "exact" if all(r[1] == "exact" for r in results) else "fuzzy"
    missing = tuple(dict.fromkeys(n for r in results for n in r[3]))
    changed = tuple(dict.fromkeys(t for r in results for t in r[4]))
    status = "verified" if verified else ("unclear" if page.has_pictures else "not_found")
    return QuoteCheck(status, match, round(min(r[2] for r in results), 4), missing, changed_tokens=changed, **pictures)


# --------------------------------------------------------------------------
# Reading a page (PyMuPDF)
# --------------------------------------------------------------------------

def picture_coverage(page: "pymupdf.Page") -> tuple[int, float]:
    """Return (number of embedded pictures, share of the page area they cover).

    Uses only the pictures' bounding boxes (no text, no pixels). Each box is
    clipped to the page; overlapping boxes are added up, and the total is
    capped at 1.0.
    """
    rect = page.rect
    area = rect.width * rect.height
    count, covered = 0, 0.0
    for info in page.get_image_info():
        box = pymupdf.Rect(info["bbox"]) & rect
        if box.is_empty:
            continue
        count += 1
        covered += box.width * box.height
    return count, (min(covered / area, 1.0) if area > 0 else 0.0)


@lru_cache(maxsize=256)
def _read_page(pdf_path: str, page: int, mtime_ns: int) -> PageText:
    with pymupdf.open(pdf_path) as pdf:
        if not 1 <= page <= pdf.page_count:
            raise ValueError(f"Page {page} is out of range (the PDF has {pdf.page_count} pages).")
        pdf_page = pdf[page - 1]
        count, cover = picture_coverage(pdf_page)
        return page_from_text(pdf_page.get_text(), count, cover)


def read_page(pdf_path: str | os.PathLike, page: int) -> PageText:
    """Read one page's text layer and picture coverage (1-based *page*), cached per file version.

    Only for checking quotes after an answer exists; never for search or model input.

    Raises:
        ValueError: If *page* is out of range.
    """
    path = os.fspath(pdf_path)
    return _read_page(path, page, os.stat(path).st_mtime_ns)
