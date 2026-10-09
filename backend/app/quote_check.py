"""
quote_check.py
--------------
Check that a cited quote really appears on the cited page, using the PDF's
native (embedded) text layer (First real answer, task 8, part 2b).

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
              FUZZY_MIN_RATIO similar (difflib). Numbers are never fuzzy.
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

FUZZY_MIN_LEN = 12  # squashed characters; shorter quotes must match exactly
FUZZY_MIN_RATIO = 0.90
WINDOW_SLACK = 0.2  # fuzzy windows are len(quote) +/- 20%
STATUSES = ("verified", "not_found", "unclear", "no_text_layer")

_NUMBER = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")
_CARET = re.compile(r"(?<=\d)\s*\^\s*(?=\d)")
_TIMES = re.compile(r"(?<=\d)\s*[x×]\s*(?=\d)")  # "3.3 x 10^18": x as a multiplication sign
_DECIMAL_DOT = re.compile(r"(?<=\d)\.(?=\d)")
_ELLIPSIS = re.compile(r"\.{3,}")
_KEEP_DOT = "\x01"


@dataclass(frozen=True)
class PageText:
    """What the quote check needs from one page's text layer."""

    has_text: bool  # any letter or digit at all
    squashed: str
    numbers: frozenset[Decimal]
    picture_count: int = 0
    picture_cover: float = 0.0  # share of the page area covered by embedded pictures, 0..1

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

    @property
    def invented(self) -> bool:
        """Not found on a page that has a text layer and no picture it could hide in."""
        return self.status == "not_found"


# --------------------------------------------------------------------------
# Text handling (pure)
# --------------------------------------------------------------------------

def normalize(text: str) -> str:
    """NFKC, "^" between digits removed, lower case, and "x" / "×" between digits made a space."""
    text = _CARET.sub("", unicodedata.normalize("NFKC", text)).casefold()
    return _TIMES.sub(" ", text)


def squash(text: str) -> str:
    """Keep only letters and digits of normalized *text*, plus "." between two digits."""
    marked = _DECIMAL_DOT.sub(_KEEP_DOT, normalize(text))
    return "".join(ch for ch in marked if ch.isalnum() or ch == _KEEP_DOT).replace(_KEEP_DOT, ".")


def numbers_in(text: str) -> list[str]:
    """Return the numbers in *text* as written after normalizing, commas removed (e.g. "1,450" -> "1450")."""
    return [m.group().replace(",", "") for m in _NUMBER.finditer(normalize(text))]


def page_from_text(text: str, picture_count: int = 0, picture_cover: float = 0.0) -> PageText:
    """Build a ``PageText`` from a page's text layer (and its picture numbers)."""
    return PageText(
        has_text=any(ch.isalnum() for ch in text),
        squashed=squash(text),
        numbers=frozenset(Decimal(n) for n in numbers_in(text)),
        picture_count=picture_count,
        picture_cover=picture_cover,
    )


def _similarity(quote: str, page: str) -> float:
    """Best similarity between *quote* and any stretch of *page* about as long (both squashed)."""
    if quote in page:
        return 1.0
    n = len(quote)
    gram = 4 if n >= 8 else 2
    starts = set()
    for j in range(n - gram + 1):
        piece = quote[j:j + gram]
        i = page.find(piece)
        while i != -1:
            starts.add(max(i - j, 0))
            i = page.find(piece, i + 1)
    lengths = range(max(1, int(n * (1 - WINDOW_SLACK))), int(n * (1 + WINDOW_SLACK)) + 1)
    best = 0.0
    for start in starts:
        for shift in (-2, -1, 0, 1, 2):
            s = max(start + shift, 0)
            for length in lengths:
                ratio = SequenceMatcher(None, quote, page[s:s + length], autojunk=False).ratio()
                best = max(best, ratio)
    return best


def _check_piece(page: PageText, piece: str) -> tuple[bool, str | None, float, list[str]]:
    squashed = squash(piece)
    missing = [n for n in numbers_in(piece) if Decimal(n) not in page.numbers]
    if squashed in page.squashed:
        return not missing, "exact", 1.0, missing
    similarity = _similarity(squashed, page.squashed)
    fuzzy_ok = len(squashed) >= FUZZY_MIN_LEN and similarity >= FUZZY_MIN_RATIO
    return fuzzy_ok and not missing, "fuzzy" if fuzzy_ok else None, similarity, missing


def check_quote(page: PageText, quote: str) -> QuoteCheck:
    """Check whether *quote* appears on *page* (rules in the module docstring).

    Args:
        page (PageText): The cited page's text layer (``read_page``).
        quote (str): The model's quote.

    Returns:
        QuoteCheck: status (``verified``, ``not_found``, ``unclear`` when not
            found on a page with pictures, ``no_text_layer``), how it matched,
            the similarity and any missing numbers.
    """
    if not page.has_text:
        return QuoteCheck("no_text_layer", None, 0.0, (), *_pictures(page))
    pieces = [p for p in _ELLIPSIS.split(normalize(quote)) if squash(p)]
    if not pieces:
        return QuoteCheck("not_found", None, 0.0, (), *_pictures(page))
    results = [_check_piece(page, p) for p in pieces]
    verified = all(r[0] for r in results)
    match = None
    if verified:
        match = "exact" if all(r[1] == "exact" for r in results) else "fuzzy"
    missing = tuple(dict.fromkeys(n for r in results for n in r[3]))
    status = "verified" if verified else ("unclear" if page.has_pictures else "not_found")
    return QuoteCheck(status, match, round(min(r[2] for r in results), 4), missing, *_pictures(page))


def _pictures(page: PageText) -> tuple[bool, int, float]:
    return page.has_pictures, page.picture_count, round(page.picture_cover, 4)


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
