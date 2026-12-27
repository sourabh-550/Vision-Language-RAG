"""
locate.py
---------
Where a cited quote sits on its page, and whether its position fits the
question (API + real UI, milestone 4 checks).

Everything here is pure geometry on the words that quote_check.read_words
already read, AFTER an answer exists (the image-only rule). Nothing here feeds
search or the model.

  locate_quote   the highlight boxes of a quote. If the quote stands on the page
                 more than once, the best place is chosen: pieces of a "..." quote
                 on one row first, then a place that fits the question's period,
                 then the place whose row shares most words with the question.
  row check      a quote such as "PAT ... 11,028" joins a label and a number. If
                 they are in different table rows everywhere on the page, the
                 number belongs to another label.
  period check   the question names a year or quarter ("Q3FY26"). It is compared
                 with the periods written in the quote itself, or, for a lone
                 number from a chart or table, with the period labels lined up
                 with it (the axis below a bar, the header above a cell).

  label check    (checks-v2) the quote is only a number. If its row is named for
                 something else, and another row of the same table is named for
                 what was asked, the number was read from the wrong row.

The checks only speak up when they are sure. If the page gives no clear
label, the result is None ("can't tell"), never a warning.
"""

import re
from dataclasses import dataclass
from itertools import product

from .quote_check import PageWords, Word, match_spans, quote_pieces, squash, tokens

MIN_ROW_OVERLAP = 0.5  # share of the smaller height that must overlap to be "on one row"
MIN_AXIS_LABELS = 2  # one period label alone is running text, two in a line are an axis or header
MAX_OTHER_WORDS = 3  # a line with more other words than this is a sentence or a title, not an axis
MAX_PLACES = 12  # places looked at per quote piece
MAX_COMBINATIONS = 400
SAME_COLUMN = 0.02  # row labels of one table start within this share of the page width
PAD = 0.004  # highlight boxes get a small margin (share of the page)

Box = tuple[float, float, float, float]


# --------------------------------------------------------------------------
# Periods
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Period:
    """A year, or one quarter of it."""

    year: int
    quarter: int | None = None

    def __str__(self) -> str:
        return f"Q{self.quarter} {self.year}" if self.quarter else str(self.year)

    def fits(self, other: "Period") -> bool:
        """Same year, and the same quarter where both name one."""
        return self.year == other.year and (
            self.quarter is None or other.quarter is None or self.quarter == other.quarter)


_YEAR = r"(?:(?:19|20)\d{2}|\d{2})"
_QUARTER = re.compile(rf"\bQ([1-4])\s*[-,]?\s*(?:F\.?Y\.?|C\.?Y\.?)?\s*['’]?\s*({_YEAR})\b", re.IGNORECASE)
_FISCAL = re.compile(rf"\b(?:F\.?Y\.?|C\.?Y\.?|fiscal(?:\s+year)?|financial\s+year)\s*['’-]?\s*({_YEAR})"
                     rf"(?:\s*[-–/]\s*({_YEAR}))?\b", re.IGNORECASE)
_PLAIN = re.compile(r"\b(?:in|for|year|since|by|during|until|from|to|and|vs|versus|than|ended|ending|"
                    r"january|february|march|april|may|june|july|august|september|october|november|december|"
                    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?,?\s+((?:19[5-9]|20[0-3])\d)\b(?![,.]?\d|%)"
                    r"(?!\s*(?:crores?|cr|lakhs?|k|mn|bn|million|billion|thousand|percent)\b)",
                    re.IGNORECASE)


def _full_year(text: str) -> int:
    return int(text) if len(text) == 4 else 2000 + int(text)


def find_periods(text: str) -> list[tuple[int, int, Period]]:
    """The periods written in *text*, as (start, end, period).

    Understands "Q3FY26", "Q3 FY 2026", "Q3 2026", "FY 2021", "FY21",
    "FY2020-21" (both years), "fiscal 2021", and a plain year after a word such
    as "in" or "March". A bare "1950" is not taken for a year, since it could be
    an amount.
    """
    found, taken = [], []

    def free(start: int, end: int) -> bool:
        return all(end <= a or start >= b for a, b in taken)

    for match in _QUARTER.finditer(text):
        found.append((match.start(), match.end(), Period(_full_year(match.group(2)), int(match.group(1)))))
        taken.append(match.span())
    for match in _FISCAL.finditer(text):
        if free(*match.span()):
            for year in filter(None, match.groups()):
                found.append((match.start(), match.end(), Period(_full_year(year))))
            taken.append(match.span())
    for match in _PLAIN.finditer(text):
        if free(*match.span(1)):
            found.append((match.start(1), match.end(1), Period(int(match.group(1)))))
    return sorted(found, key=lambda item: item[:2])


def periods_in(text: str) -> tuple[Period, ...]:
    """The distinct periods in *text*, in order."""
    return tuple(dict.fromkeys(p for _, _, p in find_periods(text)))


def any_fit(found, asked) -> bool:
    """True if any period in *found* fits any period in *asked*."""
    return any(a.fits(b) for a in found for b in asked)


# --------------------------------------------------------------------------
# Rows, columns and labels
# --------------------------------------------------------------------------

def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def same_row(a: Box, b: Box) -> bool:
    """True if the two boxes overlap vertically by at least half the smaller height."""
    smaller = min(a[3] - a[1], b[3] - b[1])
    return smaller > 0 and _overlap(a[1], a[3], b[1], b[3]) >= MIN_ROW_OVERLAP * smaller


def union(boxes) -> Box:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _lines(words: tuple[Word, ...]) -> dict[tuple[int, int], list[Word]]:
    out: dict[tuple[int, int], list[Word]] = {}
    for word in words:
        out.setdefault(word.line, []).append(word)
    return out


@dataclass(frozen=True)
class Label:
    """A period written on the page, with its place."""

    period: Period
    box: Box
    in_text: bool = False  # written inside a sentence or title, so it can't be an axis or header


def period_labels(pw: PageWords) -> list[Label]:
    """Every fiscal year or quarter label on the page, with its box."""
    labels = []
    for line in _lines(pw.words).values():
        text, starts = "", []
        for word in line:
            starts.append(len(text))
            text += word.text + " "
        found = find_periods(text)
        others = [w for w, s in zip(line, starts) if any(ch.isalpha() for ch in w.text)
                  and not any(s < end and s + len(w.text) > start for start, end, _ in found)]
        for start, end, period in found:
            inside = [w for w, s in zip(line, starts) if s < end and s + len(w.text) > start]
            if inside:
                labels.append(Label(period, union(w.box for w in inside), len(others) > MAX_OTHER_WORDS))
    return labels


def _axis_groups(labels: list[Label], rows: bool) -> list[list[Label]]:
    """Group labels into rows (or columns) and keep the groups with two or more different periods."""
    groups: list[list[Label]] = []
    for label in sorted(labels, key=lambda l: l.box[1] if rows else l.box[0]):
        for group in groups:
            first = group[0].box
            lined_up = same_row(first, label.box) if rows else (
                _overlap(first[0], first[2], label.box[0], label.box[2]) > 0 and not same_row(group[-1].box, label.box))
            if lined_up:
                group.append(label)
                break
        else:
            groups.append([label])
    return [g for g in groups if len({l.period for l in g}) >= MIN_AXIS_LABELS]


def aligned_periods(pw: PageWords, box: Box) -> tuple[Period, ...]:
    """The period labels a value at *box* is lined up with; empty if there is no clear one.

    Looks at the nearest header row above, the nearest axis row below, and the
    nearest column of labels to the left. A nearest row that has no label over
    or under the value says nothing (e.g. a "YoY" column).
    """
    labels = [l for l in period_labels(pw) if not l.in_text]
    out: list[Period] = []

    rows = _axis_groups(labels, rows=True)
    above = [g for g in rows if union(l.box for l in g)[3] <= box[1] + PAD]
    below = [g for g in rows if union(l.box for l in g)[1] >= box[3] - PAD]
    nearest = []
    if above:
        nearest.append(max(above, key=lambda g: union(l.box for l in g)[3]))
    if below:
        nearest.append(min(below, key=lambda g: union(l.box for l in g)[1]))
    for group in nearest:
        best = max(group, key=lambda l: _overlap(l.box[0], l.box[2], box[0], box[2]))
        if _overlap(best.box[0], best.box[2], box[0], box[2]) > 0:
            out.append(best.period)

    columns = [g for g in _axis_groups(labels, rows=False) if union(l.box for l in g)[2] <= box[0] + PAD]
    if columns:
        nearest_column = max(columns, key=lambda g: union(l.box for l in g)[2])
        out += [l.period for l in nearest_column if same_row(l.box, box)]
    return tuple(dict.fromkeys(out))


# --------------------------------------------------------------------------
# Finding a quote
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Location:
    """Where a quote was found, and what its position says."""

    boxes: tuple[Box, ...]  # one per text line, shares of the page 0..1
    row_ok: bool | None  # label and number on one row; None when the check doesn't apply or can't tell
    periods: tuple[Period, ...]  # periods this evidence belongs to (written in it, or lined up with it)


def _word_ids(pw: PageWords, span: tuple[int, int]) -> list[int]:
    return sorted(set(pw.char_words[span[0]:span[1]]))


def _line_boxes(pw: PageWords, word_ids: list[int]) -> list[Box]:
    """One box per text line, with a small margin."""
    lines = _lines(tuple(pw.words[i] for i in word_ids))
    out = []
    for words in lines.values():
        x0, y0, x1, y1 = union(w.box for w in words)
        out.append((max(x0 - PAD, 0.0), max(y0 - PAD / 2, 0.0), min(x1 + PAD, 1.0), min(y1 + PAD / 2, 1.0)))
    return out


def _is_value(piece: str) -> bool:
    """True for a piece that is only numbers (units and signs vanish), e.g. "11,028" or "23.6%"."""
    toks = tokens(piece)
    return bool(toks) and all(t.is_number for t in toks)


def _lone_numbers(pw: PageWords, word_ids: list[int]) -> list[Word]:
    """The words of the quote that are numbers standing in a chart or table, not in a sentence."""
    lines = _lines(pw.words)
    out = []
    for i in word_ids:
        word = pw.words[i]
        toks = tokens(word.text)
        if not toks or not all(t.is_number for t in toks):
            continue
        neighbours = [t for w in lines[word.line] for t in tokens(w.text)]
        if all(t.is_number for t in neighbours):
            out.append(word)
    return out


def evidence_periods(pw: PageWords, quote: str, word_ids: list[int]) -> tuple[Period, ...]:
    """The periods a quote belongs to: written in it, or else lined up with its lone numbers."""
    written = periods_in(quote)
    if written:
        return written
    found = [p for word in _lone_numbers(pw, word_ids) for p in aligned_periods(pw, word.box)]
    return tuple(dict.fromkeys(found))


def _question_words(question: str) -> set[str]:
    return {t.squashed for t in tokens(question) if len(t.squashed) > 3 or t.protected}


def locate_quote(pw: PageWords, quote: str, question: str = "") -> Location | None:
    """Find *quote* on the page and return its best place, or None if it isn't there.

    Args:
        pw (PageWords): The cited page (``quote_check.read_words``).
        quote (str): The model's quote; "..." separates pieces.
        question (str): Used only to choose between several places.

    Returns:
        Location | None: The highlight boxes, the row check and the periods.
    """
    pieces = quote_pieces(quote)
    places = [match_spans(pw.page, piece)[:MAX_PLACES] for piece in pieces]
    if not pieces or not all(places):
        return None

    values = [_is_value(p) for p in pieces]
    check_row = len(pieces) > 1 and any(values) and not all(values)
    asked = periods_in(question)
    wanted = _question_words(question)

    best, best_key, any_same_row, any_same_block = None, None, False, False
    for n, combo in enumerate(product(*places)):
        if n >= MAX_COMBINATIONS:
            break
        ids = [_word_ids(pw, span) for span in combo]
        unions = [union(pw.words[i].box for i in piece_ids) for piece_ids in ids]
        on_row = all(same_row(unions[0], u) for u in unions[1:])
        any_same_row |= on_row
        blocks = [{pw.words[i].line[0] for i in piece_ids} for piece_ids in ids]
        any_same_block |= bool(set.intersection(*blocks))
        flat = sorted({i for piece_ids in ids for i in piece_ids})
        fits = any_fit(evidence_periods(pw, quote, flat), asked) if asked else False
        whole = union(unions)
        row_words = {squash(w.text) for w in pw.words if same_row(w.box, whole)} if len(places) == 1 else set()
        spread = whole[3] - whole[1]
        key = (on_row, fits, len(wanted & row_words), -round(spread, 3), -n)
        if best_key is None or key > best_key:
            best, best_key = flat, key

    row_ok = None
    if check_row:
        # Pieces in one text block may just be a sentence that wraps, so that is "can't tell".
        row_ok = True if any_same_row else (None if any_same_block else False)
    return Location(tuple(_line_boxes(pw, best)), row_ok, evidence_periods(pw, quote, best))


# --------------------------------------------------------------------------
# The number behind a quote (checks-v2)
# --------------------------------------------------------------------------

def answer_values(answer_text: str) -> list[str]:
    """The numbers in an answer, as written, without its years and quarters ("70 in Q1FY26" -> ["70"])."""
    periods = [(start, end) for start, end, _ in find_periods(answer_text)]
    kept = "".join(" " if any(a <= i < b for a, b in periods) else ch for i, ch in enumerate(answer_text))
    return [t.text for t in tokens(kept) if t.is_number]


_BRACKETS = re.compile(r"\([^()]*\)")  # "Attrition % (Annualized)": a note about the label, not its name


def _stems(text: str) -> set[str]:
    """The longer words of *text* cut to five letters, so "stores" meets "store"; no numbers, no code words."""
    return {t.squashed[:5] for t in tokens(text) if len(t.squashed) > 3 and not t.protected}


def wrong_label(pw: PageWords, quote: str, box: Box, question: str) -> str | None:
    """The label of the row a lone number was read from, if another row is the one asked about.

    Args:
        pw (PageWords): The cited page.
        quote (str): The model's quote. Only a quote that is just a number is judged.
        box (Box): Where that number stands.
        question (str): The user's question.

    Returns:
        str | None: The row's own label when it shares no word with the question
            while another label in the same column does (every word of it, at
            least two). None when that isn't clear.
    """
    if not _is_value(quote):
        return None
    wanted = _stems(question)
    named = []  # (label text, its stems, its box), for every line that holds words
    for line in _lines(pw.words).values():
        text = " ".join(w.text for w in line)
        stems = _stems(_BRACKETS.sub(" ", text))
        if stems:
            named.append((text, stems, union(w.box for w in line)))
    mine = [n for n in named if same_row(n[2], box) and n[2][2] <= box[0] + PAD]
    if not mine:
        return None
    label, stems, place = max(mine, key=lambda n: n[2][2])  # the nearest one on the left
    if stems & wanted:
        return None
    numbers = [w.box for w in pw.words if _is_value(w.text)]
    for _, other, other_box in named:
        if len(other) >= 2 and other <= wanted and abs(other_box[0] - place[0]) <= SAME_COLUMN \
                and any(same_row(other_box, n) and n[0] >= other_box[2] for n in numbers):
            return label
    return None
