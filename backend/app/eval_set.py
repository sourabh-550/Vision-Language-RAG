"""
eval_set.py
-----------
Load and check the hand-written evaluation questions (First real answer, task 8).

The questions live in ``eval/questions.json`` (copy ``eval/questions.template.json``
to start; ``eval/README.md`` explains every field). This module only reads and
checks that file. It makes no API calls and reads no PDF text: each PDF is
opened only to count its pages (``check_pdf``) and hashed to detect a changed file.

PDFs are named by bare file name and looked up in two folders, in this order:

  1. eval/pdfs/      third-party PDFs (gitignored; download them from source_url)
  2. backend/data/   the committed sample PDF

A name found in neither folder, or in both, is an error.

Run from the repo root:

  python -m backend.app.eval_set                       # checks eval/questions.json
  python -m backend.app.eval_set eval/questions.template.json

Prints a summary and exits 0, or lists every problem and exits 1.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import MissingConfigError
from .doc_store import PdfError, check_pdf, file_sha256

_REPO = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = _REPO / "eval"
EVAL_PDF_DIR = EVAL_DIR / "pdfs"
DATA_DIR = _REPO / "backend" / "data"
PDF_DIRS = (EVAL_PDF_DIR, DATA_DIR)  # search order
DEFAULT_QUESTIONS = EVAL_DIR / "questions.json"
TEMPLATE = EVAL_DIR / "questions.template.json"

# "chart" covers every visual element whose content is not plain running text or
# a table: bar/line/pie charts, diagrams, figures, attention maps.
QUESTION_TYPES = ("table", "chart", "text", "unanswerable")
TYPE_HELP = "table, chart (any visual element: charts, diagrams, figures, attention maps), text, unanswerable"

TOP_LEVEL_FIELDS = ("pdfs", "questions")
PDF_FIELDS = ("source_url", "sha256")
REQUIRED_QUESTION_FIELDS = ("id", "pdf", "question", "type", "expected_pages", "expected_answer")
OPTIONAL_QUESTION_FIELDS = ("note",)

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class EvalSetError(ValueError):
    """The question file has problems; ``.problems`` lists every one of them."""

    def __init__(self, path: str | os.PathLike, problems: list[str]):
        self.path = Path(path)
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"{self.path.name}: {len(self.problems)} problem(s):\n{lines}")


@dataclass(frozen=True)
class EvalPdf:
    """One PDF used by the evaluation set, after its checks passed."""

    name: str
    path: Path
    sha256: str
    source_url: str | None  # None: a PDF we made ourselves (the sample)
    page_count: int


@dataclass(frozen=True)
class EvalQuestion:
    """One hand-written test question."""

    id: str
    pdf: str
    question: str
    type: str
    expected_pages: tuple[int, ...]  # empty for unanswerable
    expected_answer: str  # "" for unanswerable
    note: str = ""


@dataclass(frozen=True)
class EvalSet:
    """A checked question file: its PDFs by name and its questions in file order."""

    pdfs: dict[str, EvalPdf]
    questions: list[EvalQuestion]


def find_pdf(name: str, dirs: tuple[Path, ...] = PDF_DIRS) -> Path:
    """Return the one path where PDF *name* is found among *dirs*.

    Raises:
        ValueError: If *name* is not a bare file name, or the file is in more
            than one folder (so a stale copy is never used by mistake).
        FileNotFoundError: If the file is in none of the folders.
    """
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"PDF name {name!r} must be a bare file name, without folders")
    matches = [d / name for d in dirs if (d / name).is_file()]
    if not matches:
        raise FileNotFoundError(f"{name} not found in {' or '.join(str(d) for d in dirs)}")
    if len(matches) > 1:
        raise ValueError(f"{name} is in more than one folder ({', '.join(str(m) for m in matches)}); keep only one copy")
    return matches[0]


def _check_pdf_entry(
    name: str, entry, dirs: tuple[Path, ...], problems: list[str], page_counts: dict[str, int]
) -> EvalPdf | None:
    """Check one ``pdfs`` entry; return an EvalPdf, or None after adding problems.

    Records the page count in *page_counts* as soon as the file is counted, even
    if another check (e.g. the hash) fails, so page ranges are still checked.
    """
    where = f"pdfs[{name!r}]"
    if not isinstance(entry, dict):
        problems.append(f"{where} must be an object with {', '.join(PDF_FIELDS)}")
        return None
    ok = True
    missing = [f for f in PDF_FIELDS if f not in entry]
    unknown = sorted(set(entry) - set(PDF_FIELDS))
    if missing:
        problems.append(f"{where} is missing {', '.join(missing)}")
        ok = False
    if unknown:
        problems.append(f"{where} has unknown field(s) {', '.join(unknown)} (allowed: {', '.join(PDF_FIELDS)})")
        ok = False

    url = entry.get("source_url")
    if "source_url" in entry and url is not None and not (
        isinstance(url, str) and url.startswith(("http://", "https://"))
    ):
        problems.append(f"{where}: source_url must be an http(s) URL, or null for a PDF we made ourselves")
        ok = False

    try:
        path = find_pdf(name, dirs)
    except FileNotFoundError as e:
        hint = f"; download it from {url} into {dirs[0]}" if isinstance(url, str) and url else ""
        problems.append(f"{where}: {e}{hint}")
        return None
    except ValueError as e:
        problems.append(f"{where}: {e}")
        return None

    try:
        page_count = check_pdf(path)
    except (PdfError, MissingConfigError) as e:
        problems.append(f"{where}: {e}")
        return None
    page_counts[name] = page_count

    actual = file_sha256(path)
    recorded = entry.get("sha256")
    if "sha256" in entry:
        if not isinstance(recorded, str) or not SHA256_PATTERN.match(recorded.lower()):
            problems.append(f"{where}: sha256 must be 64 hex characters; this file's SHA-256 is {actual}")
            ok = False
        elif recorded.lower() != actual:
            problems.append(
                f"{where}: file has changed: recorded sha256 {recorded.lower()}, file is {actual}. "
                "Re-download the original, or if the new file is intended, record the new hash "
                "and re-check every expected page and answer for it"
            )
            ok = False

    if not ok:
        return None
    return EvalPdf(name=name, path=path, sha256=actual, source_url=url, page_count=page_count)


def _check_question(
    index: int, item, pdf_names: set[str], page_counts: dict[str, int], problems: list[str]
) -> EvalQuestion | None:
    """Check one ``questions`` item; return an EvalQuestion, or None after adding problems."""
    where = f"questions[{index}]"
    if not isinstance(item, dict):
        problems.append(f"{where} must be an object")
        return None
    if isinstance(item.get("id"), str) and item["id"]:
        where = f"{where} (id {item['id']!r})"

    before = len(problems)
    missing = [f for f in REQUIRED_QUESTION_FIELDS if f not in item]
    allowed = REQUIRED_QUESTION_FIELDS + OPTIONAL_QUESTION_FIELDS
    unknown = sorted(set(item) - set(allowed))
    if missing:
        problems.append(f"{where} is missing {', '.join(missing)}")
    if unknown:
        problems.append(f"{where} has unknown field(s) {', '.join(unknown)} (allowed: {', '.join(allowed)})")

    qid = item.get("id")
    if "id" in item and not (isinstance(qid, str) and ID_PATTERN.match(qid)):
        problems.append(f"{where}: id must be non-empty and use only letters, digits, '-' and '_'")

    for field in ("question", "expected_answer", "note"):
        if field in item and not isinstance(item[field], str):
            problems.append(f"{where}: {field} must be a string")
    if isinstance(item.get("question"), str) and not item["question"].strip():
        problems.append(f"{where}: question is empty")

    pdf = item.get("pdf")
    if "pdf" in item and pdf not in pdf_names:
        problems.append(f"{where}: unknown PDF {pdf!r}; list it under pdfs first")

    qtype = item.get("type")
    if "type" in item and qtype not in QUESTION_TYPES:
        problems.append(f"{where}: type {qtype!r} is not one of {TYPE_HELP}")

    pages = item.get("expected_pages")
    if "expected_pages" in item:
        if not isinstance(pages, list):
            problems.append(f"{where}: expected_pages must be a list of page numbers, e.g. [2] or []")
        else:
            bad = [p for p in pages if isinstance(p, bool) or not isinstance(p, int)]
            if bad:
                problems.append(f"{where}: expected_pages must hold whole numbers, not {bad!r}")
            else:
                dupes = sorted(p for p, n in Counter(pages).items() if n > 1)
                if dupes:
                    problems.append(f"{where}: expected_pages repeats page(s) {dupes}")
                if pdf in page_counts:
                    count = page_counts[pdf]
                    out = [p for p in pages if not 1 <= p <= count]
                    if out:
                        problems.append(f"{where}: page(s) {out} out of range; {pdf} has pages 1-{count}")

    answer = item.get("expected_answer")
    if qtype == "unanswerable":
        if isinstance(pages, list) and pages:
            problems.append(f"{where}: an unanswerable question must have expected_pages []")
        if isinstance(answer, str) and answer:
            problems.append(f"{where}: an unanswerable question must have expected_answer \"\"")
    elif qtype in QUESTION_TYPES:
        if isinstance(pages, list) and not pages:
            problems.append(f"{where}: a {qtype} question needs at least one expected page")
        if isinstance(answer, str) and not answer.strip():
            problems.append(f"{where}: a {qtype} question needs a short expected_answer")

    if len(problems) > before:
        return None
    return EvalQuestion(
        id=qid,
        pdf=pdf,
        question=item["question"],
        type=qtype,
        expected_pages=tuple(pages),
        expected_answer=answer,
        note=item.get("note", ""),
    )


def load_eval_set(path: str | os.PathLike = DEFAULT_QUESTIONS, pdf_dirs: tuple[Path, ...] = PDF_DIRS) -> EvalSet:
    """Read a question file, check all of it, and return the checked EvalSet.

    Every problem is collected first, so one run shows everything to fix.

    Raises:
        FileNotFoundError: If the question file itself does not exist.
        EvalSetError: If the file has any problem; ``.problems`` lists them.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Question file not found: {path}. Start by copying {TEMPLATE.name}.")
    try:
        # utf-8-sig also accepts the BOM that Windows PowerShell and some editors write.
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise EvalSetError(path, [f"not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}"]) from None

    if not isinstance(data, dict):
        raise EvalSetError(path, ["the file must hold one object with pdfs and questions"])
    problems: list[str] = []
    missing = [f for f in TOP_LEVEL_FIELDS if f not in data]
    unknown = sorted(set(data) - set(TOP_LEVEL_FIELDS))
    if missing:
        problems.append(f"the file is missing {', '.join(missing)}")
    if unknown:
        problems.append(f"the file has unknown field(s) {', '.join(unknown)} (allowed: pdfs, questions)")

    raw_pdfs = data.get("pdfs", {})
    if not isinstance(raw_pdfs, dict):
        problems.append("pdfs must be an object mapping file name -> {source_url, sha256}")
        raw_pdfs = {}
    pdfs: dict[str, EvalPdf] = {}
    page_counts: dict[str, int] = {}
    for name, entry in raw_pdfs.items():
        checked = _check_pdf_entry(name, entry, pdf_dirs, problems, page_counts)
        if checked is not None:
            pdfs[name] = checked

    raw_questions = data.get("questions", [])
    if not isinstance(raw_questions, list):
        problems.append("questions must be a list")
        raw_questions = []
    elif "questions" in data and not raw_questions:
        problems.append("questions is empty")
    questions: list[EvalQuestion] = []
    for i, item in enumerate(raw_questions):
        checked = _check_question(i, item, set(raw_pdfs), page_counts, problems)
        if checked is not None:
            questions.append(checked)

    ids = Counter(item.get("id") for item in raw_questions if isinstance(item, dict) and isinstance(item.get("id"), str))
    for qid, n in sorted(ids.items()):
        if n > 1:
            problems.append(f"id {qid!r} is used {n} times; ids must be unique")

    if problems:
        raise EvalSetError(path, problems)
    return EvalSet(pdfs=pdfs, questions=questions)


def plural(count: int, word: str) -> str:
    """Return e.g. "1 PDF", "2 PDFs", "0 questions": add "s" unless *count* is 1."""
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def summary(eval_set: EvalSet) -> str:
    """Return a short report: each PDF with its folder, pages and question count, then counts per type."""
    per_pdf = Counter(q.pdf for q in eval_set.questions)
    per_type = Counter(q.type for q in eval_set.questions)
    lines = [f"OK: {plural(len(eval_set.questions), 'question')} on {plural(len(eval_set.pdfs), 'PDF')}"]
    for name, pdf in eval_set.pdfs.items():
        folder = pdf.path.parent.relative_to(_REPO) if pdf.path.is_relative_to(_REPO) else pdf.path.parent
        lines.append(
            f"  {name}: {plural(pdf.page_count, 'page')}, {plural(per_pdf[name], 'question')} ({folder.as_posix()}/)"
        )
    lines.append("  types: " + ", ".join(f"{t} {per_type[t]}" for t in QUESTION_TYPES))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Check a question file and print a summary (exit 0) or every problem (exit 1)."""
    parser = argparse.ArgumentParser(description="Check an evaluation question file.")
    parser.add_argument("file", nargs="?", default=str(DEFAULT_QUESTIONS), help="question file (default: eval/questions.json)")
    args = parser.parse_args(argv)
    try:
        eval_set = load_eval_set(args.file, pdf_dirs=PDF_DIRS)
    except (FileNotFoundError, EvalSetError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(summary(eval_set))
    return 0


if __name__ == "__main__":
    sys.exit(main())
