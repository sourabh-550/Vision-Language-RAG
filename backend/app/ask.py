"""
ask.py
------
Ask questions about one PDF from the command line (First real answer, task 7).

  check_pdf -> index_pdf (instant if already indexed) -> search -> answer -> check -> print

Run from the repo root:

  python -m backend.app.ask --pdf <path> "question"
  python -m backend.app.ask --pdf <path> --interactive

Options: --top-k N (1-3, default 3), --no-rerank (stage-1 order only),
--show-scores (print the search table), --json (one JSON object on stdout,
for scripts; not with --interactive).

Known problems (missing file, not a PDF, too many pages, missing settings,
a rejected API key, Groq's daily limit, an answer that stays invalid) print
"Error: ..." on stderr and exit with code 1. Anything else still shows its
traceback, so real bugs stay visible.
"""

import argparse
import dataclasses
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .answer import MAX_PAGES, Answer, AnswerError, DailyLimitError, answer, get_provider
from .config import MissingConfigError, require
from .doc_store import PdfError, check_pdf, index_pdf
from .embed_v4 import stats
from .ratelimit import ApiError, RetriesExhaustedError
from .search import DEFAULT_TOP_K, SearchResult, search
from .verify import CONFIRMED, DOUBTFUL, LOOK, NOT_FOUND, PARTLY, CheckedAnswer, check_answer

# Everything a run can need: Jina for the pages and the question, Groq for the answer.
REQUIRED_SETTINGS = (
    "JINA_API_KEY",
    "JINA_EMBED_URL",
    "JINA_EMBED_MODEL",
    "GROQ_API_KEY",
    "GROQ_API_URL",
    "GROQ_VLM_MODEL",
)
EXIT_WORDS = {"exit", "quit"}

# What each verdict of verify.py means, in one line.
VERDICT_TEXT = {
    CONFIRMED: "passed: every quote is on its page",
    PARTLY: "partly passed",
    LOOK: "can't be checked automatically",
    DOUBTFUL: "DOUBTFUL, look at the page",
    NOT_FOUND: "the model said the document doesn't state it",
}


@dataclass
class Document:
    """The PDF being asked about, after checking and indexing."""

    path: Path
    doc_id: str
    page_count: int
    index_seconds: float


@dataclass
class Outcome:
    """Everything about one answered question."""

    question: str
    results: list[SearchResult]  # the search pages, best first
    answer: Answer
    checked: CheckedAnswer  # the same answer after the checks of verify.py
    search_seconds: float
    answer_seconds: float
    jina_calls: int  # Jina API calls made for this question (0 when the question was cached)
    jina_tokens: int


# --------------------------------------------------------------------------
# Arguments and checks
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (kept separate so ``--help`` and the tests share it)."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.app.ask",
        description="Answer a question about a PDF from its page images, with page citations.",
    )
    parser.add_argument("question", nargs="?", help="the question (leave out with --interactive)")
    parser.add_argument("--pdf", required=True, type=Path, help="path to the PDF")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="index once, then keep asking questions until you type 'exit'")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"pages to send to the answer model, 1-{MAX_PAGES} (default {DEFAULT_TOP_K})")
    parser.add_argument("--no-rerank", dest="rerank", action="store_false",
                        help="skip the MaxSim rerank and use the FAISS order only")
    parser.add_argument("--show-scores", action="store_true", help="print the FAISS and MaxSim scores")
    parser.add_argument("--json", dest="as_json", action="store_true",
                        help="print the full result as one JSON object (not with --interactive)")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line; exit with code 2 and a usage message if it is wrong.

    Args:
        argv (list[str] | None): The arguments; None means ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: question, pdf, interactive, top_k, rerank, show_scores, as_json.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.interactive and args.question is not None:
        parser.error("give either a question or --interactive, not both")
    if not args.interactive:
        if args.question is None:
            parser.error("a question is required (or use --interactive)")
        if not args.question.strip():
            parser.error("the question is empty")
    if not 1 <= args.top_k <= MAX_PAGES:
        parser.error(f"--top-k must be between 1 and {MAX_PAGES} "
                     f"(the answer model takes at most {MAX_PAGES} page images)")
    if args.as_json and args.interactive:
        parser.error("--json cannot be combined with --interactive")
    return args


def check_settings(names: tuple[str, ...] = REQUIRED_SETTINGS) -> None:
    """Check that every setting a run needs is in backend/.env, before any work starts.

    Raises:
        MissingConfigError: Naming every missing setting at once (never any values).
    """
    missing = []
    for name in names:
        try:
            require(name)
        except MissingConfigError:
            missing.append(name)
    if missing:
        raise MissingConfigError(
            f"Missing settings in backend/.env: {', '.join(missing)}.\n"
            "  See backend/.env.example for the expected names and format."
        )


def friendly_error(error: BaseException) -> str | None:
    """Return a short message for a known, expected problem, or None for anything else.

    Known problems: a missing file, a bad or too-long PDF, missing settings,
    Groq's daily limit, an answer that stayed invalid after its retry, and an
    API key the service rejected (HTTP 401 / 403).
    """
    if isinstance(error, (FileNotFoundError, PdfError, MissingConfigError, DailyLimitError, AnswerError)):
        return str(error)
    if isinstance(error, ApiError) and error.status in (401, 403):
        service = str(error).split(" API ")[0]  # ApiError messages start with "<service> API rejected..."
        return (f"{service} rejected the API key (HTTP {error.status}). "
                f"Check {service.upper()}_API_KEY in backend/.env.")
    return None


# --------------------------------------------------------------------------
# Asking
# --------------------------------------------------------------------------

def status(message: str, quiet: bool) -> None:
    """Print a progress line on stderr (so stdout holds only the result), unless *quiet*."""
    if not quiet:
        print(message, file=sys.stderr, flush=True)


def open_document(pdf: Path, quiet: bool) -> Document:
    """Check the PDF and the settings, then index it (instant when already indexed).

    Raises:
        FileNotFoundError, PdfError: From ``check_pdf``, before any work is done.
        MissingConfigError: From ``check_settings``.
    """
    page_count = check_pdf(pdf)
    check_settings()
    status(f"Indexing {pdf.name} ({page_count} pages; instant if already indexed)...", quiet)
    t0 = time.monotonic()
    doc_id = index_pdf(pdf)
    return Document(path=pdf, doc_id=doc_id, page_count=page_count, index_seconds=time.monotonic() - t0)


def ask_one(doc: Document, question: str, top_k: int, rerank: bool, quiet: bool) -> Outcome:
    """Search *doc* for *question*, ask the answer model about the top pages, and time both."""
    calls0, tokens0 = stats.api_calls, stats.tokens
    t0 = time.monotonic()
    results = search(doc.doc_id, question, top_k=top_k, rerank=rerank)
    search_seconds = time.monotonic() - t0

    status(f"Asking {get_provider().model} (this can wait up to a minute for Groq's per-minute limit)...", quiet)
    t0 = time.monotonic()
    reply = answer(question, results)
    return Outcome(
        question=question,
        results=results,
        answer=reply,
        checked=check_answer(question, reply, doc.path),
        search_seconds=search_seconds,
        answer_seconds=time.monotonic() - t0,
        jina_calls=stats.api_calls - calls0,
        jina_tokens=stats.tokens - tokens0,
    )


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def format_header(doc: Document) -> str:
    """One line naming the document: file name, page count and doc_id."""
    return f"Document : {doc.path.name} ({doc.page_count} pages, doc {doc.doc_id})"


def format_scores(results: list[SearchResult], rerank: bool) -> str:
    """The search table: rank, page, FAISS score and rank, MaxSim and MaxSim per query token."""
    order = "ordered by MaxSim" if rerank else "FAISS order, no rerank"
    lines = [f"Search   : top {len(results)} pages, {order}",
             "           rank  page   faiss  faiss_rank   maxsim  per_token"]
    for i, r in enumerate(results, start=1):
        lines.append(f"           {i:>4}  {r.page:>4}  {r.faiss_score:.4f}  {r.faiss_rank:>10}  "
                     f"{r.maxsim:7.3f}  {r.maxsim_per_token:9.4f}")
    return "\n".join(lines)


def format_outcome(outcome: Outcome, rerank: bool, show_scores: bool, index_seconds: float | None = None) -> str:
    """The human-readable result of one question.

    Args:
        outcome (Outcome): The answered question.
        rerank (bool): Whether MaxSim reranking was used (shown on the "Sent" line).
        show_scores (bool): Include the search table.
        index_seconds (float | None): Indexing time to include in the total;
            None in interactive mode, where indexing happened once up front.

    Returns:
        str: Several lines, ready to print.
    """
    a = outcome.answer
    lines = [f"Question : {outcome.question}"]
    if show_scores:
        lines.append(format_scores(outcome.results, rerank))
    if a.found:
        lines.append(f"Answer   : {a.answer}")
        for i, c in enumerate(a.citations):
            lines.append(f"{'Cited' if i == 0 else '':<9}: page {c.page}: \"{c.quote}\"")
        lines.append(f"Check    : {VERDICT_TEXT[outcome.checked.verdict]}")
        lines += [f"         : {c.reason}" for c in outcome.checked.citations if c.reason]
    else:
        lines.append(f"Answer   : Not found in the pages searched ({', '.join(map(str, a.pages_sent))}).")
    method = "v4 + MaxSim" if rerank else "v4 single, no rerank"
    lines.append(f"Sent     : pages {', '.join(map(str, a.pages_sent))} ({method})")

    parts = [] if index_seconds is None else [f"index {index_seconds:.1f} s"]
    parts += [f"search {outcome.search_seconds:.1f} s",
              f"answer {outcome.answer_seconds:.1f} s incl. {a.wait_seconds:.1f} s rate-limit wait"]
    total = (index_seconds or 0.0) + outcome.search_seconds + outcome.answer_seconds
    lines.append(f"Time     : {total:.1f} s ({', '.join(parts)})")

    attempts = "1 attempt" if a.attempts == 1 else f"{a.attempts} attempts"
    jina = ("Jina 0 tokens (question cached)" if outcome.jina_calls == 0
            else f"Jina {outcome.jina_tokens:,} tokens ({outcome.jina_calls} API calls)")
    lines.append(f"Tokens   : Groq {a.usage.total_tokens:,} ({attempts}) | {jina}")
    return "\n".join(lines)


def search_result_dict(result: SearchResult) -> dict:
    """One search result as plain JSON values (the image path becomes a string)."""
    row = dataclasses.asdict(result)
    row["image"] = str(result.image)
    return row


def to_json(doc: Document, outcome: Outcome, top_k: int, rerank: bool, total_seconds: float) -> dict:
    """The full result of one question as a JSON-ready dict (the shape printed by --json)."""
    return {
        "pdf": str(doc.path),
        "doc_id": doc.doc_id,
        "page_count": doc.page_count,
        "question": outcome.question,
        "top_k": top_k,
        "rerank": rerank,
        "search": [search_result_dict(r) for r in outcome.results],
        "answer": dataclasses.asdict(outcome.answer),
        "checked": dataclasses.asdict(outcome.checked),
        "timing": {
            "index": round(doc.index_seconds, 3),
            "search": round(outcome.search_seconds, 3),
            "answer": round(outcome.answer_seconds, 3),
            "total": round(total_seconds, 3),
        },
    }


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def interactive(doc: Document, args: argparse.Namespace) -> int:
    """Keep asking questions about *doc* until the user types exit (or quit, Ctrl+C, end of input).

    The answer provider and its pacer are shared by every question in this
    process, so a second question within the same minute waits correctly.
    A question whose answer fails (invalid reply, API error, or every HTTP try
    failed) is reported and the loop goes on; the daily Groq limit ends the
    session, because it will not come back soon.

    Returns:
        int: The exit code (0, or 1 after the daily limit).
    """
    print(format_header(doc))
    while True:
        try:
            question = input("\nQuestion (type 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in EXIT_WORDS:
            return 0
        try:
            outcome = ask_one(doc, question, args.top_k, args.rerank, quiet=False)
        except DailyLimitError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        except (AnswerError, ApiError, RetriesExhaustedError) as e:
            print(f"Error: {friendly_error(e) or e}", file=sys.stderr)
            continue
        print(format_outcome(outcome, args.rerank, args.show_scores))


def run(args: argparse.Namespace) -> int:
    """Check and index the PDF, then answer one question or start the interactive loop."""
    t0 = time.monotonic()
    doc = open_document(args.pdf, quiet=args.as_json)
    if args.interactive:
        return interactive(doc, args)
    outcome = ask_one(doc, args.question, args.top_k, args.rerank, quiet=args.as_json)
    if args.as_json:
        print(json.dumps(to_json(doc, outcome, args.top_k, args.rerank, time.monotonic() - t0), indent=2))
    else:
        print(format_header(doc))
        print(format_outcome(outcome, args.rerank, args.show_scores, doc.index_seconds))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point: parse the arguments, run, and turn known problems into one-line errors.

    Returns:
        int: The exit code: 0 on success (an answer of "not found" included),
            1 for a known problem, 130 when stopped with Ctrl+C. Wrong
            arguments exit with 2 from argparse.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s", stream=sys.stderr)
    for stream in (sys.stdout, sys.stderr):
        # Quotes can hold characters such as "■" that a Windows code page cannot print.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except Exception as e:
        message = friendly_error(e)
        if message is None:
            raise
        print(f"Error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
