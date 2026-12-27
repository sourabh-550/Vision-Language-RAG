"""
eval_retry.py
-------------
Does asking the model again help when it made up a quote? This compares the two
options for the app (setting ANSWER_RETRY):

  A  ask once more, with a note that names the quote and the page
  B  don't ask; show the warning

Only saved answers whose quote is not on the cited page can trigger a retry, so
only those are asked again: the first answers are reused from the checkpoints
and cost nothing. The second answers are saved at once in eval/runs/, so a
stopped run continues where it was.

The note follows the team rule in verify.retry_note: the model's own quote, the
page number, and that it wasn't found there. No text from the page.

Run from the repo root (about 6,500 Groq tokens per question):
    python -m backend.app.eval_retry --dry-run     # which questions, no Groq
    python -m backend.app.eval_retry
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .answer import Answer, AnswerError, Citation, DailyLimitError, Usage, answer
from .config import print_utf8
from .doc_store import load_store
from .eval_answers import RESULTS_DIR, RUNS_DIR, CheckpointError, _append_line, auto_verdict, read_checkpoint
from .eval_checks import SETS
from .eval_retrieval import git_info
from .eval_set import PDF_DIRS, EvalQuestion, load_eval_set
from .verify import _RANK, CHECK_RULE, CheckedAnswer, check_answer, retry_note

_REPO = Path(__file__).resolve().parent.parent.parent
CHECKPOINT = RUNS_DIR / "retry_qwen-qwen3.8-27b.jsonl"


@dataclass(frozen=True)
class PageToSend:
    """The two fields answer() needs from a search result."""

    page: int
    image: Path


@dataclass(frozen=True)
class Case:
    """One saved answer with a quote that is not on its page."""

    question: EvalQuestion
    pdf_path: Path
    record: dict  # the saved first answer
    checked: CheckedAnswer
    note: str


def saved_reply(record: dict) -> Answer:
    """Rebuild the model's reply from a checkpoint record."""
    a = record["answer"]
    return Answer(found=a["found"], answer=a["answer"], citations=[Citation(c["page"], c["quote"]) for c in a["citations"]],
                  pages_sent=record["pages_sent"], usage=Usage(), seconds=0, wait_seconds=0, attempts=a["attempts"],
                  provider=a["provider"], model=a["model"])


def find_cases(sets=SETS) -> tuple[list[Case], int]:
    """Return the answers that would trigger a retry, and how many answers were looked at."""
    cases, looked_at = [], 0
    for _, questions, checkpoint in sets:
        eval_set = load_eval_set(questions, pdf_dirs=PDF_DIRS)
        records = read_checkpoint(checkpoint)[1]
        for q in eval_set.questions:
            record = records.get(q.id)
            if not record or record["status"] != "answered":
                continue
            looked_at += 1
            pdf_path = eval_set.pdfs[q.pdf].path
            checked = check_answer(q.question, saved_reply(record), pdf_path)
            note = retry_note(checked) if checked.verdict == "doubtful" else None
            if note:
                cases.append(Case(q, pdf_path, record, checked, note))
    return cases, looked_at


def describe(q: EvalQuestion, reply: Answer, checked: CheckedAnswer) -> dict:
    """One answer as the user would see it, and whether it is right."""
    verdict = auto_verdict(q.expected_answer, "answered", checked.found, checked.answer)
    return {"answer": checked.answer, "found": checked.found, "right": verdict.verdict,
            "checks": checked.verdict, "reasons": [c.reason for c in checked.citations if c.reason],
            "quotes": [f"p{c.page}: {c.quote}" for c in reply.citations]}


def compare(case: Case, second: Answer) -> dict:
    """The first answer, the second one, and which of them the app would keep."""
    q = case.question
    rechecked = check_answer(q.question, second, case.pdf_path)
    keeps_second = _RANK[rechecked.verdict] < _RANK[case.checked.verdict]
    return {"id": q.id, "question": q.question, "expected": q.expected_answer, "note": case.note,
            "first": describe(q, saved_reply(case.record), case.checked), "second": describe(q, second, rechecked),
            "app_keeps": "second" if keeps_second else "first", "tokens": second.usage.total_tokens,
            "seconds": round(second.seconds, 1), "wait_seconds": round(second.wait_seconds, 1)}


def run(cases: list[Case], ask=answer, checkpoint: Path = CHECKPOINT) -> list[dict]:
    """Ask every case once more (saved second answers are reused) and compare."""
    saved = read_checkpoint(checkpoint)[1] if checkpoint.exists() else {}
    rows = []
    for case in cases:
        record = saved.get(case.question.id)
        if record is None or record["note"] != case.note:
            store = load_store(case.record["doc_id"])
            pages = [PageToSend(p, store.page_image(p)) for p in case.record["pages_sent"]]
            second = ask(case.question.question, pages, None, case.note)
            record = {"kind": "answer", "id": case.question.id, "note": case.note,
                      "asked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reply": asdict(second)}
            _append_line(checkpoint, record)
        reply = record["reply"]
        rows.append(compare(case, Answer(**{**reply, "citations": [Citation(**c) for c in reply["citations"]],
                                            "usage": Usage(**reply["usage"])})))
    return rows


def to_markdown(result: dict) -> str:
    """Return the comparison as a Markdown table."""
    def cell(a: dict) -> str:
        return f"{a['answer'] or '(not found)'} [{'; '.join(a['quotes']) or 'no quote'}] {a['right']}, checks: {a['checks']}"

    lines = [f"# Asking again after an invented quote, {result['created_utc']}", "",
             f"{len(result['cases'])} of {result['answers_looked_at']} saved answers had a quote that is not on its page. "
             f"Checks `{result['check_rule']}`.", "",
             "| id | expected | first answer | second answer | the app keeps | tokens |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['expected'] or '(not in the document)'} | {cell(r['first'])} | {cell(r['second'])} | "
              f"{r['app_keeps']} | {r['tokens']:,} |" for r in result["cases"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, print it and save it (exit 0), or print the problem (exit 1)."""
    parser = argparse.ArgumentParser(description="Measure whether a retry fixes answers with invented quotes.")
    parser.add_argument("--dry-run", action="store_true", help="only list the answers that would be asked again")
    args = parser.parse_args(argv)
    print_utf8()
    try:
        cases, looked_at = find_cases()
        print(f"{len(cases)} of {looked_at} saved answers have a quote that is not on its page.", file=sys.stderr)
        if args.dry_run:
            for case in cases:
                print(f"{case.question.id}: {case.checked.answer!r}\n  {case.note}")
            return 0
        rows = run(cases)
    except (FileNotFoundError, ValueError, CheckpointError, AnswerError, DailyLimitError) as e:
        print(f"Stopped: {e}", file=sys.stderr)
        return 1
    result = {"kind": "retry", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": git_info(),
              "check_rule": CHECK_RULE, "answers_looked_at": looked_at, "cases": rows}
    print(to_markdown(result))
    base = RESULTS_DIR / f"retry_{datetime.fromisoformat(result['created_utc']).strftime('%Y%m%d-%H%M%SZ')}"
    base.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    base.with_suffix(".md").write_text(to_markdown(result), encoding="utf-8", newline="\n")
    print(f"Saved {base.relative_to(_REPO).as_posix()}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
