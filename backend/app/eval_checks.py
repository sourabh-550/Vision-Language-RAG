"""
eval_checks.py
--------------
How good are DocLens's own checks? Runs the app's checks (verify.py) on the
answers an evaluation run already saved, so it costs no API calls.

Two questions are measured:

  1. Warnings. Of the wrong answers, how many does the app warn about (or turn
     into "not in the document")? Of the right answers, how many get a false
     alarm? The same is shown for the quote check alone, which is what the app
     would do without the row check, the period check and the not-found guard.

  2. Highlights. For the right answers, does the yellow highlight cover the
     place where the answer is printed? The true places were marked by eye in
     eval/evidence_boxes.json before looking at any highlight.

Both versions of the checks are measured. checks-v1 was fixed before any new
question was asked. checks-v2 was written after 14 of the 20 new answers were
in, so for v2 only the last six (LATE) are a fair test.

Run from the repo root:
    python -m backend.app.eval_checks
"""

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from .answer import Answer, Citation, Usage
from .config import print_utf8
from .eval_answers import CORRECT, JUDGMENTS_FILE, PENDING, CheckpointError, JudgmentsError, score_run
from .eval_retrieval import RESULTS_DIR, git_info
from .eval_set import EVAL_DIR, PDF_DIRS, EvalSetError, load_eval_set
from .verify import CHECKS_V1, CHECKS_V2, DOUBTFUL, INVENTED, LOOK, NOT_FOUND, QUOTE_RULE, VERDICTS, check_answer

EVIDENCE = EVAL_DIR / "evidence_boxes.json"
# (name, questions, saved answers). The checks were designed after seeing the errors in the first set,
# so only the second set is a fair test of them.
SETS = (
    ("first set", EVAL_DIR / "questions.json", EVAL_DIR / "runs" / "answers_qwen-qwen3.8-27b.jsonl"),
    ("new questions", EVAL_DIR / "questions_checks.json", EVAL_DIR / "runs" / "checks_qwen-qwen3.8-27b.jsonl"),
)
VERSIONS = (CHECKS_V1, CHECKS_V2)
LATE = ("chk-15", "chk-16", "chk-17", "chk-18", "chk-19", "chk-20")  # not answered yet when checks-v2 was written
COVERED = 0.5  # a highlight shows the answer if it covers at least this share of the marked place


def overlap(a, b) -> float:
    """Area shared by two boxes (x0, y0, x1, y1)."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def judge_highlight(citations, places) -> dict:
    """Compare the highlights of one answer with the marked *places* of its true answer.

    Returns:
        dict: ``boxes`` (how many highlights), ``covers`` (best share of a marked
            place that one highlight covers), ``shown`` (covers >= COVERED),
            ``iou`` (best shared area / total area of the two boxes, 1 = same box)
            and ``page_share`` (highlighted share of a page, all boxes together).
    """
    boxes = [(c.page, box) for c in citations for box in c.boxes]
    pairs = [(box, place["box"]) for page, box in boxes for place in places if place["page"] == page]
    covers = max((overlap(b, p) / area(p) for b, p in pairs), default=0.0)
    iou = max((overlap(b, p) / (area(b) + area(p) - overlap(b, p)) for b, p in pairs), default=0.0)
    return {"boxes": len(boxes), "covers": round(covers, 3), "shown": covers >= COVERED, "iou": round(iou, 3),
            "page_share": round(sum(area(b) for _, b in boxes), 5)}


def check_row(row: dict, pdf_path: Path, places: list[dict], version: str = CHECKS_V2) -> dict:
    """Run the app's checks on one scored answer and say what the user would have seen."""
    reply = Answer(found=bool(row["found"]), answer=row["answer"],
                   citations=[Citation(c["page"], c["quote"]) for c in row["citations"]],
                   pages_sent=row["pages_sent"], usage=Usage(), seconds=0, wait_seconds=0, attempts=1, provider="", model="")
    checked = check_answer(row["question"], reply, pdf_path, version)
    right_before = row["verdict"] == CORRECT
    right_after = right_before if checked.found else not row["expected_pages"]
    out = {
        "id": row["id"], "type": row["type"], "question": row["question"], "answer": row["answer"],
        "expected": row["expected_answer"], "right": right_before, "right_after_checks": right_after,
        "verdict": checked.verdict,
        "reasons": [c.reason for c in checked.citations if c.reason],
        # What the quote check alone would have flagged: no citation left that is on its page.
        "quote_check_alone": bool(checked.citations) and all(c.status == INVENTED for c in checked.citations),
    }
    if right_before and row["expected_pages"] and checked.found:
        out["highlight"] = judge_highlight(checked.citations, places)
    return out


def summarize(rows: list[dict]) -> dict:
    """Count warnings on wrong and right answers, and how well the highlights fit."""
    wrong = [r for r in rows if not r["right"]]
    right = [r for r in rows if r["right"]]
    marks = [r["highlight"] for r in rows if "highlight" in r]
    drawn = [m for m in marks if m["boxes"]]
    return {
        "answers": len(rows), "right": len(right), "wrong": len(wrong),
        "right_after_checks": sum(r["right_after_checks"] for r in rows),
        "verdicts": {kind: {v: sum(r["verdict"] == v for r in group) for v in VERDICTS}
                     for kind, group in (("right", right), ("wrong", wrong))},
        "wrong_warned": sum(r["verdict"] == DOUBTFUL for r in wrong),
        "wrong_corrected": sum(r["right_after_checks"] for r in wrong),
        "wrong_warned_by_quote_check_alone": sum(r["quote_check_alone"] for r in wrong),
        "right_warned": sum(r["verdict"] in (DOUBTFUL, NOT_FOUND) and not r["right_after_checks"] or
                            r["verdict"] == DOUBTFUL for r in right),
        "highlights": {
            "answers": len(marks), "drawn": len(drawn), "shown": sum(m["shown"] for m in marks),
            "median_iou": round(statistics.median(m["iou"] for m in drawn), 3) if drawn else None,
            "median_page_share": round(statistics.median(m["page_share"] for m in drawn), 5) if drawn else None,
        },
    }


def run() -> dict:
    """Check every saved answer of both question sets."""
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))["answers"]
    result = {"kind": "checks", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git": git_info(), "quote_rule": QUOTE_RULE, "covered_at": COVERED, "late": list(LATE), "sets": {}}
    for name, questions, checkpoint in SETS:
        eval_set = load_eval_set(questions, pdf_dirs=PDF_DIRS)
        scored = score_run(eval_set, list(eval_set.questions), checkpoint, JUDGMENTS_FILE, questions)
        if any(r["verdict"] == PENDING for r in scored["questions"]):
            raise CheckpointError(f"{name}: answers {scored['pending']} still need a judgment.")
        versions = {}
        for version in VERSIONS:
            rows = [check_row(r, eval_set.pdfs[r["pdf"]].path, evidence.get(r["id"], []), version) for r in scored["questions"]]
            versions[version] = {"summary": summarize(rows), "questions": rows}
            if late := [r for r in rows if r["id"] in LATE]:
                versions[version]["late_summary"] = summarize(late)
        result["sets"][name] = {"questions_file": questions.name, "missing": scored["missing"], "versions": versions}
    return result


def _summary_table(columns: list[tuple[str, dict]]) -> list[str]:
    """One column per (heading, summary)."""
    lines = {
        "answers (right / wrong)": lambda s: f"{s['answers']} ({s['right']} / {s['wrong']})",
        "right after the not-found guard": lambda s: str(s["right_after_checks"]),
        "wrong answers warned about": lambda s: f"**{s['wrong_warned']} of {s['wrong']}**",
        "wrong answers corrected to \"not found\"": lambda s: str(s["wrong_corrected"]),
        "wrong answers the quote check alone finds": lambda s: str(s["wrong_warned_by_quote_check_alone"]),
        "false alarms on right answers": lambda s: f"**{s['right_warned']} of {s['right']}**",
        "right answers marked \"look at the page\"": lambda s: str(s["verdicts"]["right"][LOOK]),
        "highlight covers the printed answer": lambda s: f"{s['highlights']['shown']} of {s['highlights']['answers']}",
    }
    return ["| | " + " | ".join(name for name, _ in columns) + " |", "|---|" + "---|" * len(columns)] + [
        f"| {label} | " + " | ".join(cell(s) for _, s in columns) + " |" for label, cell in lines.items()]


def _says(row: dict) -> str:
    covers = f", highlight {100 * row['highlight']['covers']:.0f}%" if "highlight" in row else ""
    return row["verdict"] + covers + (f": {' '.join(row['reasons'])}" if row["reasons"] else "")


def to_markdown(result: dict) -> str:
    """Return the results as Markdown: a summary per question set, then what each version says about each answer."""
    out = [f"# How good are the checks? {result['created_utc']}", "",
           f"`{CHECKS_V1}` was written after seeing the errors in the first set, and fixed before any new question was asked: "
           f"all new questions are a fair test of it. `{CHECKS_V2}` was written when the answers to {result['late'][0]} to "
           f"{result['late'][-1]} did not exist yet: only those are a fair test of it. Quote rule `{result['quote_rule']}`.", ""]
    for name, data in result["sets"].items():
        versions = data["versions"]
        out += [f"## {name} (`{data['questions_file']}`)", ""]
        if data["missing"]:
            out += [f"Not answered yet: {', '.join(data['missing'])}.", ""]
        columns = [(v, d["summary"]) for v, d in versions.items()]
        columns += [(f"{v}, late questions", d["late_summary"]) for v, d in versions.items() if "late_summary" in d]
        out += _summary_table(columns)
        out += ["", "| id | answer | expected | right? | " + " | ".join(versions) + " |", "|---|---|---|---|" + "---|" * len(versions)]
        for rows in zip(*(d["questions"] for d in versions.values())):
            r = rows[0]
            answer = r["answer"] if len(r["answer"]) <= 40 else r["answer"][:39] + "\u2026"
            out.append(f"| {r['id']} | {answer or '(not found)'} | {r['expected'] or '(not in the document)'} | "
                       f"{'yes' if r['right'] else '**no**'} | " + " | ".join(map(_says, rows)) + " |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Run, print and save (exit 0), or print the problem (exit 1)."""
    parser = argparse.ArgumentParser(description="Measure the app's checks and highlights on saved answers.")
    parser.add_argument("--no-save", action="store_true", help="print the results but write no files")
    args = parser.parse_args(argv)
    print_utf8()
    try:
        result = run()
    except (FileNotFoundError, EvalSetError, CheckpointError, JudgmentsError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    text = to_markdown(result)
    print(text)
    if not args.no_save:
        stamp = datetime.fromisoformat(result["created_utc"]).strftime("%Y%m%d-%H%M%SZ")
        (RESULTS_DIR / f"checks_{stamp}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        (RESULTS_DIR / f"checks_{stamp}.md").write_text(text, encoding="utf-8", newline="\n")
        print(f"Saved eval/results/checks_{stamp}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
