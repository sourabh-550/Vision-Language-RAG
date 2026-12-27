"""
eval_text_baseline.py
---------------------
Text-only comparison for the report: does looking at page images find the right
page better than ordinary keyword search on the PDF's text?

  bm25        BM25 keyword ranking over each page's text layer (no AI at all)
  v4-maxsim   the real DocLens search (page images only, no text)

BM25 is the standard keyword-search formula: a page scores higher when it holds
more of the question's words, rare words count more, and long pages don't win
just by being long.

This module is a separate experiment. DocLens itself never searches text: the
text layer is read here only to build the thing we compare against. A scanned
PDF has no text layer, so there BM25 has nothing to search ("scan" in the
output is what is left: a random page order), while the image search sees the
same pages as before.

Run from the repo root (search embeddings are cached; no Groq calls):
    python -m backend.app.eval_text_baseline
    python -m backend.app.eval_text_baseline --questions eval/questions_checks.json
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .config import print_utf8
from .doc_store import file_sha256, index_pdf, load_store
from .embed_v4 import embed_query
from .eval_retrieval import METRICS, RESULTS_DIR, chance_scores, git_info, score_ranking, summarize
from .eval_set import DEFAULT_QUESTIONS, PDF_DIRS, EvalSetError, load_eval_set
from .quote_check import read_words
from .search import DEFAULT_CANDIDATES, rank

_REPO = Path(__file__).resolve().parent.parent.parent

METHODS = {"bm25": "BM25 on text", "v4-maxsim": "DocLens (page images)"}
# The usual BM25 constants. They were not tuned on our questions.
K1 = 1.5  # how fast repeating a word stops helping
B = 0.75  # how strongly long pages are held back

STOP_WORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its many much not of on or "
    "s that the their there this to was were what when where which who why will with".split())


def words_of(text: str) -> list[str]:
    """Split *text* into lower-case words and numbers ("1,450" becomes "1450"), without stop words."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [w for w in re.findall(r"\d+(?:\.\d+)?[a-z]*|[a-z]+\d*", text) if w not in STOP_WORDS]


def bm25_rank(question: str, pages: list[list[str]]) -> list[tuple[int, float]]:
    """Rank *pages* (each a list of words) for *question*.

    Returns:
        list[tuple[int, float]]: (page number from 1, score), best first; equal
            scores keep page order.
    """
    counts = [Counter(page) for page in pages]
    average = sum(len(page) for page in pages) / max(1, len(pages)) or 1.0
    scores = [0.0] * len(pages)
    for word in set(words_of(question)):
        holding = sum(1 for c in counts if word in c)
        rarity = math.log(1 + (len(pages) - holding + 0.5) / (holding + 0.5))
        for i, count in enumerate(counts):
            repeats = count[word]
            scores[i] += rarity * repeats * (K1 + 1) / (repeats + K1 * (1 - B + B * len(pages[i]) / average))
    order = sorted(range(len(pages)), key=lambda i: -scores[i])
    return [(i + 1, scores[i]) for i in order]


def run(questions_path: Path) -> dict:
    """Rank every question's pages with both methods and return all results."""
    eval_set = load_eval_set(questions_path, pdf_dirs=PDF_DIRS)
    stores, texts = {}, {}
    for name, pdf in eval_set.pdfs.items():
        stores[name] = load_store(index_pdf(pdf.path))
        texts[name] = [words_of(" ".join(w.text for w in read_words(pdf.path, page).words))
                       for page in range(1, pdf.page_count + 1)]

    records = []
    for q in eval_set.questions:
        images = rank(stores[q.pdf], embed_query(q.question), DEFAULT_CANDIDATES)
        rankings = {"bm25": [page for page, _ in bm25_rank(q.question, texts[q.pdf])],
                    "v4-maxsim": [r.page for r in images]}
        record = {"id": q.id, "pdf": q.pdf, "type": q.type, "question": q.question,
                  "expected_pages": list(q.expected_pages), "page_count": len(texts[q.pdf]),
                  "methods": {m: {"ranking": ranking} for m, ranking in rankings.items()}}
        if q.expected_pages:
            for method in METHODS:
                record["methods"][method].update(score_ranking(rankings[method], q.expected_pages))
            record["chance"] = chance_scores(record["page_count"], len(q.expected_pages))
        records.append(record)
    return {
        "kind": "text_baseline",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "questions_file": Path(questions_path).name,
        "questions_sha256": file_sha256(questions_path),
        "bm25": {"k1": K1, "b": B, "stop_words": len(STOP_WORDS)},
        "summary": {"overall": summarize(records), "by_pdf": summarize(records, "pdf", list(eval_set.pdfs)),
                    "by_type": summarize(records, "type")},
        "questions": records,
    }


def to_markdown(result: dict) -> str:
    """Return the comparison as Markdown tables."""
    lines = [f"# Keyword search on text against DocLens, {result['created_utc']}", "",
             f"Questions: `{result['questions_file']}`. BM25 k1 = {K1}, b = {B}. "
             "\"BM25, scanned copy\" is the same document without a text layer: nothing to search, so a random page order.",
             "", "| group | n | metric | " + " | ".join(METHODS.values()) + " | BM25, scanned copy |",
             "|---|---|---|" + "---|" * (len(METHODS) + 1)]
    for groups in result["summary"].values():
        for name, group in groups.items():
            for metric in METRICS:
                values = [group["methods"][m][metric] for m in METHODS] + [group["chance"][metric]]
                cells = [f"{v:.3f}" if metric == "mrr" else f"{100 * v:.0f}%" for v in values]
                lines.append(f"| {name} | {group['n']} | {metric} | " + " | ".join(cells) + " |")
    lines += ["", "| id | type | expected | " + " | ".join(f"{label}, top 3" for label in METHODS.values()) + " |",
              "|---|---|---|" + "---|" * len(METHODS)]
    for r in result["questions"]:
        if r["expected_pages"]:
            tops = [", ".join(map(str, r["methods"][m]["ranking"][:3])) for m in METHODS]
            lines.append(f"| {r['id']} | {r['type']} | {', '.join(map(str, r['expected_pages']))} | " + " | ".join(tops) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, print it and save it (exit 0), or print the problem (exit 1)."""
    parser = argparse.ArgumentParser(description="Compare keyword search on text with DocLens's image search.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="question file (default: eval/questions.json)")
    parser.add_argument("--no-save", action="store_true", help="print the tables but write no results files")
    args = parser.parse_args(argv)
    print_utf8()
    try:
        result = run(Path(args.questions))
    except (FileNotFoundError, EvalSetError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(to_markdown(result))
    if not args.no_save:
        stamp = datetime.fromisoformat(result["created_utc"]).strftime("%Y%m%d-%H%M%SZ")
        base = RESULTS_DIR / f"text_baseline_{stamp}"
        base.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        base.with_suffix(".md").write_text(to_markdown(result), encoding="utf-8", newline="\n")
        print(f"Saved {base.relative_to(_REPO).as_posix()}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
