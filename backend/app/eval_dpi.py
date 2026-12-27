"""
eval_dpi.py
-----------
Would sharper page images help the page search?

The app renders pages at 150 DPI. This renders the evaluation PDFs again at
300 DPI, searches both versions with the same questions, and compares the page
vectors. Pages are shrunk to about 602,000 pixels before embedding (an A4 page
has that many at about 79 DPI), so little difference is expected.

It says nothing about the answer model, which gets the full-size images.

Run from the repo root (Jina only, no Groq; a second run is all cache hits):
    python -m backend.app.eval_dpi
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .ask import check_settings
from .config import MissingConfigError, print_utf8, require
from .doc_store import file_sha256, index_pdf, load_store
from .embed_v4 import embed_pages, embed_query, stats
from .eval_retrieval import METRICS, RESULTS_DIR, git_info, score_ranking
from .eval_scans import JINA_SETTINGS, QUESTION_FILES, rank_pages
from .eval_set import PDF_DIRS, EvalSetError, load_eval_set
from .pdf_to_image import convert_pdf_to_images
from .search import DEFAULT_CANDIDATES, check_model

_REPO = Path(__file__).resolve().parent.parent.parent
PAGES_DIR = _REPO / "backend" / "data" / "eval_dpi"  # gitignored
APP_DPI, SHARP_DPI = 150, 300


def run(question_files=QUESTION_FILES) -> dict:
    """Search both versions of every page with every answerable question; return all results."""
    check_settings(JINA_SETTINGS)
    model = require("JINA_EMBED_MODEL")
    sets = [load_eval_set(f, pdf_dirs=PDF_DIRS) for f in question_files]
    vectors, cosines = {}, {}
    for name, pdf in {n: p for s in sets for n, p in s.pdfs.items()}.items():
        store = load_store(index_pdf(pdf.path))
        check_model(store, model)
        if store.page_count > DEFAULT_CANDIDATES:
            raise ValueError(f"{name} has more than {DEFAULT_CANDIDATES} pages; rank_pages would differ from the app.")
        folder = PAGES_DIR / f"{store.doc_id}_{SHARP_DPI}"
        folder.mkdir(parents=True, exist_ok=True)
        app = embed_pages([store.page_image(p) for p in range(1, store.page_count + 1)])
        sharp = embed_pages(convert_pdf_to_images(str(pdf.path), str(folder), dpi=SHARP_DPI))
        vectors[name] = {APP_DPI: app, SHARP_DPI: sharp}
        cosines[name] = [round(float(a.single @ b.single), 4) for a, b in zip(app, sharp, strict=True)]

    questions = []
    for q in (q for s in sets for q in s.questions if q.expected_pages):
        query = embed_query(q.question)
        rankings = {dpi: rank_pages(query, pages) for dpi, pages in vectors[q.pdf].items()}
        questions.append({"id": q.id, "expected_pages": list(q.expected_pages),
                          "dpi": {str(d): {"ranking": r, **score_ranking(r, q.expected_pages)} for d, r in rankings.items()}})
    return {
        "kind": "dpi", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": git_info(),
        "questions_sha256": {Path(f).name: file_sha256(f) for f in question_files}, "model": model,
        "summary": {str(d): {m: sum(q["dpi"][str(d)]["rr" if m == "mrr" else m] for q in questions) / len(questions) for m in METRICS}
                    for d in (APP_DPI, SHARP_DPI)},
        "page_vector_cosine": cosines, "questions": questions,
        "jina_usage": {"api_calls": stats.api_calls, "cache_hits": stats.cache_hits, "tokens": stats.tokens},
    }


def to_markdown(result: dict) -> str:
    """Return the comparison as Markdown."""
    n, every = len(result["questions"]), [c for page in result["page_vector_cosine"].values() for c in page]
    changed = [q["id"] for q in result["questions"] if len({tuple(d["ranking"][:3]) for d in q["dpi"].values()}) > 1]
    lines = [f"# Page search at {APP_DPI} and {SHARP_DPI} DPI, {result['created_utc']}", "",
             "| rendered at | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for dpi, scores in result["summary"].items():
        lines.append(f"| {dpi} DPI | " + " | ".join(
            f"{scores[m]:.3f}" if m == "mrr" else f"{round(scores[m] * n)} of {n}" for m in METRICS) + " |")
    lines += ["", f"Cosine between the two vectors of a page: lowest {min(every):.4f}, average {sum(every) / len(every):.4f} "
              f"({len(every)} pages).", "", f"Questions whose top 3 changed: {', '.join(changed) or 'none'}."]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run the comparison, print and save it (exit 0), or print the problem (exit 1)."""
    print_utf8()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        result = run()
    except (FileNotFoundError, EvalSetError, MissingConfigError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(to_markdown(result))
    base = RESULTS_DIR / f"dpi_{datetime.fromisoformat(result['created_utc']).strftime('%Y%m%d-%H%M%SZ')}"
    base.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    base.with_suffix(".md").write_text(to_markdown(result), encoding="utf-8", newline="\n")
    print(f"Saved {base.relative_to(_REPO).as_posix()}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
