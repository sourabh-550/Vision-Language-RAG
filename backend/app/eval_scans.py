"""
eval_scans.py
-------------
Does DocLens still find the right page when the document is a scan?

The evaluation PDFs are clean digital files. Here every page image is made to
look like an office scan (grey, slightly tilted, blurred, noisy, unevenly lit,
saved as a low-quality JPEG) and searched with the same questions:

  clean   DocLens on the original page images
  scan    DocLens on the scan-like copies

A scan has no text layer, so plain keyword search is left with a random page
order ("chance"). Running OCR first would give it text again; that is not
measured here, because this project uses no OCR.

These are simulated scans, not pages from a real scanner. The settings in SCAN
were chosen before the first run and not changed afterwards.

Run from the repo root (Jina only, no Groq; a second run is all cache hits):
    python -m backend.app.eval_scans
"""

import argparse
import io
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .ask import check_settings
from .config import MissingConfigError, print_utf8, require
from .doc_store import file_sha256, index_pdf, load_store
from .embed_v4 import Embedding, embed_pages, embed_query, stats
from .eval_retrieval import METRICS, RESULTS_DIR, chance_scores, git_info, score_ranking, summarize
from .eval_set import EVAL_DIR, PDF_DIRS, EvalSetError, load_eval_set
from .search import DEFAULT_CANDIDATES, check_model, maxsim, rank

_REPO = Path(__file__).resolve().parent.parent.parent
SCANS_DIR = _REPO / "backend" / "data" / "eval_scans"  # gitignored

METHODS = {"clean": "DocLens, clean pages", "scan": "DocLens, scan-like pages"}
QUESTION_FILES = (EVAL_DIR / "questions.json", EVAL_DIR / "questions_checks.json")
JINA_SETTINGS = ("JINA_API_KEY", "JINA_EMBED_URL", "JINA_EMBED_MODEL")

SCAN = {
    "tilt_degrees": 1.5,  # every second page tilts the other way
    "blur_radius_px": 1.2,  # at 150 DPI
    "noise_sigma": 12,  # grey levels, out of 255
    "darkest_corner": 0.80,  # brightness there; the opposite corner is 1.0
    "jpeg_quality": 35,
}


def scan_like(page: Image.Image, seed: int, scan: dict = SCAN) -> Image.Image:
    """Return a copy of *page* that looks like an office scan. The same *seed* gives the same picture."""
    tilt = scan["tilt_degrees"] * (1 if seed % 2 else -1)
    grey = page.convert("L").rotate(tilt, resample=Image.Resampling.BICUBIC, fillcolor=255)
    grey = grey.filter(ImageFilter.GaussianBlur(scan["blur_radius_px"]))
    pixels = np.asarray(grey, dtype=np.float32)
    height, width = pixels.shape
    down, across = np.linspace(0, 1, height)[:, None], np.linspace(0, 1, width)[None, :]
    light = scan["darkest_corner"] + (1 - scan["darkest_corner"]) * (down + across) / 2
    noise = np.random.default_rng(seed).normal(0, scan["noise_sigma"], pixels.shape)
    result = Image.fromarray(np.clip(pixels * light + noise, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    result.save(buffer, format="JPEG", quality=scan["jpeg_quality"])
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def rank_pages(query: Embedding, pages: list[Embedding]) -> list[int]:
    """Page numbers, best MaxSim first.

    The app shortlists 20 pages with FAISS before MaxSim. ``run`` refuses longer
    documents, so here every page would pass that step and it can be left out.
    """
    scored = [(-maxsim(query.multi, p.multi), -float(query.single @ p.single), i) for i, p in enumerate(pages, start=1)]
    return [page for *_, page in sorted(scored)]


def run(question_files=QUESTION_FILES) -> dict:
    """Search clean and scan-like pages with every answerable question; return all results."""
    check_settings(JINA_SETTINGS)
    model = require("JINA_EMBED_MODEL")
    sets = [(Path(f), load_eval_set(f, pdf_dirs=PDF_DIRS)) for f in question_files]
    stores, scans = {}, {}
    for name, pdf in {n: p for _, s in sets for n, p in s.pdfs.items()}.items():
        store = stores[name] = load_store(index_pdf(pdf.path))
        check_model(store, model)
        if store.page_count > DEFAULT_CANDIDATES:
            raise ValueError(f"{name} has more than {DEFAULT_CANDIDATES} pages; rank_pages would differ from the app.")
        folder = SCANS_DIR / store.doc_id
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for page in range(1, store.page_count + 1):
            paths.append(folder / f"page_{page}.png")
            with Image.open(store.page_image(page)) as image:
                scan_like(image, seed=page).save(paths[-1])
        scans[name] = embed_pages(paths)

    records = []
    for path, eval_set in sets:
        for q in eval_set.questions:
            if not q.expected_pages:
                continue
            query, store = embed_query(q.question), stores[q.pdf]
            rankings = {"clean": [r.page for r in rank(store, query, DEFAULT_CANDIDATES)],
                        "scan": rank_pages(query, scans[q.pdf])}
            records.append({
                "id": q.id, "questions_file": path.name, "pdf": q.pdf, "type": q.type, "question": q.question,
                "expected_pages": list(q.expected_pages), "page_count": store.page_count,
                "methods": {m: {"ranking": r, **score_ranking(r, q.expected_pages)} for m, r in rankings.items()},
                "chance": chance_scores(store.page_count, len(q.expected_pages)),
            })
    return {
        "kind": "scans",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "questions_sha256": {path.name: file_sha256(path) for path, _ in sets},
        "model": model,
        "scan_settings": SCAN,
        "summary": {"overall": summarize(records), "by_questions_file": summarize(records, "questions_file"),
                    "by_pdf": summarize(records, "pdf"), "by_type": summarize(records, "type")},
        "questions": records,
        "jina_usage": {"api_calls": stats.api_calls, "cache_hits": stats.cache_hits, "tokens": stats.tokens},
    }


def to_markdown(result: dict) -> str:
    """Return the comparison as Markdown tables."""
    lines = [f"# Page search on scan-like pages, {result['created_utc']}", "",
             "Simulated scans, not pages from a real scanner. Settings: "
             + ", ".join(f"{k} {v}" for k, v in result["scan_settings"].items()) + ". "
             "Keyword search has no text on a scan, so it is left with a random page order (chance).", "",
             "| group | n | metric | " + " | ".join(METHODS.values()) + " | chance |",
             "|---|---|---|" + "---|" * (len(METHODS) + 1)]
    for groups in result["summary"].values():
        for name, group in groups.items():
            for metric in METRICS:
                cells = []
                for method in METHODS:
                    value = group["methods"][method][metric]
                    cells.append(f"{value:.3f}" if metric == "mrr" else f"{round(value * group['n'])} of {group['n']}")
                chance = group["chance"][metric]
                cells.append(f"{chance:.3f}" if metric == "mrr" else f"{100 * chance:.0f}%")
                lines.append(f"| {name} | {group['n']} | {metric} | " + " | ".join(cells) + " |")
    lines += ["", "| id | type | expected | " + " | ".join(f"{label}, top 3" for label in METHODS.values()) + " |",
              "|---|---|---|" + "---|" * len(METHODS)]
    for r in result["questions"]:
        tops = [", ".join(map(str, r["methods"][m]["ranking"][:3])) for m in METHODS]
        lines.append(f"| {r['id']} | {r['type']} | {', '.join(map(str, r['expected_pages']))} | " + " | ".join(tops) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, print it and save it (exit 0), or print the problem (exit 1)."""
    parser = argparse.ArgumentParser(description="Compare DocLens's page search on clean and scan-like pages.")
    parser.add_argument("--no-save", action="store_true", help="print the tables but write no results files")
    args = parser.parse_args(argv)
    print_utf8()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        result = run()
    except (FileNotFoundError, EvalSetError, MissingConfigError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(to_markdown(result))
    if not args.no_save:
        stamp = datetime.fromisoformat(result["created_utc"]).strftime("%Y%m%d-%H%M%SZ")
        base = RESULTS_DIR / f"scans_{stamp}"
        base.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        base.with_suffix(".md").write_text(to_markdown(result), encoding="utf-8", newline="\n")
        print(f"Saved {base.relative_to(_REPO).as_posix()}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
