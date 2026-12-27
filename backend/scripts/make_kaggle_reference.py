"""
make_kaggle_reference.py
------------------------
Write eval/kaggle/reference_vectors.npz: a few pages of our own sample PDF and
two questions, each with the vectors the Jina API gave us.

The Kaggle notebook runs the same model from its open weights. Before its
numbers are trusted, it embeds these pages itself and compares: the vectors
must be almost identical (cosine close to 1). Everything comes from the cache,
so this makes no API calls.

Run from the repo root:
    python -m backend.scripts.make_kaggle_reference
"""

from pathlib import Path

import numpy as np

from backend.app.doc_store import index_pdf, load_store
from backend.app.embed_v4 import embed_page, embed_query, prepare_page_png, stats
from backend.app.search import maxsim

PAGES = (1, 2, 3)
QUESTIONS = ("What was SmartRetail's revenue in FY 2021?", "How many employees work in South India?")
_REPO = Path(__file__).resolve().parents[2]
SAMPLE_PDF = _REPO / "backend" / "data" / "vision_rag_5_page_test_document.pdf"
OUT = _REPO / "eval" / "kaggle" / "reference_vectors.npz"


def main() -> None:
    """Collect the cached vectors and write them, with the exact page images that were embedded."""
    store = load_store(index_pdf(SAMPLE_PDF))
    data = {"questions": np.array(QUESTIONS)}
    pages, questions = [], [embed_query(q) for q in QUESTIONS]
    for number in PAGES:
        image = store.page_image(number)
        pages.append(embed_page(image))
        data[f"page{number}_png"] = np.frombuffer(prepare_page_png(image), dtype=np.uint8)
        data[f"page{number}_single"] = pages[-1].single
    for i, question in enumerate(questions):
        data[f"question{i}_single"] = question.single
    # MaxSim of every question (row) against every page (column), to compare the 128-d vectors too.
    data["maxsim"] = np.array([[maxsim(q.multi, p.multi) for p in pages] for q in questions])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); Jina calls: {stats.api_calls}")


if __name__ == "__main__":
    main()
