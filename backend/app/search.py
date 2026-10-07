"""
search.py
---------
Two-stage page search for one document (First real answer, task 4).

  Stage 1: embed the question, search the document's FAISS index
           (IndexFlatIP on normalized single vectors = cosine similarity)
           and keep the top min(candidates, page_count) pages.
  Stage 2: rerank those candidates by MaxSim on the multi-vectors and keep
           the top_k.

``search(..., rerank=False)`` returns the stage-1 order instead, so the
"v4 single" and "v4 + MaxSim" rankings can be compared on the same question.

Every result carries both scores, plus MaxSim divided by the number of query
tokens (``maxsim_per_token``, the average best match per question word, at
most 1.0), which the planned "not found" guard will use.
"""

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import require
from .doc_store import DOCS_DIR, DocStore, index_pdf, load_store, position_to_page
from .embed_v4 import Embedding, embed_query, stats

log = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent

DEFAULT_TOP_K = 3
DEFAULT_CANDIDATES = 20


class ModelMismatchError(RuntimeError):
    """Raised when the question would be embedded with a different model than the pages."""


@dataclass
class SearchResult:
    """One page found by ``search``."""

    page: int  # 1-based page number
    image: Path  # absolute path of the page image
    faiss_score: float  # stage 1: cosine of the single vectors
    faiss_rank: int  # 1-based position in the stage-1 order
    maxsim: float  # stage 2: sum over query tokens of the best page match
    maxsim_per_token: float  # maxsim / number of query tokens


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def maxsim(query_multi: np.ndarray, page_multi: np.ndarray) -> float:
    """Return the MaxSim score of one page for one question.

    For each query token vector, take its highest dot product with any of the
    page's token vectors, then add those maxima up. With normalized vectors
    each maximum is a cosine (at most 1), so the score is at most the number
    of query tokens.

    Args:
        query_multi (np.ndarray): (Q, D) query token vectors.
        page_multi (np.ndarray): (P, D) page token vectors.

    Returns:
        float: The MaxSim score.

    Raises:
        ValueError: If either array is not 2-D, is empty, or the widths differ.
    """
    q = np.asarray(query_multi, dtype=np.float32)
    p = np.asarray(page_multi, dtype=np.float32)
    if q.ndim != 2 or p.ndim != 2:
        raise ValueError(f"MaxSim needs 2-D arrays, got shapes {q.shape} and {p.shape}.")
    if q.shape[0] == 0 or p.shape[0] == 0:
        raise ValueError("MaxSim needs at least one query vector and one page vector.")
    if q.shape[1] != p.shape[1]:
        raise ValueError(f"Vector widths differ: query {q.shape[1]}, page {p.shape[1]}.")
    return float((q @ p.T).max(axis=1).sum())


def check_model(store: DocStore, model: str) -> None:
    """Refuse to search *store* with questions embedded by a different *model*.

    Vectors from two different models live in unrelated spaces, so comparing
    them gives meaningless scores rather than an error. This turns that into
    a clear error.

    Raises:
        ModelMismatchError: If the store's meta.json names another model.
    """
    stored = store.meta.get("model")
    if stored != model:
        raise ModelMismatchError(
            f"Document {store.doc_id} was indexed with {stored!r}, but questions are embedded "
            f"with {model!r} (JINA_EMBED_MODEL). Re-index the document with {model!r} first."
        )


def faiss_candidates(store: DocStore, query_single: np.ndarray, n: int) -> list[tuple[int, float]]:
    """Stage 1: the top min(n, page_count) pages by cosine of the single vectors.

    Args:
        store (DocStore): The loaded document.
        query_single (np.ndarray): (2048,) normalized question vector.
        n (int): How many candidates to keep.

    Returns:
        list[tuple[int, float]]: (page, score) pairs, best first. Equal scores
            are ordered by page number, so the order never depends on chance.
    """
    k = min(n, store.page_count)
    query = np.asarray(query_single, dtype=np.float32).reshape(1, -1)
    scores, positions = store.index.search(query, k)
    found = [(position_to_page(int(pos)), float(score)) for pos, score in zip(positions[0], scores[0]) if pos >= 0]
    return sorted(found, key=lambda item: (-item[1], item[0]))


def rank(store: DocStore, query: Embedding, candidates: int = DEFAULT_CANDIDATES, rerank: bool = True) -> list[SearchResult]:
    """Rank the candidate pages for an already-embedded question (no API call).

    Both scores are computed for every candidate. With ``rerank=True`` the
    list is sorted by MaxSim (ties: higher FAISS score first, then lower page
    number); with ``rerank=False`` it keeps the stage-1 order.

    Args:
        store (DocStore): The loaded document.
        query (Embedding): The question's single vector and multi-vectors.
        candidates (int): How many stage-1 pages to score.
        rerank (bool): Sort by MaxSim (True) or keep the FAISS order (False).

    Returns:
        list[SearchResult]: Every candidate, best first.
    """
    query_tokens = query.multi.shape[0]
    results = []
    for faiss_rank, (page, score) in enumerate(faiss_candidates(store, query.single, candidates), start=1):
        page_score = maxsim(query.multi, store.page_multi(page))
        results.append(SearchResult(
            page=page,
            image=store.page_image(page),
            faiss_score=score,
            faiss_rank=faiss_rank,
            maxsim=page_score,
            maxsim_per_token=page_score / query_tokens,
        ))
    if rerank:
        results.sort(key=lambda r: (-r.maxsim, -r.faiss_score, r.page))
    return results


def search(
    doc_id: str,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    candidates: int = DEFAULT_CANDIDATES,
    rerank: bool = True,
    docs_dir: Path = DOCS_DIR,
) -> list[SearchResult]:
    """Find the pages of document *doc_id* that best match *question*.

    Loads the store, checks the model, embeds the question (cached), then
    runs ``rank``. ``rerank=False`` gives the stage-1-only ranking ("v4
    single"); the default gives "v4 + MaxSim".

    Args:
        doc_id (str): The 12-character document ID from ``index_pdf``.
        question (str): The user's question.
        top_k (int): How many pages to return.
        candidates (int): How many stage-1 pages to rerank (at least top_k).
        rerank (bool): Rerank by MaxSim (True) or not (False).
        docs_dir (Path): Folder holding all documents.

    Returns:
        list[SearchResult]: At most top_k pages, best first.

    Raises:
        ValueError: If top_k < 1, candidates < top_k, or the question is empty.
        StoreError: If the document is not indexed or its folder is broken.
        ModelMismatchError: If the document was indexed with another model.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}.")
    if candidates < top_k:
        raise ValueError(f"candidates ({candidates}) must be at least top_k ({top_k}).")
    store = load_store(doc_id, docs_dir)
    check_model(store, require("JINA_EMBED_MODEL"))  # before embedding, so a mismatch costs no tokens
    query = embed_query(question)
    return rank(store, query, candidates, rerank)[:top_k]


if __name__ == "__main__":
    # Smoke run: index the sample PDF (cached, 0 tokens), then search it with
    # three answerable questions and one whose answer is not in the document.
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)

    QUESTIONS = [
        ("What was SmartRetail's revenue in FY 2021?", "page 2 (bar chart only)"),
        ("How many employees work in South India?", "page 3"),
        ("What is the projected net profit for FY 2026?", "page 5"),
        ("What is SmartRetail's market share in Europe?", "not in the document"),
    ]

    pdf_files = sorted((_BASE / "data").glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"ERROR: No PDF found in {_BASE / 'data'}")

    t_start = time.time()
    doc_id = index_pdf(pdf_files[0])
    store = load_store(doc_id)
    check_model(store, require("JINA_EMBED_MODEL"))
    print("=" * 72)
    print(f"Search | {pdf_files[0].name} | doc {doc_id} | {store.page_count} pages")
    print("=" * 72)

    def show(title: str, results: list[SearchResult]) -> None:
        print(f"  {title}")
        print("    rank  page  faiss   faiss_rank  maxsim   per_token")
        for i, r in enumerate(results, start=1):
            print(f"    {i:>4}  {r.page:>4}  {r.faiss_score:.4f}  {r.faiss_rank:>10}  {r.maxsim:7.3f}  {r.maxsim_per_token:.4f}")

    summary = []
    for question, expected in QUESTIONS:
        query = embed_query(question)
        stage1 = rank(store, query, DEFAULT_CANDIDATES, rerank=False)
        reranked = rank(store, query, DEFAULT_CANDIDATES, rerank=True)
        print(f"\nQ: {question}")
        print(f"   expected: {expected} | query tokens: {query.multi.shape[0]}")
        show("Stage 1 only (v4 single):", stage1)
        show("After MaxSim (v4 + MaxSim):", reranked)
        summary.append((question, expected, stage1[0].page, reranked[0]))

    print("\n" + "=" * 72)
    print("Top page per question (after MaxSim):")
    print("  per_token  top  stage1_top  expected                 question")
    for question, expected, stage1_top, top in summary:
        print(f"  {top.maxsim_per_token:9.4f}  {top.page:>3}  {stage1_top:>10}  {expected:<23}  {question}")
    print(f"\n  API calls: {stats.api_calls} | cache hits: {stats.cache_hits} | "
          f"tokens: {stats.tokens:,} | time: {time.time() - t_start:.1f}s")
    print("=" * 72)
