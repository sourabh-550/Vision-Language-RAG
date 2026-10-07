"""Unit tests for backend/app/search.py. None of them call the API or need a key.

Stores are built with save_store from hand-made vectors (mostly one-hot, so
every score is easy to work out by hand), and embed_query is replaced by a
function that returns a hand-made question.

Run from the repo root:
    python -m pytest backend/tests
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app import search as search_mod
from backend.app.doc_store import SOURCE_PDF, doc_dir, load_store, page_image_name, position_to_page, save_store
from backend.app.embed_v4 import MULTI_DIM, SINGLE_DIM, Embedding, l2_normalize
from backend.app.search import ModelMismatchError, check_model, faiss_candidates, maxsim, rank, search

DOC_ID = "abc123def456"
MODEL = "test-model"


def unit(dim: int, *hot: int) -> np.ndarray:
    """A length-1 vector of width *dim* with equal weight on the *hot* positions."""
    v = np.zeros(dim, dtype=np.float32)
    v[list(hot)] = 1.0
    return l2_normalize(v)


def rows(*hots: int | tuple[int, ...]) -> np.ndarray:
    """A (len(hots), MULTI_DIM) matrix; row i is unit(MULTI_DIM, *hots[i])."""
    return np.stack([unit(MULTI_DIM, *(h if isinstance(h, tuple) else (h,))) for h in hots])


def make_store(docs_dir: Path, embeddings: list[Embedding]):
    """Write a complete store for DOC_ID with one tiny page per embedding and load it."""
    folder = doc_dir(DOC_ID, docs_dir)
    (folder / "pages").mkdir(parents=True)
    (folder / SOURCE_PDF).write_bytes(b"%PDF-1.7 fake bytes")
    for i in range(len(embeddings)):
        Image.new("RGB", (20, 28), "white").save(folder / page_image_name(position_to_page(i)))
    save_store(folder, embeddings, {
        "doc_id": DOC_ID,
        "pdf_sha256": DOC_ID + "0" * 52,
        "source_file": "test.pdf",
        "model": MODEL,
        "dpi": 150,
    })
    return load_store(DOC_ID, docs_dir)


def use_query(monkeypatch, query: Embedding, model: str = MODEL) -> list[str]:
    """Make search() embed every question as *query*; return the list of questions asked."""
    asked = []

    def fake_embed_query(text: str) -> Embedding:
        asked.append(text)
        return query

    monkeypatch.setattr(search_mod, "embed_query", fake_embed_query)
    monkeypatch.setenv("JINA_EMBED_MODEL", model)
    return asked


# --------------------------------------------------------------------------
# maxsim
# --------------------------------------------------------------------------

def test_maxsim_hand_computed():
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert maxsim(q, np.array([[1.0, 0.0], [0.0, 1.0]])) == pytest.approx(2.0)  # both words found
    assert maxsim(q, np.array([[1.0, 0.0]])) == pytest.approx(1.0)  # only the first word found
    assert maxsim(q, np.array([[0.6, 0.8]])) == pytest.approx(0.6 + 0.8)  # one vector, partly like each
    assert maxsim(q, np.array([[0.6, 0.8], [1.0, 0.0]])) == pytest.approx(1.0 + 0.8)  # each word picks its best
    assert maxsim(np.array([[1.0, 0.0]]), np.array([[-1.0, 0.0]])) == pytest.approx(-1.0)  # opposite


def test_maxsim_equals_query_tokens_on_exact_matches():
    rng = np.random.default_rng(0)
    query = l2_normalize(rng.standard_normal((7, MULTI_DIM)))
    extras = l2_normalize(rng.standard_normal((30, MULTI_DIM)))
    page = np.concatenate([extras[:12], query[::-1], extras[12:]])  # every query vector, shuffled in
    assert maxsim(query, page) == pytest.approx(7.0, abs=1e-5)


def test_maxsim_does_not_care_about_page_vector_order():
    rng = np.random.default_rng(1)
    query = l2_normalize(rng.standard_normal((4, MULTI_DIM)))
    page = l2_normalize(rng.standard_normal((20, MULTI_DIM)))
    assert maxsim(query, page) == pytest.approx(maxsim(query, page[rng.permutation(20)]), abs=1e-6)


@pytest.mark.parametrize("q, p", [
    (np.ones(4), np.ones((2, 4))),  # 1-D query
    (np.ones((2, 4)), np.ones((0, 4))),  # empty page
    (np.ones((0, 4)), np.ones((2, 4))),  # empty query
    (np.ones((2, 4)), np.ones((2, 5))),  # widths differ
])
def test_maxsim_rejects_bad_shapes(q, p):
    with pytest.raises(ValueError):
        maxsim(q, p)


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

def test_candidates_larger_than_page_count(tmp_path):
    store = make_store(tmp_path, [Embedding(unit(SINGLE_DIM, i), rows(i)) for i in range(4)])
    query = Embedding(unit(SINGLE_DIM, 2), rows(2))
    for rerank in (False, True):
        results = rank(store, query, candidates=20, rerank=rerank)
        assert sorted(r.page for r in results) == [1, 2, 3, 4]  # every page once, no padding ids
        assert results[0].page == 3  # one-hot 2 is page 3
    assert len(faiss_candidates(store, query.single, 20)) == 4


def test_candidates_cut_stage_one(tmp_path):
    store = make_store(tmp_path, [Embedding(unit(SINGLE_DIM, i), rows(i)) for i in range(4)])
    query = Embedding(unit(SINGLE_DIM, 0, 1), rows(0))  # single likes pages 1 and 2 equally
    results = rank(store, query, candidates=2)
    assert [r.page for r in results] == [1, 2]  # pages 3 and 4 never reach MaxSim


def test_result_fields(tmp_path):
    # Page 1: single 0, multi rows 0 and 1. Page 2: single 1, multi row 2.
    store = make_store(tmp_path, [
        Embedding(unit(SINGLE_DIM, 0), rows(0, 1)),
        Embedding(unit(SINGLE_DIM, 1), rows(2)),
    ])
    query = Embedding(unit(SINGLE_DIM, 0), rows(0, 1, 3, 4))  # 4 query tokens; page 1 matches two
    top = rank(store, query)[0]
    assert top.page == 1
    assert top.faiss_score == pytest.approx(1.0)
    assert top.faiss_rank == 1
    assert top.maxsim == pytest.approx(2.0)
    assert top.maxsim_per_token == pytest.approx(0.5)
    assert top.image == store.page_image(1) and top.image.is_file()


def test_rerank_flag_changes_the_order(tmp_path):
    # Single vectors favour page 1; multi-vectors favour page 2.
    store = make_store(tmp_path, [
        Embedding(unit(SINGLE_DIM, 0), rows(5)),
        Embedding(unit(SINGLE_DIM, 0, 1), rows(0, 1)),
    ])
    query = Embedding(unit(SINGLE_DIM, 0), rows(0, 1))
    stage1 = rank(store, query, rerank=False)
    reranked = rank(store, query, rerank=True)
    assert [r.page for r in stage1] == [1, 2]
    assert [r.page for r in reranked] == [2, 1]
    assert reranked[0].faiss_rank == 2  # MaxSim moved stage-1's second page to the top
    assert reranked[0].maxsim == pytest.approx(2.0)


def test_ties_are_ranked_by_page_number(tmp_path):
    # Pages 2 and 3 are identical (think: two blank pages); page 1 is unrelated.
    same = Embedding(unit(SINGLE_DIM, 0), rows(0, 1))
    store = make_store(tmp_path, [Embedding(unit(SINGLE_DIM, 9), rows(9)), same, same])
    query = Embedding(unit(SINGLE_DIM, 0), rows(0))
    for rerank in (False, True):
        for _ in range(3):
            assert [r.page for r in rank(store, query, rerank=rerank)] == [2, 3, 1]


def test_equal_maxsim_is_broken_by_faiss_score(tmp_path):
    # Same multi-vectors (equal MaxSim); page 2's single vector is closer.
    store = make_store(tmp_path, [
        Embedding(unit(SINGLE_DIM, 0, 1), rows(0)),
        Embedding(unit(SINGLE_DIM, 0), rows(0)),
    ])
    query = Embedding(unit(SINGLE_DIM, 0), rows(0))
    results = rank(store, query)
    assert results[0].maxsim == results[1].maxsim
    assert [r.page for r in results] == [2, 1]


# --------------------------------------------------------------------------
# search()
# --------------------------------------------------------------------------

def test_search_returns_top_k(tmp_path, monkeypatch):
    make_store(tmp_path, [Embedding(unit(SINGLE_DIM, i), rows(i)) for i in range(5)])
    asked = use_query(monkeypatch, Embedding(unit(SINGLE_DIM, 3), rows(3)))
    results = search(DOC_ID, "which page?", top_k=3, candidates=20, docs_dir=tmp_path)
    assert len(results) == 3
    assert results[0].page == 4
    assert asked == ["which page?"]
    single_only = search(DOC_ID, "which page?", top_k=3, rerank=False, docs_dir=tmp_path)
    assert single_only[0].page == 4


def test_model_mismatch_raises_before_embedding(tmp_path, monkeypatch):
    store = make_store(tmp_path, [Embedding(unit(SINGLE_DIM, 0), rows(0))])
    asked = use_query(monkeypatch, Embedding(unit(SINGLE_DIM, 0), rows(0)), model="other-model")
    with pytest.raises(ModelMismatchError, match="other-model"):
        search(DOC_ID, "anything", docs_dir=tmp_path)
    assert asked == []  # no tokens spent on a search that cannot work
    with pytest.raises(ModelMismatchError, match=MODEL):
        check_model(store, "other-model")
    check_model(store, MODEL)  # same model: no error


@pytest.mark.parametrize("top_k, candidates", [(0, 20), (5, 4)])
def test_search_rejects_bad_sizes(tmp_path, monkeypatch, top_k, candidates):
    make_store(tmp_path, [Embedding(unit(SINGLE_DIM, 0), rows(0))])
    asked = use_query(monkeypatch, Embedding(unit(SINGLE_DIM, 0), rows(0)))
    with pytest.raises(ValueError):
        search(DOC_ID, "anything", top_k=top_k, candidates=candidates, docs_dir=tmp_path)
    assert asked == []
