"""Unit tests for backend/app/doc_store.py. None of them call the API or need a key.

Embeddings are random unit vectors; index_pdf's tests replace embed_pages
with a function that returns them.

Run from the repo root:
    python -m pytest backend/tests
"""

import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from backend.app import doc_store
from backend.app.doc_store import (
    INDEX_FILE,
    META_FILE,
    MULTI_FILE,
    OFFSETS_FILE,
    SOURCE_PDF,
    PdfError,
    StoreError,
    check_pdf,
    doc_dir,
    file_sha256,
    index_pdf,
    load_store,
    page_image_name,
    page_to_position,
    position_to_page,
    save_store,
)
from backend.app.config import MissingConfigError
from backend.app.embed_v4 import MULTI_DIM, SINGLE_DIM, Embedding, l2_normalize

DOC_ID = "abc123def456"


def fake_embeddings(count: int, seed: int = 0) -> list[Embedding]:
    """Random normalized embeddings; page k gets k+2 multi-vectors so counts differ."""
    rng = np.random.default_rng(seed)
    return [
        Embedding(
            single=l2_normalize(rng.standard_normal(SINGLE_DIM)),
            multi=l2_normalize(rng.standard_normal((position_to_page(i) + 2, MULTI_DIM))),
        )
        for i in range(count)
    ]


def build_store(docs_dir: Path, count: int = 4) -> list[Embedding]:
    """Write a complete store for DOC_ID with *count* tiny pages; return its embeddings."""
    folder = doc_dir(DOC_ID, docs_dir)
    (folder / "pages").mkdir(parents=True)
    (folder / SOURCE_PDF).write_bytes(b"%PDF-1.7 fake bytes")
    for i in range(count):
        Image.new("RGB", (20, 28), "white").save(folder / page_image_name(position_to_page(i)))
    embeddings = fake_embeddings(count)
    save_store(folder, embeddings, {
        "doc_id": DOC_ID,
        "pdf_sha256": DOC_ID + "0" * 52,
        "source_file": "test.pdf",
        "model": "test-model",
        "dpi": 150,
    })
    return embeddings


def edit_meta(docs_dir: Path, change) -> None:
    path = doc_dir(DOC_ID, docs_dir) / META_FILE
    meta = json.loads(path.read_text(encoding="utf-8"))
    change(meta)
    path.write_text(json.dumps(meta), encoding="utf-8")


# --------------------------------------------------------------------------
# Save and reload
# --------------------------------------------------------------------------

def test_position_rule():
    assert position_to_page(0) == 1
    assert page_to_position(1) == 0
    assert all(page_to_position(position_to_page(i)) == i for i in range(10))
    assert page_image_name(3) == "pages/page_3.png"


def test_save_and_load_round_trip(tmp_path):
    embeddings = build_store(tmp_path)
    store = load_store(DOC_ID, tmp_path)

    assert store.page_count == 4
    assert store.index.ntotal == 4 and store.index.d == SINGLE_DIM
    assert store.multi.dtype == np.float32
    assert store.source_pdf.read_bytes() == b"%PDF-1.7 fake bytes"
    for i, emb in enumerate(embeddings):
        page = position_to_page(i)
        # Searching with page k's own vector finds position k-1, i.e. page k.
        scores, ids = store.index.search(emb.single[None, :], 1)
        assert position_to_page(int(ids[0, 0])) == page
        assert scores[0, 0] == pytest.approx(1.0, abs=1e-5)
        # Page k's multi-vectors come back (float16 on disk, so not bit-exact).
        np.testing.assert_allclose(store.page_multi(page), emb.multi, atol=2e-3)
        assert store.meta["pages"][i]["multi_count"] == page + 2
        assert store.page_image(page).name == f"page_{page}.png"


def test_meta_paths_are_relative(tmp_path):
    build_store(tmp_path)
    meta = load_store(DOC_ID, tmp_path).meta
    paths = [entry["image"] for entry in meta["pages"]] + list(meta["files"].values())
    assert all(not Path(p).is_absolute() for p in paths)
    assert meta["pages"][0]["rendered_size"] == [20, 28]
    assert meta["pages"][0]["sent_size"] == [20, 28]  # already within MAX_PIXELS


def test_page_out_of_range(tmp_path):
    build_store(tmp_path)
    store = load_store(DOC_ID, tmp_path)
    for page in (0, 5):
        with pytest.raises(IndexError):
            store.page_multi(page)


def test_save_rejects_mismatched_pages(tmp_path):
    folder = tmp_path / DOC_ID
    (folder / "pages").mkdir(parents=True)
    (folder / SOURCE_PDF).write_bytes(b"x")
    Image.new("RGB", (20, 28)).save(folder / page_image_name(1))
    with pytest.raises(ValueError, match="do not match"):
        save_store(folder, fake_embeddings(2), {})


# --------------------------------------------------------------------------
# Count and order checks
# --------------------------------------------------------------------------

def _drop_last_page(meta):
    meta["pages"].pop()


def _swap_pages(meta):
    meta["pages"][0], meta["pages"][1] = meta["pages"][1], meta["pages"][0]


def _wrong_count(meta):
    meta["page_count"] = 3


def _wrong_multi_count(meta):
    meta["pages"][2]["multi_count"] += 1


@pytest.mark.parametrize("change", [_drop_last_page, _swap_pages, _wrong_count, _wrong_multi_count])
def test_inconsistent_meta_is_rejected(tmp_path, change):
    build_store(tmp_path)
    edit_meta(tmp_path, change)
    with pytest.raises(StoreError):
        load_store(DOC_ID, tmp_path)


def test_broken_offsets_are_rejected(tmp_path):
    build_store(tmp_path)
    path = doc_dir(DOC_ID, tmp_path) / OFFSETS_FILE
    offsets = np.load(path)
    offsets[2] = offsets[1]  # page 2 now has zero multi-vectors
    np.save(path, offsets)
    with pytest.raises(StoreError, match="no multi-vectors"):
        load_store(DOC_ID, tmp_path)


def test_changed_source_pdf_is_rejected(tmp_path):
    build_store(tmp_path)
    (doc_dir(DOC_ID, tmp_path) / SOURCE_PDF).write_bytes(b"different length")
    with pytest.raises(StoreError, match="size"):
        load_store(DOC_ID, tmp_path)


# --------------------------------------------------------------------------
# Incomplete folders
# --------------------------------------------------------------------------

def test_missing_folder(tmp_path):
    with pytest.raises(StoreError, match="not indexed"):
        load_store(DOC_ID, tmp_path)


@pytest.mark.parametrize("name", [META_FILE, INDEX_FILE, MULTI_FILE, OFFSETS_FILE, SOURCE_PDF, "pages/page_3.png"])
def test_missing_file_is_detected(tmp_path, name):
    build_store(tmp_path)
    (doc_dir(DOC_ID, tmp_path) / name).unlink()
    with pytest.raises(StoreError):
        load_store(DOC_ID, tmp_path)


def test_corrupt_index_is_detected(tmp_path):
    build_store(tmp_path)
    (doc_dir(DOC_ID, tmp_path) / INDEX_FILE).write_bytes(b"not a faiss index")
    with pytest.raises(StoreError, match="unreadable"):
        load_store(DOC_ID, tmp_path)


# --------------------------------------------------------------------------
# index_pdf (embed_pages replaced; real rendering)
# --------------------------------------------------------------------------

@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "three pages.pdf"
    with pymupdf.open() as pdf:
        for n in range(1, 4):
            pdf.new_page().insert_text((72, 72), f"Page {n}")
        pdf.save(path)
    return path


@pytest.fixture
def fake_embed(monkeypatch):
    """Replace embed_pages with random vectors and count how often it runs."""
    calls = []

    def embed(paths):
        calls.append(list(paths))
        return fake_embeddings(len(paths), seed=len(calls))

    monkeypatch.setattr(doc_store, "embed_pages", embed)
    monkeypatch.setenv("JINA_EMBED_MODEL", "test-model")
    return calls


def test_index_pdf_builds_and_skips_second_time(tmp_path, sample_pdf, fake_embed):
    docs = tmp_path / "docs"
    doc_id = index_pdf(sample_pdf, docs)

    assert doc_id == file_sha256(sample_pdf)[:12]
    assert [Path(p).name for p in fake_embed[0]] == ["page_1.png", "page_2.png", "page_3.png"]
    store = load_store(doc_id, docs)
    assert store.page_count == 3
    assert store.meta["source_file"] == "three pages.pdf"
    assert store.meta["model"] == "test-model"
    assert store.source_pdf.read_bytes() == sample_pdf.read_bytes()
    assert [p.name for p in docs.iterdir()] == [doc_id]  # no temp folder left

    assert index_pdf(sample_pdf, docs) == doc_id
    assert len(fake_embed) == 1  # second call did no work


def test_index_pdf_rebuilds_incomplete_folder(tmp_path, sample_pdf, fake_embed):
    docs = tmp_path / "docs"
    doc_id = index_pdf(sample_pdf, docs)
    (doc_dir(doc_id, docs) / MULTI_FILE).unlink()

    assert index_pdf(sample_pdf, docs) == doc_id
    assert len(fake_embed) == 2
    assert load_store(doc_id, docs).page_count == 3


def test_index_pdf_rebuilds_when_model_changes(tmp_path, sample_pdf, fake_embed, monkeypatch):
    docs = tmp_path / "docs"
    doc_id = index_pdf(sample_pdf, docs)
    monkeypatch.setenv("JINA_EMBED_MODEL", "other-model")

    index_pdf(sample_pdf, docs)
    assert len(fake_embed) == 2
    assert load_store(doc_id, docs).meta["model"] == "other-model"


def test_index_pdf_crash_leaves_nothing(tmp_path, sample_pdf, monkeypatch):
    def broken(paths):
        raise RuntimeError("simulated crash while embedding")

    monkeypatch.setattr(doc_store, "embed_pages", broken)
    monkeypatch.setenv("JINA_EMBED_MODEL", "test-model")
    docs = tmp_path / "docs"
    with pytest.raises(RuntimeError, match="simulated crash"):
        index_pdf(sample_pdf, docs)
    assert list(docs.iterdir()) == []


def test_index_pdf_clears_stale_temp_folder(tmp_path, sample_pdf, fake_embed):
    docs = tmp_path / "docs"
    doc_id = file_sha256(sample_pdf)[:12]
    stale = docs / f"{doc_id}.tmp-99999"
    (stale / "pages").mkdir(parents=True)

    index_pdf(sample_pdf, docs)
    assert not stale.exists()
    assert [p.name for p in docs.iterdir()] == [doc_id]


def test_index_pdf_refuses_doc_id_collision(tmp_path, sample_pdf, fake_embed):
    docs = tmp_path / "docs"
    doc_id = index_pdf(sample_pdf, docs)
    meta_path = doc_dir(doc_id, docs) / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["pdf_sha256"] = doc_id + "f" * 52  # same prefix, different file
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(StoreError, match="different PDF"):
        index_pdf(sample_pdf, docs)
    assert len(fake_embed) == 1


# --------------------------------------------------------------------------
# check_pdf (real tiny PDFs with blank pages)
# --------------------------------------------------------------------------

def blank_pdf(path: Path, pages: int) -> Path:
    with pymupdf.open() as pdf:
        for _ in range(pages):
            pdf.new_page()
        pdf.save(path)
    return path


@pytest.fixture
def default_limit(monkeypatch):
    monkeypatch.delenv("MAX_PDF_PAGES", raising=False)


def test_check_pdf_returns_page_count(sample_pdf, default_limit):
    assert check_pdf(sample_pdf) == 3


def test_check_pdf_allows_exactly_the_limit(tmp_path, default_limit):
    assert check_pdf(blank_pdf(tmp_path / "fifty.pdf", 50)) == 50


def test_check_pdf_refuses_one_page_over_the_limit(tmp_path, default_limit):
    with pytest.raises(PdfError, match="has 51 pages; the limit is 50 pages"):
        check_pdf(blank_pdf(tmp_path / "long.pdf", 51))


def test_check_pdf_limit_comes_from_config(tmp_path, sample_pdf, monkeypatch):
    monkeypatch.setenv("MAX_PDF_PAGES", "2")
    with pytest.raises(PdfError, match="has 3 pages; the limit is 2 pages"):
        check_pdf(sample_pdf)
    assert check_pdf(sample_pdf, max_pages=3) == 3  # an explicit limit wins


@pytest.mark.parametrize("value", ["0", "fifty"])
def test_check_pdf_bad_limit_setting(sample_pdf, monkeypatch, value):
    monkeypatch.setenv("MAX_PDF_PAGES", value)
    with pytest.raises(MissingConfigError, match="MAX_PDF_PAGES"):
        check_pdf(sample_pdf)


@pytest.mark.parametrize("content", [b"hello, this is text", b"", b"\x89PNG\r\n\x1a\n"])
def test_check_pdf_refuses_files_that_are_not_pdfs(tmp_path, default_limit, content):
    path = tmp_path / "notes.pdf"
    path.write_bytes(content)
    with pytest.raises(PdfError, match="notes.pdf is not a PDF file"):
        check_pdf(path)


def test_check_pdf_refuses_damaged_pdf(tmp_path, default_limit):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7 the rest is garbage")
    with pytest.raises(PdfError, match="could not be opened"):
        check_pdf(path)


def test_check_pdf_refuses_password_protected_pdf(tmp_path, default_limit):
    path = tmp_path / "locked.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    with pytest.raises(PdfError, match="password protected"):
        check_pdf(path)


def test_check_pdf_missing_file_or_folder(tmp_path, default_limit):
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        check_pdf(tmp_path / "nope.pdf")
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        check_pdf(tmp_path)
