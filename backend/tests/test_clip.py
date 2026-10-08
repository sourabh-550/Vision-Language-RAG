"""Unit tests for the clip-v2 baseline: backend/app/embed_images.py and
backend/app/clip_store.py. None of them call the API or need a key: the HTTP
call is replaced by a fake that records each payload, and the cache by an
in-memory dict.

Run from the repo root:
    python -m pytest backend/tests
"""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from backend.app import clip_store as clip_store_mod
from backend.app import embed_images
from backend.app.clip_store import ClipStore, build_index, index_clip, load_clip_store, rank_clip
from backend.app.doc_store import SOURCE_PDF, StoreError, doc_dir, page_image_name, position_to_page, save_store
from backend.app.embed_images import CLIP_DIM, TASK_QUERY, tile_count
from backend.app.embed_v4 import MULTI_DIM, SINGLE_DIM, Embedding, l2_normalize

DOC_ID = "abc123def456"


def unit(dim: int, hot: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[hot] = 1.0
    return v


# --------------------------------------------------------------------------
# embed_images.py
# --------------------------------------------------------------------------

@pytest.mark.parametrize("size, tiles", [((1241, 1754), 12), ((725, 1024), 4), ((362, 512), 1), ((512, 512), 1), ((513, 1), 2)])
def test_tile_count_matches_probe(size, tiles):
    # The probe measured 48,000 / 16,000 / 4,000 tokens for the first three sizes (4,000 per tile).
    assert tile_count(*size) == tiles


class FakeJina:
    """Stands in for request_with_retry: records payloads, returns a fixed vector."""

    def __init__(self):
        self.payloads = []

    def __call__(self, method, url, headers, payload, service):
        self.payloads.append(payload)
        body = {"data": [{"embedding": (2 * unit(CLIP_DIM, len(self.payloads))).tolist()}], "usage": {"total_tokens": 4000}}
        return type("Response", (), {"json": lambda self: body})()


@pytest.fixture
def fake_jina(monkeypatch):
    fake, cache = FakeJina(), {}
    monkeypatch.setattr(embed_images, "request_with_retry", fake)
    monkeypatch.setattr(embed_images, "cache_load", lambda key: cache.get(key))
    monkeypatch.setattr(embed_images, "cache_save", lambda key, v: cache.__setitem__(key, v))
    monkeypatch.setattr(embed_images.get_limiter(), "_sleep", lambda s: None)
    for name, value in (("JINA_CLIP_MODEL", "jina-clip-v2"), ("JINA_API_KEY", "test"), ("JINA_EMBED_URL", "http://x")):
        monkeypatch.setenv(name, value)
    return fake


def small_png(tmp_path, name="page.png", size=(20, 28)):
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return path


def test_page_is_sent_as_bare_base64_without_task_and_cached(tmp_path, fake_jina):
    path = small_png(tmp_path)
    first = embed_images.embed_page_clip(path)
    second = embed_images.embed_page_clip(path)

    assert len(fake_jina.payloads) == 1  # the second call is a cache hit
    payload = fake_jina.payloads[0]
    assert payload["model"] == "jina-clip-v2"
    assert "task" not in payload  # images take no task (retrieval.passage is a 422)
    assert base64.b64decode(payload["input"][0]["image"]) == path.read_bytes()  # bare base64, full file
    assert np.linalg.norm(first) == pytest.approx(1.0)  # the fake returned length 2
    np.testing.assert_array_equal(first, second)


def test_question_uses_query_task_and_is_cached(fake_jina):
    vec = embed_images.embed_text("What was revenue?")
    embed_images.embed_text("What was revenue?")
    assert len(fake_jina.payloads) == 1
    assert fake_jina.payloads[0]["task"] == TASK_QUERY
    assert fake_jina.payloads[0]["input"] == [{"text": "What was revenue?"}]
    assert vec.shape == (CLIP_DIM,)


def test_empty_question_raises(fake_jina):
    with pytest.raises(ValueError):
        embed_images.embed_text("   ")


def test_wrong_vector_size_raises(tmp_path, fake_jina, monkeypatch):
    body = {"data": [{"embedding": [1.0, 0.0]}], "usage": {"total_tokens": 1}}
    monkeypatch.setattr(embed_images, "request_with_retry",
                        lambda *a, **k: type("R", (), {"json": lambda self: body})())
    with pytest.raises(RuntimeError, match="1024"):
        embed_images.embed_page_clip(small_png(tmp_path))


def test_prepare_clip_image_keeps_or_shrinks(tmp_path):
    path = small_png(tmp_path, size=(100, 200))
    assert embed_images.prepare_clip_image(path, None) == path.read_bytes()
    assert embed_images.prepare_clip_image(path, 300) == path.read_bytes()
    with Image.open(io.BytesIO(embed_images.prepare_clip_image(path, 50))) as img:
        assert img.size == (25, 50)


# --------------------------------------------------------------------------
# clip_store.py
# --------------------------------------------------------------------------

def test_rank_clip_orders_all_pages_and_breaks_ties_by_page():
    # Page 3 matches best; pages 1 and 2 tie at 0 and come out in page order.
    store = ClipStore(DOC_ID, {"page_count": 3}, build_index([unit(CLIP_DIM, 0), unit(CLIP_DIM, 1), unit(CLIP_DIM, 2)]))
    ranked = rank_clip(store, unit(CLIP_DIM, 2))
    assert [p for p, _ in ranked] == [3, 1, 2]
    assert ranked[0][1] == pytest.approx(1.0)


def test_build_index_rejects_bad_input():
    with pytest.raises(ValueError):
        build_index([])
    with pytest.raises(ValueError):
        build_index([np.ones(10, dtype=np.float32)])


def make_v4_store(docs_dir, pages: int):
    """A minimal valid v4 document folder (what index_pdf would leave), with tiny page images."""
    folder = doc_dir(DOC_ID, docs_dir)
    (folder / "pages").mkdir(parents=True)
    (folder / SOURCE_PDF).write_bytes(b"%PDF-1.7 fake bytes")
    for i in range(pages):
        Image.new("RGB", (20, 28), (i, i, i)).save(folder / page_image_name(position_to_page(i)))
    embeddings = [Embedding(l2_normalize(unit(SINGLE_DIM, i)), l2_normalize(unit(MULTI_DIM, i)[None, :])) for i in range(pages)]
    save_store(folder, embeddings, {"doc_id": DOC_ID, "pdf_sha256": DOC_ID + "0" * 52,
                                    "source_file": "test.pdf", "model": "v4", "dpi": 150})


def test_index_clip_builds_reuses_and_reloads(tmp_path, monkeypatch):
    docs, clip_dir = tmp_path / "docs", tmp_path / "docs_clip"
    make_v4_store(docs, 3)
    embedded = []

    def fake_embed(path):
        embedded.append(path.name)
        return unit(CLIP_DIM, len(embedded) - 1)

    monkeypatch.setattr(clip_store_mod, "embed_page_clip", fake_embed)
    monkeypatch.setenv("JINA_CLIP_MODEL", "jina-clip-v2")

    store = index_clip(DOC_ID, docs, clip_dir)
    assert embedded == ["page_1.png", "page_2.png", "page_3.png"]  # page order
    assert store.page_count == 3 and store.meta["model"] == "jina-clip-v2"
    assert [p for p, _ in rank_clip(store, unit(CLIP_DIM, 1))][0] == 2

    index_clip(DOC_ID, docs, clip_dir)
    assert len(embedded) == 3  # complete and matching: reused, nothing embedded

    monkeypatch.setenv("JINA_CLIP_MODEL", "other-clip")
    index_clip(DOC_ID, docs, clip_dir)
    assert len(embedded) == 6  # different model: rebuilt


def test_load_clip_store_detects_missing_and_mismatched(tmp_path, monkeypatch):
    docs, clip_dir = tmp_path / "docs", tmp_path / "docs_clip"
    with pytest.raises(StoreError):
        load_clip_store(DOC_ID, clip_dir)

    make_v4_store(docs, 2)
    monkeypatch.setattr(clip_store_mod, "embed_page_clip", lambda path: unit(CLIP_DIM, 0))
    monkeypatch.setenv("JINA_CLIP_MODEL", "jina-clip-v2")
    index_clip(DOC_ID, docs, clip_dir)

    meta_path = clip_dir / DOC_ID / "meta.json"
    meta_path.write_text(meta_path.read_text(encoding="utf-8").replace('"page_count": 2', '"page_count": 5'), encoding="utf-8")
    with pytest.raises(StoreError, match="expected 5"):
        load_clip_store(DOC_ID, clip_dir)
