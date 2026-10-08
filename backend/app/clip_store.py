"""
clip_store.py
-------------
Per-document jina-clip-v2 index: the retrieval baseline for the evaluation
(First real answer, task 8, part 2a).

Kept apart from the v4 files, in ``backend/data/docs_clip/<doc_id>/``:
  single.faiss  IndexFlatIP on L2-normalized 1024-dim clip-v2 page vectors
                (inner product of unit vectors = cosine; same ranking as the
                old IndexFlatL2 store). Position i = page i+1.
  meta.json     model, image size, page count and the PDF's hash; written
                last, so a folder without it is incomplete.

The page images are the ones v4's ``index_pdf`` rendered into
``backend/data/docs/<doc_id>/pages/``, so both models see exactly the same
150 DPI pages. Index the document with ``index_pdf`` first.

Every page vector is cached by embed_images.py, so rebuilding an index costs
no tokens once its pages have been embedded.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .config import require
from .doc_store import DOCS_DIR, StoreError, load_store, position_to_page
from .embed_images import CLIP_DIM, CLIP_IMAGE_MAX_SIDE, embed_page_clip

log = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent
CLIP_DOCS_DIR = _BASE / "data" / "docs_clip"

FORMAT_VERSION = 1
INDEX_FILE = "single.faiss"
META_FILE = "meta.json"


@dataclass
class ClipStore:
    """One document's clip-v2 index, loaded and checked."""

    doc_id: str
    meta: dict
    index: faiss.Index  # IndexFlatIP, position i = page i+1

    @property
    def page_count(self) -> int:
        return self.meta["page_count"]


def build_index(vectors: list[np.ndarray]) -> faiss.Index:
    """Put normalized (1024,) page vectors, in page order, into an IndexFlatIP.

    Raises:
        ValueError: If there are no vectors or one has the wrong shape.
    """
    if not vectors:
        raise ValueError("Cannot build an index without any page vectors.")
    matrix = np.stack([np.asarray(v, dtype=np.float32) for v in vectors])
    if matrix.shape[1:] != (CLIP_DIM,):
        raise ValueError(f"Expected {CLIP_DIM}-dim page vectors, got shape {matrix.shape}.")
    index = faiss.IndexFlatIP(CLIP_DIM)
    index.add(matrix)
    return index


def load_clip_store(doc_id: str, clip_dir: Path = CLIP_DOCS_DIR) -> ClipStore:
    """Load ``<clip_dir>/<doc_id>/`` and check that it is complete.

    Raises:
        StoreError: If a file is missing or unreadable, or the index does not
            hold one 1024-dim vector per page.
    """
    folder = Path(clip_dir) / doc_id
    meta_path, index_path = folder / META_FILE, folder / INDEX_FILE
    if not meta_path.is_file() or not index_path.is_file():
        raise StoreError(f"clip-v2 index for {doc_id} is missing or incomplete ({folder}).")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        index = faiss.deserialize_index(np.fromfile(index_path, dtype=np.uint8))
    except (OSError, ValueError, RuntimeError) as e:
        raise StoreError(f"clip-v2 index for {doc_id} is unreadable: {e}") from e
    if index.ntotal != meta.get("page_count") or index.d != CLIP_DIM:
        raise StoreError(
            f"clip-v2 index for {doc_id} has {index.ntotal} vectors of dim {index.d}, "
            f"expected {meta.get('page_count')} of dim {CLIP_DIM}."
        )
    return ClipStore(doc_id=doc_id, meta=meta, index=index)


def index_clip(doc_id: str, docs_dir: Path = DOCS_DIR, clip_dir: Path = CLIP_DOCS_DIR) -> ClipStore:
    """Build (or reuse) the clip-v2 index for a document that ``index_pdf`` has already stored.

    An existing index is reused when its model, image size, PDF hash and page
    count all match; otherwise every page is embedded (cache first) and the
    index is rewritten.

    Args:
        doc_id (str): The 12-character document ID from ``index_pdf``.
        docs_dir (Path): Where the v4 document folders (and page images) are.
        clip_dir (Path): Where the clip-v2 folders go.

    Returns:
        ClipStore: The loaded, checked index.

    Raises:
        StoreError: If the v4 document folder is missing or broken.
    """
    doc = load_store(doc_id, docs_dir)
    wanted = {
        "model": require("JINA_CLIP_MODEL"),
        "image_max_side": CLIP_IMAGE_MAX_SIDE,
        "pdf_sha256": doc.meta["pdf_sha256"],
        "page_count": doc.page_count,
    }
    try:
        existing = load_clip_store(doc_id, clip_dir)
    except StoreError:
        pass
    else:
        if all(existing.meta.get(k) == v for k, v in wanted.items()):
            log.info("clip-v2 index already built: %s (%d pages)", doc_id, existing.page_count)
            return existing

    vectors = []
    for position in range(doc.page_count):
        page = position_to_page(position)
        vectors.append(embed_page_clip(doc.page_image(page)))
        log.info("  clip-v2 [%d/%d] page %d", page, doc.page_count, page)
    index = build_index(vectors)

    folder = Path(clip_dir) / doc_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / META_FILE).unlink(missing_ok=True)  # incomplete until meta.json is written again
    (folder / INDEX_FILE).write_bytes(faiss.serialize_index(index).tobytes())
    meta = {"format_version": FORMAT_VERSION, "doc_id": doc_id, "dim": CLIP_DIM,
            "source_file": doc.meta.get("source_file"), **wanted}
    (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load_clip_store(doc_id, clip_dir)


def rank_clip(store: ClipStore, query: np.ndarray) -> list[tuple[int, float]]:
    """Rank every page of the document by cosine to a normalized clip-v2 question vector.

    Returns:
        list[tuple[int, float]]: (page, cosine) for all pages, best first;
            equal scores are ordered by page number.
    """
    q = np.asarray(query, dtype=np.float32).reshape(1, -1)
    scores, positions = store.index.search(q, store.page_count)
    found = [(position_to_page(int(pos)), float(s)) for pos, s in zip(positions[0], scores[0]) if pos >= 0]
    return sorted(found, key=lambda item: (-item[1], item[0]))
