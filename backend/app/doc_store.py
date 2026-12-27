"""
doc_store.py
------------
Per-document vector store for Jina Embeddings v4 (First real answer, task 3).

``index_pdf`` turns one PDF into a self-contained folder:

    backend/data/docs/<doc_id>/
      source.pdf          copy of the original PDF
      pages/page_N.png    rendered pages (150 DPI)
      single.faiss        FAISS IndexFlatIP of the normalized single vectors
      multi.npy           every page's multi-vectors stacked, (T_total, 128) float16
      multi_offsets.npy   (N+1,) int64; position i's vectors = multi[off[i]:off[i+1]]
      meta.json           file names, sizes, model, page list; written last

``doc_id`` is the first 12 hex characters of the PDF's SHA-256, so the same
file always gets the same folder. All paths in meta.json are relative to it.

THE POSITION RULE: position i (FAISS vector id i, offsets slot i, meta
``pages[i]``) always means page i+1. ``load_store`` checks this for every page
and refuses a folder that breaks it.

A folder is built under a temporary name and only renamed to ``<doc_id>``
once it is complete and has passed the same checks ``load_store`` runs, so a
crash never leaves a half-built ``<doc_id>`` folder behind.

The jina-clip-v2 baseline store lives in vector_store.py and is not touched here.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import faiss
import numpy as np
import pymupdf
from PIL import Image

from .config import MissingConfigError, get_int, require
from .embed_v4 import MULTI_DIM, SINGLE_DIM, Embedding, embed_pages, fit_max_pixels, l2_normalize, stats
from .pdf_to_image import convert_pdf_to_images

log = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent
DOCS_DIR = _BASE / "data" / "docs"

FORMAT_VERSION = 1
DOC_ID_LEN = 12
RENDER_DPI = 150

SOURCE_PDF = "source.pdf"
PAGES_DIR = "pages"
INDEX_FILE = "single.faiss"
MULTI_FILE = "multi.npy"
OFFSETS_FILE = "multi_offsets.npy"
META_FILE = "meta.json"

# OneDrive can briefly lock a folder that was just written, so the final
# rename is retried a few times before giving up.
RENAME_TRIES = 5
RENAME_WAIT_SEC = 0.5

DEFAULT_MAX_PDF_PAGES = 50  # the UI promises "Up to 50 pages"; override with MAX_PDF_PAGES
PDF_HEADER_BYTES = 1024  # the PDF spec allows the "%PDF-" header anywhere in the first 1 KB


class StoreError(RuntimeError):
    """Raised when a document folder is missing, incomplete or inconsistent."""


class PdfError(ValueError):
    """Raised when a file is not a usable PDF or has more pages than allowed."""


# --------------------------------------------------------------------------
# Naming rules
# --------------------------------------------------------------------------

def position_to_page(position: int) -> int:
    """Return the page number (1-based) stored at index position *position* (0-based)."""
    return position + 1


def page_to_position(page: int) -> int:
    """Return the index position (0-based) that holds page number *page* (1-based)."""
    return page - 1


def page_image_name(page: int) -> str:
    """Return the relative image path of page *page*, e.g. ``pages/page_3.png``.

    Matches the ``page_N.png`` names that pdf_to_image writes.
    """
    return f"{PAGES_DIR}/page_{page}.png"


def file_sha256(path: str | os.PathLike) -> str:
    """Return the SHA-256 of a file as 64 hex characters, reading it in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def doc_dir(doc_id: str, docs_dir: Path = DOCS_DIR) -> Path:
    """Return the folder that holds document *doc_id*."""
    return Path(docs_dir) / doc_id


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def save_store(folder: Path, embeddings: list[Embedding], info: dict) -> dict:
    """Write the vectors and meta.json into *folder*, which already holds the pages.

    *folder* must already contain ``source.pdf`` and ``pages/page_1.png`` ..
    ``page_N.png``, with N = len(embeddings). ``embeddings[i]`` must be page
    i+1. meta.json is written last.

    Args:
        folder (Path): The document folder (normally the temporary one).
        embeddings (list[Embedding]): One per page, in page order, normalized.
        info (dict): ``doc_id``, ``pdf_sha256``, ``source_file``, ``model`` and
            ``dpi``, copied into meta.json as they are.

    Returns:
        dict: The meta.json contents that were written.

    Raises:
        ValueError: If there are no embeddings, the page images don't match
            them, or a vector has the wrong shape.
    """
    folder = Path(folder)
    count = len(embeddings)
    if count == 0:
        raise ValueError("Cannot save a store with no pages.")
    found = sorted(p.name for p in (folder / PAGES_DIR).glob("*.png"))
    expected = sorted(Path(page_image_name(position_to_page(i))).name for i in range(count))
    if found != expected:
        raise ValueError(f"Page images {found} do not match the {count} embeddings.")

    singles = np.stack([e.single for e in embeddings]).astype(np.float32)
    if singles.shape != (count, SINGLE_DIM):
        raise ValueError(f"Expected single vectors of shape ({count}, {SINGLE_DIM}), got {singles.shape}")
    for i, e in enumerate(embeddings):
        if e.multi.ndim != 2 or e.multi.shape[0] == 0 or e.multi.shape[1] != MULTI_DIM:
            raise ValueError(f"Page {position_to_page(i)}: expected (N, {MULTI_DIM}) multi-vectors, got {e.multi.shape}")

    index = faiss.IndexFlatIP(SINGLE_DIM)
    index.add(singles)
    (folder / INDEX_FILE).write_bytes(faiss.serialize_index(index).tobytes())

    counts = [e.multi.shape[0] for e in embeddings]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    np.save(folder / MULTI_FILE, np.concatenate([e.multi for e in embeddings]).astype(np.float16))
    np.save(folder / OFFSETS_FILE, offsets)

    pages = []
    for i in range(count):
        page = position_to_page(i)
        with Image.open(folder / page_image_name(page)) as img:
            rendered = [img.width, img.height]
        pages.append({
            "page": page,
            "image": page_image_name(page),
            "rendered_size": rendered,
            "sent_size": list(fit_max_pixels(*rendered)),
            "multi_count": counts[i],
        })

    meta = {
        "format_version": FORMAT_VERSION,
        **info,
        "source_bytes": (folder / SOURCE_PDF).stat().st_size,
        "page_count": count,
        "single_dim": SINGLE_DIM,
        "multi_dim": MULTI_DIM,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {
            "source": SOURCE_PDF,
            "index": INDEX_FILE,
            "multi": MULTI_FILE,
            "multi_offsets": OFFSETS_FILE,
        },
        "pages": pages,
    }
    (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _publish(staging: Path, final: Path) -> None:
    """Move the finished temporary folder to its final name, replacing an old one.

    Retries on PermissionError, because OneDrive can briefly lock new folders.
    """
    for attempt in range(1, RENAME_TRIES + 1):
        try:
            if final.exists():
                shutil.rmtree(final)
            os.replace(staging, final)
            return
        except PermissionError:
            if attempt == RENAME_TRIES:
                raise
            log.warning("Folder locked; retrying rename (%d/%d)", attempt + 1, RENAME_TRIES)
            time.sleep(RENAME_WAIT_SEC)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

@dataclass
class DocStore:
    """Everything stored for one document, loaded and checked."""

    doc_id: str
    folder: Path
    meta: dict
    index: faiss.Index  # IndexFlatIP, position i = page i+1
    multi: np.ndarray  # (T_total, 128) float32, every row normalized
    offsets: np.ndarray  # (page_count + 1,) int64

    @property
    def page_count(self) -> int:
        return self.meta["page_count"]

    @property
    def source_pdf(self) -> Path:
        return self.folder / self.meta["files"]["source"]

    def _position(self, page: int) -> int:
        if not 1 <= page <= self.page_count:
            raise IndexError(f"Page {page} is out of range (document has {self.page_count} pages).")
        return page_to_position(page)

    def page_image(self, page: int) -> Path:
        """Return the absolute path of page *page*'s image (pages start at 1)."""
        return self.folder / self.meta["pages"][self._position(page)]["image"]

    def page_multi(self, page: int) -> np.ndarray:
        """Return page *page*'s multi-vectors, shape (multi_count, 128)."""
        i = self._position(page)
        return self.multi[self.offsets[i]:self.offsets[i + 1]]


def _load_folder(folder: Path, doc_id: str) -> DocStore:
    """Load a document folder and check that it is complete and consistent.

    Raises:
        StoreError: Naming the first problem found.
    """
    def fail(problem: str) -> StoreError:
        return StoreError(f"Document store {folder.name} is incomplete or inconsistent: {problem}")

    if not folder.is_dir():
        raise StoreError(f"Document {doc_id} is not indexed (no folder {folder}).")
    meta_path = folder / META_FILE
    if not meta_path.is_file():
        raise fail(f"{META_FILE} is missing")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        files = meta["files"]
        page_count = meta["page_count"]
        pages = meta["pages"]
        multi_dim = meta["multi_dim"]
        single_dim = meta["single_dim"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise fail(f"{META_FILE} is unreadable ({e!r})") from e

    if meta.get("format_version") != FORMAT_VERSION:
        raise fail(f"format_version is {meta.get('format_version')}, expected {FORMAT_VERSION}")
    if meta.get("doc_id") != doc_id:
        raise fail(f"meta.json says doc_id {meta.get('doc_id')!r}, expected {doc_id!r}")
    for key in ("source", "index", "multi", "multi_offsets"):
        if not (folder / files.get(key, "")).is_file():
            raise fail(f"{files.get(key, key)} is missing")
    if (folder / files["source"]).stat().st_size != meta.get("source_bytes"):
        raise fail(f"{files['source']} size does not match meta.json")

    # The position rule: pages[i] is page i+1, with its image in place.
    if not isinstance(page_count, int) or page_count < 1 or len(pages) != page_count:
        raise fail(f"page_count is {page_count} but meta.json lists {len(pages)} pages")
    for i, entry in enumerate(pages):
        page = position_to_page(i)
        if entry.get("page") != page or entry.get("image") != page_image_name(page):
            raise fail(f"position {i} holds page {entry.get('page')} ({entry.get('image')}), expected page {page}")
        if not (folder / entry["image"]).is_file():
            raise fail(f"{entry['image']} is missing")

    try:
        index = faiss.deserialize_index(np.fromfile(folder / files["index"], dtype=np.uint8))
        multi = np.load(folder / files["multi"])
        offsets = np.load(folder / files["multi_offsets"])
    except (OSError, ValueError, RuntimeError) as e:
        raise fail(f"a vector file is unreadable ({e!r})") from e

    if index.ntotal != page_count or index.d != single_dim:
        raise fail(f"index has {index.ntotal} vectors of dim {index.d}, expected {page_count} of dim {single_dim}")
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise fail("index is not an inner-product index")
    if multi.ndim != 2 or multi.shape[1] != multi_dim:
        raise fail(f"multi-vectors have shape {multi.shape}, expected (N, {multi_dim})")
    if offsets.shape != (page_count + 1,) or offsets[0] != 0 or offsets[-1] != multi.shape[0]:
        raise fail(f"offsets {offsets.shape} do not cover {page_count} pages and {multi.shape[0]} multi-vectors")
    counts = np.diff(offsets)
    if np.any(counts <= 0):
        raise fail("a page has no multi-vectors (offsets must strictly increase)")
    if counts.tolist() != [entry.get("multi_count") for entry in pages]:
        raise fail("multi-vector counts per page do not match meta.json")

    try:
        multi = l2_normalize(multi.astype(np.float32))
    except ValueError as e:
        raise fail(str(e)) from e
    return DocStore(doc_id=doc_id, folder=folder, meta=meta, index=index, multi=multi, offsets=offsets.astype(np.int64))


def load_store(doc_id: str, docs_dir: Path = DOCS_DIR) -> DocStore:
    """Load document *doc_id* from its folder and check it is complete.

    Checks: meta.json, source.pdf (size), every page image, the FAISS index,
    the multi-vectors and offsets all exist; the page count agrees across
    meta.json, the index (``ntotal``) and the offsets; and position i holds
    page i+1 everywhere.

    Args:
        doc_id (str): The 12-character document ID.
        docs_dir (Path): Folder holding all documents (default backend/data/docs).

    Returns:
        DocStore: The loaded store; multi-vectors as normalized float32.

    Raises:
        StoreError: If the folder is missing, incomplete or inconsistent.
    """
    return _load_folder(doc_dir(doc_id, docs_dir), doc_id)


# --------------------------------------------------------------------------
# Checking an incoming PDF
# --------------------------------------------------------------------------

def max_pdf_pages() -> int:
    """Return the page limit for one PDF (MAX_PDF_PAGES, default 50).

    Raises:
        MissingConfigError: If MAX_PDF_PAGES is not a whole number of at least 1.
    """
    limit = get_int("MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES)
    if limit < 1:
        raise MissingConfigError("MAX_PDF_PAGES must be at least 1.")
    return limit


def check_pdf(pdf_path: str | os.PathLike, max_pages: int | None = None) -> int:
    """Check that a file is a readable PDF within the page limit; return its page count.

    Meant to run before ``index_pdf``, so a bad or too-long file is refused
    before any rendering or embedding. It only opens the PDF to count pages;
    no text is read.

    Args:
        pdf_path: Path to the file.
        max_pages (int | None): Page limit; None means ``max_pdf_pages()``.

    Returns:
        int: The number of pages.

    Raises:
        FileNotFoundError: If the path does not exist or is not a file.
        PdfError: If the file is not a PDF, cannot be opened, is password
            protected, has no pages, or has more than *max_pages* pages.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    limit = max_pdf_pages() if max_pages is None else max_pages
    with open(path, "rb") as f:
        if b"%PDF-" not in f.read(PDF_HEADER_BYTES):
            raise PdfError(f"{path.name} is not a PDF file.")
    try:
        with pymupdf.open(path, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise PdfError(f"{path.name} is password protected; remove the password and try again.")
            pages = pdf.page_count
    except pymupdf.FileDataError:
        raise PdfError(f"{path.name} could not be opened; it may be damaged.") from None
    if pages == 0:
        raise PdfError(f"{path.name} has no pages.")
    if pages > limit:
        raise PdfError(f"{path.name} has {pages} pages; the limit is {limit} pages (MAX_PDF_PAGES).")
    return pages


# --------------------------------------------------------------------------
# Indexing
# --------------------------------------------------------------------------

def staging_dir(doc_id: str, docs_dir: Path = DOCS_DIR) -> Path:
    """The temporary folder this process builds document *doc_id* in."""
    return Path(docs_dir) / f"{doc_id}.tmp-{os.getpid()}"


def index_pdf(
    pdf_path: str | os.PathLike,
    docs_dir: Path = DOCS_DIR,
    source_name: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> str:
    """Render, embed and store one PDF; return its doc_id.

    If the document is already fully indexed with the same model and DPI,
    nothing is redone. Otherwise the folder is built under
    ``<doc_id>.tmp-<pid>`` and renamed to ``<doc_id>`` only after it passes
    ``load_store``'s checks. On any error the temporary folder is deleted.

    Args:
        pdf_path: Path to the PDF.
        docs_dir (Path): Folder holding all documents (default backend/data/docs).
        source_name (str | None): File name to record in meta.json when it differs
            from the path (an upload is saved under another name).
        progress: Called with (stage, pages done, pages in all), where stage is
            "rendering" or "embedding".

    Returns:
        str: The doc_id (first 12 hex characters of the PDF's SHA-256).

    Raises:
        FileNotFoundError: If the PDF does not exist.
        StoreError: If a different PDF already uses this doc_id (a hash-prefix
            collision), or the PDF has no pages.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    docs_dir = Path(docs_dir)
    sha = file_sha256(pdf_path)
    doc_id = sha[:DOC_ID_LEN]
    model = require("JINA_EMBED_MODEL")
    final = doc_dir(doc_id, docs_dir)

    if final.exists():
        try:
            store = load_store(doc_id, docs_dir)
        except StoreError as e:
            log.info("Rebuilding %s: %s", doc_id, e)
        else:
            if store.meta.get("pdf_sha256") != sha:
                raise StoreError(f"doc_id {doc_id} already belongs to a different PDF ({store.meta.get('source_file')}).")
            if store.meta.get("model") == model and store.meta.get("dpi") == RENDER_DPI:
                log.info("Already indexed: %s (%s, %d pages)", doc_id, pdf_path.name, store.page_count)
                return doc_id
            log.info("Rebuilding %s: built with %s at %s DPI", doc_id, store.meta.get("model"), store.meta.get("dpi"))

    # Leftovers from a run that was killed before it could clean up.
    for stale in docs_dir.glob(f"{doc_id}.tmp-*"):
        shutil.rmtree(stale, ignore_errors=True)

    staging = staging_dir(doc_id, docs_dir)
    try:
        staging.mkdir(parents=True)
        shutil.copyfile(pdf_path, staging / SOURCE_PDF)
        if progress is not None:
            progress("rendering", 0, 0)
        images = convert_pdf_to_images(str(staging / SOURCE_PDF), str(staging / PAGES_DIR), dpi=RENDER_DPI)
        if not images:
            raise StoreError(f"{pdf_path.name} has no pages.")
        for i, path in enumerate(images):
            if Path(path).name != Path(page_image_name(position_to_page(i))).name:
                raise StoreError(f"Renderer returned {Path(path).name} at position {i}; expected page {position_to_page(i)}.")
        log.info("Rendered %d page(s) of %s; embedding…", len(images), pdf_path.name)

        if progress is None:
            embeddings = embed_pages(images)
        else:
            progress("embedding", 0, len(images))
            embeddings = embed_pages(images, on_page=lambda done, total: progress("embedding", done, total))
        save_store(staging, embeddings, {
            "doc_id": doc_id,
            "pdf_sha256": sha,
            "source_file": source_name or pdf_path.name,
            "model": model,
            "dpi": RENDER_DPI,
        })
        _load_folder(staging, doc_id)  # never publish a folder load_store would reject
        _publish(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log.info("Indexed %s -> %s", pdf_path.name, final)
    return doc_id


if __name__ == "__main__":
    # Smoke run: index the first PDF in backend/data/, then reload it.
    # The sample's pages are already in the embedding cache, so this should
    # make 0 API calls; --expect-cached fails the run if any call was made.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    pdf_files = sorted((_BASE / "data").glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"ERROR: No PDF found in {_BASE / 'data'}")

    print("=" * 60)
    print(f"Per-document store | {pdf_files[0].name}")
    print("=" * 60)
    t_start = time.time()
    doc_id = index_pdf(pdf_files[0])
    store = load_store(doc_id)
    total_time = time.time() - t_start

    print(f"\nLoaded {doc_id} from {store.folder.relative_to(_BASE.parent)}")
    print(f"  Model        : {store.meta['model']} ({store.meta['dpi']} DPI)")
    print(f"  Pages        : {store.page_count}")
    print(f"  FAISS index  : {store.index.ntotal} x {store.index.d} (inner product)")
    print(f"  Multi-vectors: {store.multi.shape}")
    for page in range(1, store.page_count + 1):
        entry = store.meta["pages"][page_to_position(page)]
        print(f"    page {page}: {entry['image']}, sent {entry['sent_size']}, multi {store.page_multi(page).shape}")

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  API calls  : {stats.api_calls}")
    print(f"  Cache hits : {stats.cache_hits}")
    print(f"  Tokens used: {stats.tokens:,}")
    print(f"  Total time : {total_time:.1f}s")
    print("=" * 60)

    if "--expect-cached" in sys.argv and stats.api_calls:
        sys.exit(f"FAIL: expected 0 API calls (all cache hits), but made {stats.api_calls}.")
