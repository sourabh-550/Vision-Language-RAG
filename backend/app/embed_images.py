"""
embed_images.py
---------------
jina-clip-v2 client: the evaluation baseline (one 1024-dim vector per page or
question). Upgraded in First real answer, task 8 (part 2a) to follow the same
rules as embed_v4.py; ``embed_image`` and ``embed_page_images`` keep their old
signatures so vector_store.py still works.

Facts measured by backend/scripts/probe_clip_v2.py (2026-10-08):
  * Images are cut into 512x512 tiles and cost 4,000 tokens per tile (a
    1241x1754 page = 3 x 4 tiles = 48,000 tokens). Shrinking is not free:
    fit to 1024 px gave cosine 0.9938 to the full-size vector, 512 px only
    0.618. So pages are sent at full size by default (CLIP_IMAGE_MAX_SIDE).
  * Bare base64 and a data URI give the same vector (cosine 0.99998).
  * Questions take ``task: "retrieval.query"`` (it changes the vector, cosine
    0.78 to no task). Images take no task: "retrieval.passage" is a 422.
  * Vectors are about unit length (norms 0.9975-1.0026); we L2-normalize them.

Every vector is cached on disk (same folder and key scheme as embed_v4.py,
with the clip model name in the key), and calls are paced by the Jina limiter
shared with v4, because both models use the same key.
"""

import base64
import io
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .config import require
from .embed_v4 import Stats, cache_key, cache_load, cache_save, get_limiter, l2_normalize
from .ratelimit import request_with_retry

log = logging.getLogger(__name__)

CLIP_DIM = 1024
TASK_QUERY = "retrieval.query"  # text only; images take no task
TILE = 512  # the API cuts images into TILE x TILE tiles...
TOKENS_PER_TILE = 4_000  # ...and charges this much per tile
CLIP_IMAGE_MAX_SIDE: int | None = None  # None = send pages at full size (see the probe facts above)

clip_stats = Stats()  # separate from embed_v4.stats, so each model's tokens can be reported


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

def tile_count(width: int, height: int) -> int:
    """Return how many 512x512 tiles the API cuts a width x height image into."""
    return math.ceil(width / TILE) * math.ceil(height / TILE)


def prepare_clip_image(image_path: str | os.PathLike, max_side: int | None = CLIP_IMAGE_MAX_SIDE) -> bytes:
    """Return the exact image bytes to send for one page.

    Args:
        image_path: Path to the page image (PNG/JPEG).
        max_side (int | None): None keeps the file as it is. Otherwise a page
            whose longer side is above max_side is shrunk to it (aspect ratio
            kept) and re-encoded as PNG.

    Returns:
        bytes: The image bytes to embed (and to build the cache key from).

    Raises:
        FileNotFoundError: If the image file does not exist.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if max_side is None:
        return path.read_bytes()
    with Image.open(path) as img:
        if max(img.size) <= max_side:
            return path.read_bytes()
        scale = max_side / max(img.size)
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        resized = img.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return buffer.getvalue()


def _estimate_tokens(kind: str, data: bytes) -> int:
    """Token cost of a call before making it: exact for images (tiles), generous for text."""
    if kind == "image":
        with Image.open(io.BytesIO(data)) as img:
            return tile_count(img.width, img.height) * TOKENS_PER_TILE
    return len(data) // 2 + 32  # the query task adds ~12 tokens of instructions


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------

def _embed_one(kind: str, data: bytes, task: str | None) -> np.ndarray:
    """Return one normalized (1024,) clip-v2 vector for an image or a text, cache first.

    Args:
        kind (str): ``"image"`` (data = image bytes) or ``"text"`` (data = UTF-8 text).
        data (bytes): Exactly what gets sent (base64-encoded for images).
        task (str | None): TASK_QUERY for questions, None for images.

    Returns:
        np.ndarray: L2-normalized float32 vector. A fresh result and a cache
            hit return identical values.

    Raises:
        RuntimeError: If the response does not hold one 1024-dim vector.
    """
    model = require("JINA_CLIP_MODEL")
    key = cache_key(model, task or "none", "single", kind, data)
    cached = cache_load(key)
    if cached is not None:
        clip_stats.cache_hits += 1
        return cached

    value = base64.b64encode(data).decode("ascii") if kind == "image" else data.decode("utf-8")
    payload = {"model": model, "input": [{kind: value}]}
    if task:
        payload["task"] = task
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {require('JINA_API_KEY')}"}

    limiter = get_limiter()
    estimate = _estimate_tokens(kind, data)
    limiter.acquire(estimate)
    t0 = time.monotonic()
    body = request_with_retry("POST", require("JINA_EMBED_URL"), headers, payload, service="Jina").json()
    elapsed = time.monotonic() - t0
    tokens = int(body.get("usage", {}).get("total_tokens", estimate))
    limiter.record(tokens)

    try:
        vector = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected Jina response (top-level keys: {list(body)})") from e
    if vector.shape != (CLIP_DIM,):
        raise RuntimeError(f"Expected a {CLIP_DIM}-dim clip-v2 vector, got shape {vector.shape}")

    clip_stats.api_calls += 1
    clip_stats.tokens += tokens
    vector = l2_normalize(vector)
    cache_save(key, vector)
    log.info("Jina clip %s: %6d tokens, %.1fs", kind, tokens, elapsed)
    return vector


def embed_page_clip(image_path: str | os.PathLike) -> np.ndarray:
    """Embed one page image with clip-v2 (cached). Returns a normalized (1024,) float32 vector."""
    return _embed_one("image", prepare_clip_image(image_path), None)


def embed_text(text: str) -> np.ndarray:
    """Embed one question with clip-v2 as a query (cached). Returns a normalized (1024,) float32 vector.

    Raises:
        ValueError: If the question is empty.
    """
    if not text.strip():
        raise ValueError("Query text is empty.")
    return _embed_one("text", text.encode("utf-8"), TASK_QUERY)


def embed_image(image_path: str) -> list[float]:
    """Embed a single image file into a vector (old interface, kept for vector_store.py).

    Args:
        image_path (str): Path to the image file (PNG/JPEG).

    Returns:
        list[float]: The normalized 1024-dim embedding.

    Raises:
        FileNotFoundError: If the image file does not exist.
    """
    return embed_page_clip(image_path).tolist()


def embed_page_images(image_paths: list[str]) -> dict[str, list[float]]:
    """Embed a list of image files and return a map of path -> embedding vector.

    Args:
        image_paths (list[str]): Ordered list of paths to image files.

    Returns:
        dict[str, list[float]]: Mapping of image path to embedding vector.
    """
    results = {}
    print(f"Embedding {len(image_paths)} image(s) with {require('JINA_CLIP_MODEL')}…")

    for idx, path in enumerate(image_paths, start=1):
        filename = os.path.basename(path)
        t0 = time.time()
        vector = embed_image(path)
        elapsed = time.time() - t0

        results[path] = vector
        print(f"  [{idx}/{len(image_paths)}] {filename} -> {len(vector)}-dim vector ({elapsed:.2f}s)")

    return results


if __name__ == "__main__":
    # Smoke run: embed the page images in backend/data/output_pages/. Full-size
    # A4 pages cost 48,000 tokens each on a cold cache; a rerun costs nothing.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    _BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    _OUTPUT_PAGES_DIR = os.path.join(_BASE, "data", "output_pages")

    # If output_pages doesn't exist or is empty, run Phase 2 (pdf_to_image) first
    if not os.path.isdir(_OUTPUT_PAGES_DIR) or not any(
        f.lower().endswith((".png", ".jpg", ".jpeg")) for f in os.listdir(_OUTPUT_PAGES_DIR)
    ):
        print("No page images found in output_pages/ — running Phase 2 (pdf_to_image) first…")
        from .pdf_to_image import convert_pdf_to_images

        _DATA_DIR = os.path.join(_BASE, "data")
        pdf_files = sorted(f for f in os.listdir(_DATA_DIR) if f.lower().endswith(".pdf"))
        if not pdf_files:
            print(f"ERROR: No PDF found in {_DATA_DIR}", file=sys.stderr)
            sys.exit(1)

        pdf_path = os.path.join(_DATA_DIR, pdf_files[0])
        print(f"Converting PDF to images: {pdf_path}\n")
        convert_pdf_to_images(pdf_path, _OUTPUT_PAGES_DIR)

    image_paths = sorted(
        os.path.join(_OUTPUT_PAGES_DIR, f)
        for f in os.listdir(_OUTPUT_PAGES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    print("=" * 60)
    print("Jina AI Vision Embedding Module (clip-v2 baseline)")
    print("=" * 60)

    t_start = time.time()
    embeddings_map = embed_page_images(image_paths)
    total_time = time.time() - t_start

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Total images embedded : {len(embeddings_map)}")
    if embeddings_map:
        first_vec = next(iter(embeddings_map.values()))
        print(f"  Vector dimension      : {len(first_vec)}")
    print(f"  API calls / cache hits: {clip_stats.api_calls} / {clip_stats.cache_hits}")
    print(f"  Tokens used           : {clip_stats.tokens:,}")
    print(f"  Total processing time : {total_time:.2f}s")
    print("=" * 60)
