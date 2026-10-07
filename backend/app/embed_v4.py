"""
embed_v4.py
-----------
Jina Embeddings v4 client (First real answer, task 2).

Turns a page image or a question into two embeddings:
  * one single vector (2048 numbers), for the fast FAISS search, and
  * a set of multi-vectors (N x 128, one per token), for the MaxSim rerank.

Facts this module relies on were measured by backend/scripts/probe_jina_v4.py:
pages use task ``retrieval.passage``, queries ``retrieval.query``; multi-vector
output needs ``return_multivector: true``; images go as bare base64; and the
model only uses ~602K pixels, so pages are shrunk to that size before sending
(~3.9x cheaper, cosine 0.9998 to the full-size vector).

Every vector is cached on disk by a SHA-256 of exactly what was sent, so the
same page or question is never embedded twice. Requests are paced to stay
under the free key's limits, since Jina sends no rate-limit headers.

The jina-clip-v2 baseline lives in embed_images.py and is not touched here.
"""

import base64
import hashlib
import io
import logging
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import requests
from PIL import Image

from .config import get_int, require

log = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent
CACHE_DIR = _BASE / "data" / "cache" / "embeddings"

# From jina-embeddings-v4's preprocessor_config.json (Qwen2-VL image processor):
# the model shrinks every image to width * height <= MAX_PIXELS, with sides
# that are multiples of PATCH (one image token per 28x28 block).
MAX_PIXELS = 602_112  # = 768 * 28 * 28
PATCH = 28

SINGLE_DIM = 2048
MULTI_DIM = 128

TASK_PAGE = "retrieval.passage"
TASK_QUERY = "retrieval.query"

TIMEOUT_SEC = 60
MAX_TRIES = 5
MAX_WAIT_SEC = 120

WINDOW_SEC = 60.0
DEFAULT_RPM = 100
DEFAULT_TPM = 100_000
# Measured by the probe for a page resized to fit MAX_PIXELS. Used as the
# token estimate for an image until a real image call has been seen.
FIRST_IMAGE_TOKEN_ESTIMATE = 7_360


@dataclass
class Embedding:
    """The two embeddings of one page or one query, both L2-normalized float32."""

    single: np.ndarray  # shape (2048,)
    multi: np.ndarray  # shape (N, 128)


@dataclass
class Stats:
    """Running totals for this process, used for logging and the smoke run."""

    api_calls: int = 0
    cache_hits: int = 0
    tokens: int = 0


stats = Stats()


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------

def fit_max_pixels(width: int, height: int) -> tuple[int, int]:
    """Return the size to send an image at, so the model does not shrink it again.

    Images already within MAX_PIXELS are kept as they are. Larger ones are
    shrunk keeping the aspect ratio, with each side rounded down to a multiple
    of PATCH (same rule as Qwen2-VL's ``smart_resize``).

    Args:
        width (int): Image width in pixels.
        height (int): Image height in pixels.

    Returns:
        tuple[int, int]: (new_width, new_height), at most MAX_PIXELS in area.
    """
    if width * height <= MAX_PIXELS:
        return width, height
    scale = math.sqrt(MAX_PIXELS / (width * height))
    new_w = max(PATCH, math.floor(width * scale / PATCH) * PATCH)
    new_h = max(PATCH, math.floor(height * scale / PATCH) * PATCH)
    # Guard against float rounding pushing the area just over the limit.
    while new_w * new_h > MAX_PIXELS:
        if new_w >= new_h:
            new_w -= PATCH
        else:
            new_h -= PATCH
    return new_w, new_h


def prepare_page_png(image_path: str | os.PathLike) -> bytes:
    """Return the exact image bytes to send to Jina for one page.

    Args:
        image_path: Path to the page image (PNG/JPEG).

    Returns:
        bytes: The original file if it is within MAX_PIXELS, otherwise the
            page resized with ``fit_max_pixels`` and re-encoded as PNG.

    Raises:
        FileNotFoundError: If the image file does not exist.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    with Image.open(path) as img:
        if img.width * img.height <= MAX_PIXELS:
            return path.read_bytes()
        resized = img.convert("RGB").resize(fit_max_pixels(img.width, img.height), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------
# Vectors and cache
# --------------------------------------------------------------------------

def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale a vector (or each row of a matrix) to length 1.

    Args:
        vectors (np.ndarray): Shape (D,) for one vector or (N, D) for N rows.

    Returns:
        np.ndarray: float32 array of the same shape, every row of length 1.

    Raises:
        ValueError: If any row is all zeros (a broken embedding).
    """
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero vector; the embedding is broken.")
    return (arr / norms).astype(np.float32)


def cache_key(model: str, task: str, mode: str, kind: str, data: bytes) -> str:
    """Return the SHA-256 cache key for one embedding request.

    Args:
        model (str): Jina model ID, e.g. ``"jina-embeddings-v4"``.
        task (str): ``"retrieval.passage"`` or ``"retrieval.query"``.
        mode (str): ``"single"`` or ``"multi"``.
        kind (str): ``"image"`` or ``"text"``.
        data (bytes): The exact image bytes sent, or the UTF-8 query text.

    Returns:
        str: 64-character hex digest. Any change in any argument changes it.
    """
    digest = hashlib.sha256()
    for part in (model, task, mode, kind):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")  # separator, so ("ab", "c") != ("a", "bc")
    digest.update(data)
    return digest.hexdigest()


def _to_storage(vectors: np.ndarray) -> np.ndarray:
    """Return the array as stored on disk: multi-vectors float16, single float32."""
    return vectors.astype(np.float16 if vectors.ndim == 2 else np.float32)


def cache_save(key: str, vectors: np.ndarray, cache_dir: Path = CACHE_DIR) -> None:
    """Write vectors to ``<cache_dir>/<key>.npy`` (multi-vectors as float16).

    The file is written under a temporary name first and then renamed, so an
    interrupted run never leaves a half-written cache file behind.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_dir / f"{key}.npy"
    tmp = cache_dir / f"{key}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, _to_storage(vectors))
    os.replace(tmp, final)


def cache_load(key: str, cache_dir: Path = CACHE_DIR) -> np.ndarray | None:
    """Return the cached vectors for *key* as normalized float32, or None on a miss.

    A file that cannot be read is treated as a miss (and gets re-embedded).
    """
    path = cache_dir / f"{key}.npy"
    if not path.is_file():
        return None
    try:
        return l2_normalize(np.load(path).astype(np.float32))
    except (OSError, ValueError) as e:
        log.warning("Ignoring unreadable cache file %s (%s)", path.name, e)
        return None


# --------------------------------------------------------------------------
# Pacing
# --------------------------------------------------------------------------

class RateLimiter:
    """Keeps requests and tokens within per-minute limits over a rolling 60 s window.

    ``clock`` and ``sleep`` can be replaced in tests, so the waiting logic can
    be checked without real waiting.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self._clock = clock
        self._sleep = sleep
        self._events: deque[tuple[float, int]] = deque()  # (time, tokens), oldest first

    def _prune(self, now: float) -> None:
        """Drop calls older than the window."""
        while self._events and now - self._events[0][0] >= WINDOW_SEC:
            self._events.popleft()

    def wait_time(self, tokens: int) -> float:
        """Return how many seconds to wait before a call costing *tokens* fits.

        A call bigger than the whole token budget only waits for an empty window.
        """
        now = self._clock()
        self._prune(now)
        tokens = min(tokens, self.tpm)
        count = len(self._events)
        used = sum(t for _, t in self._events)
        if count + 1 <= self.rpm and used + tokens <= self.tpm:
            return 0.0
        # Walk forward through the oldest calls until enough of them have expired.
        for event_time, event_tokens in self._events:
            count -= 1
            used -= event_tokens
            if count + 1 <= self.rpm and used + tokens <= self.tpm:
                return event_time + WINDOW_SEC - now
        return 0.0  # unreachable: an empty window always fits

    def acquire(self, tokens: int) -> None:
        """Sleep until a call costing *tokens* fits within the limits."""
        while (wait := self.wait_time(tokens)) > 0:
            log.info("Pacing: waiting %.1fs to stay under %d RPM / %d TPM", wait, self.rpm, self.tpm)
            self._sleep(wait)

    def record(self, tokens: int) -> None:
        """Remember a finished call and the tokens it actually used."""
        self._events.append((self._clock(), tokens))


_limiter: RateLimiter | None = None
_image_token_estimate = FIRST_IMAGE_TOKEN_ESTIMATE


def _get_limiter() -> RateLimiter:
    """Return the shared limiter, creating it from config on first use."""
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(get_int("JINA_RPM_LIMIT", DEFAULT_RPM), get_int("JINA_TPM_LIMIT", DEFAULT_TPM))
    return _limiter


def _estimate_tokens(kind: str, data: bytes) -> int:
    """Guess a call's token cost before making it (deliberately on the high side)."""
    if kind == "image":
        return _image_token_estimate
    return len(data) // 2 + 16


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def _retry_after_seconds(response: requests.Response) -> float | None:
    """Return the server's ``retry-after`` value in seconds, or None if absent/unreadable."""
    value = response.headers.get("retry-after")
    try:
        return max(float(value), 1.0) if value else None
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


def _post(payload: dict) -> dict:
    """Send one embeddings request and return the JSON body of the 200 response.

    Retries 429, 5xx and network errors up to MAX_TRIES times, waiting for
    ``retry-after`` when the server sends it and otherwise backing off
    2, 4, 8... seconds (capped at MAX_WAIT_SEC).

    Raises:
        RuntimeError: On any other HTTP error, or when every try failed.
    """
    url = require("JINA_EMBED_URL")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {require('JINA_API_KEY')}",
    }
    backoff = 2.0
    for attempt in range(1, MAX_TRIES + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT_SEC)
        except (requests.Timeout, requests.ConnectionError) as e:
            reason, wait = f"network error ({type(e).__name__})", backoff
        else:
            if response.status_code == 200:
                return response.json()
            if response.status_code != 429 and response.status_code < 500:
                raise RuntimeError(
                    f"Jina API rejected the request (HTTP {response.status_code}): {response.text[:500]}"
                )
            reason = f"HTTP {response.status_code}"
            wait = _retry_after_seconds(response) or backoff
        if attempt == MAX_TRIES:
            raise RuntimeError(f"Jina request failed after {MAX_TRIES} tries: {reason}")
        wait = min(wait, MAX_WAIT_SEC)
        log.warning("Jina %s; waiting %.0fs before try %d/%d", reason, wait, attempt + 1, MAX_TRIES)
        time.sleep(wait)
        backoff *= 2
    raise AssertionError("unreachable")


def _parse_vectors(body: dict, mode: str) -> np.ndarray:
    """Pull the vector(s) out of a Jina response and check their shape.

    Returns:
        np.ndarray: (2048,) for ``single``, (N, 128) for ``multi``, float32.

    Raises:
        RuntimeError: If the response does not have the expected shape.
    """
    try:
        item = body["data"][0]
        raw = item["embeddings"] if mode == "multi" else item["embedding"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected Jina response (top-level keys: {list(body)})") from e
    arr = np.asarray(raw, dtype=np.float32)
    if mode == "single" and arr.shape != (SINGLE_DIM,):
        raise RuntimeError(f"Expected a {SINGLE_DIM}-dim single vector, got shape {arr.shape}")
    if mode == "multi" and (arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != MULTI_DIM):
        raise RuntimeError(f"Expected (N, {MULTI_DIM}) multi-vectors, got shape {arr.shape}")
    return arr


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------

def _embed_one(kind: str, data: bytes, task: str, mode: str) -> np.ndarray:
    """Return one embedding (single or multi) for an image or text, cache first.

    Args:
        kind (str): ``"image"`` (data = image bytes) or ``"text"`` (data = UTF-8 text).
        data (bytes): Exactly what gets sent (base64-encoded for images).
        task (str): TASK_PAGE or TASK_QUERY.
        mode (str): ``"single"`` or ``"multi"``.

    Returns:
        np.ndarray: L2-normalized float32 vector(s). A fresh result and a
            cache hit return identical values.
    """
    global _image_token_estimate
    model = require("JINA_EMBED_MODEL")
    key = cache_key(model, task, mode, kind, data)

    cached = cache_load(key)
    if cached is not None:
        stats.cache_hits += 1
        log.debug("Cache hit: %s %s %s (%s...)", kind, mode, task, key[:12])
        return cached

    value = base64.b64encode(data).decode("ascii") if kind == "image" else data.decode("utf-8")
    payload = {"model": model, "task": task, "input": [{kind: value}]}
    if mode == "multi":
        payload["return_multivector"] = True

    limiter = _get_limiter()
    estimate = _estimate_tokens(kind, data)
    limiter.acquire(estimate)
    t0 = time.monotonic()
    body = _post(payload)
    elapsed = time.monotonic() - t0
    tokens = int(body.get("usage", {}).get("total_tokens", estimate))
    limiter.record(tokens)
    if kind == "image":
        _image_token_estimate = max(_image_token_estimate, tokens)

    stats.api_calls += 1
    stats.tokens += tokens
    stored = _to_storage(l2_normalize(_parse_vectors(body, mode)))
    cache_save(key, stored)
    log.info("Jina %s %-6s %s: %6d tokens, %.1fs", kind, mode, task, tokens, elapsed)
    return l2_normalize(stored.astype(np.float32))


def embed_page(image_path: str | os.PathLike) -> Embedding:
    """Embed one page image as a passage: one single vector and its multi-vectors.

    Args:
        image_path: Path to the page image.

    Returns:
        Embedding: ``single`` (2048,) and ``multi`` (N, 128), both normalized.
    """
    data = prepare_page_png(image_path)
    return Embedding(
        single=_embed_one("image", data, TASK_PAGE, "single"),
        multi=_embed_one("image", data, TASK_PAGE, "multi"),
    )


def embed_pages(image_paths: list[str | os.PathLike]) -> list[Embedding]:
    """Embed many page images in order, logging progress and totals.

    Args:
        image_paths: Page image paths.

    Returns:
        list[Embedding]: One Embedding per path, in the same order.
    """
    calls0, hits0, tokens0 = stats.api_calls, stats.cache_hits, stats.tokens
    results = []
    for idx, path in enumerate(image_paths, start=1):
        emb = embed_page(path)
        results.append(emb)
        log.info("  [%d/%d] %s -> single %s, multi %s", idx, len(image_paths), Path(path).name,
                 emb.single.shape, emb.multi.shape)
    log.info("Pages done: %d API call(s), %d cache hit(s), %d tokens",
             stats.api_calls - calls0, stats.cache_hits - hits0, stats.tokens - tokens0)
    return results


def embed_query(text: str) -> Embedding:
    """Embed one question as a query: one single vector and its multi-vectors.

    Args:
        text (str): The question, exactly as it will be cached and sent.

    Returns:
        Embedding: ``single`` (2048,) and ``multi`` (N, 128), both normalized.

    Raises:
        ValueError: If the question is empty.
    """
    if not text.strip():
        raise ValueError("Query text is empty.")
    data = text.encode("utf-8")
    return Embedding(
        single=_embed_one("text", data, TASK_QUERY, "single"),
        multi=_embed_one("text", data, TASK_QUERY, "multi"),
    )


if __name__ == "__main__":
    # Smoke run: embed every page of the sample PDF plus one question.
    # Run it twice; pass --expect-cached on the second run to fail if any
    # API call was made.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    _OUTPUT_PAGES_DIR = _BASE / "data" / "output_pages"

    def _page_images() -> list[Path]:
        if not _OUTPUT_PAGES_DIR.is_dir():
            return []
        return sorted(p for p in _OUTPUT_PAGES_DIR.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

    if not _page_images():
        print("No page images found in output_pages/ — rendering the first PDF first…")
        from .pdf_to_image import convert_pdf_to_images

        pdf_files = sorted((_BASE / "data").glob("*.pdf"))
        if not pdf_files:
            sys.exit(f"ERROR: No PDF found in {_BASE / 'data'}")
        convert_pdf_to_images(str(pdf_files[0]), str(_OUTPUT_PAGES_DIR))

    question = "What is the main topic of this document?"
    print("=" * 60)
    print(f"Jina v4 embedding client | model={require('JINA_EMBED_MODEL')}")
    print("=" * 60)

    t_start = time.time()
    pages = _page_images()
    page_embs = embed_pages(pages)
    query_emb = embed_query(question)
    total_time = time.time() - t_start

    print(f"\nQuery {question!r}: single {query_emb.single.shape}, multi {query_emb.multi.shape}")
    print("Single-vector cosine, query vs. each page (sanity check, not retrieval):")
    for path, emb in zip(pages, page_embs):
        print(f"  {path.name}: {float(query_emb.single @ emb.single):.4f}")

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Pages embedded : {len(page_embs)}")
    print(f"  API calls      : {stats.api_calls}")
    print(f"  Cache hits     : {stats.cache_hits}")
    print(f"  Tokens used    : {stats.tokens:,}")
    print(f"  Total time     : {total_time:.1f}s")
    print("=" * 60)

    if "--expect-cached" in sys.argv and stats.api_calls:
        sys.exit(f"FAIL: expected 0 API calls (all cache hits), but made {stats.api_calls}.")
