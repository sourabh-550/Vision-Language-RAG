"""
probe_jina_v4.py
----------------
One-off probe for the Jina Embeddings v4 API (First real answer, task 1).

Makes a few real calls to /v1/embeddings and prints the shape of each
response, so the v4 embedding client can be built on facts, not guesses:

  1. Which ``task`` values the API accepts (query vs. page).
  2. Which option turns on multi-vector output.
  3. Whether an image needs a ``data:`` prefix or bare base64.
  4-6. Vector sizes and token counts for a page and a query, in both modes.
  7. How the image size we send changes the token cost (full / half / max).
  8. Rate-limit headers and an estimate of pages per minute on the free key.

Nothing is saved. The API key is never printed.

Run from the repo root:
    python -m backend.scripts.probe_jina_v4
"""

import base64
import io
import math
import os
import sys
import time

import numpy as np
import requests
from PIL import Image

from backend.app.config import require

_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAGE_PATH = os.path.join(_BASE, "data", "output_pages", "page_1.png")
QUESTION = "What is the main topic of this document?"

TIMEOUT_SEC = 60
MAX_TRIES = 5
MAX_WAIT_SEC = 120

# From jina-embeddings-v4's preprocessor_config.json (Qwen2-VL image processor):
# the model resizes every image so that width * height <= MAX_PIXELS and both
# sides are multiples of PATCH (one image token per 28x28 block).
MAX_PIXELS = 602_112  # = 768 * 28 * 28
PATCH = 28

# Free-key limits from Jina's pricing page (checked 2026-10-07).
FREE_RPM = 100
FREE_TPM = 100_000


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def post_embeddings(payload: dict) -> requests.Response:
    """Send one request to the Jina embeddings endpoint, retrying when allowed.

    Args:
        payload (dict): The JSON request body.

    Returns:
        requests.Response: The final response. A 4xx other than 429 is
            returned as-is (not raised), because the probe wants to see
            which requests the API rejects.

    Raises:
        RuntimeError: If every try failed with 429 / 5xx / a network error.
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
            if response.status_code != 429 and response.status_code < 500:
                return response
            reason = f"HTTP {response.status_code}"
            wait = _retry_after_seconds(response) or backoff
        if attempt == MAX_TRIES:
            raise RuntimeError(f"Jina request failed after {MAX_TRIES} tries: {reason}")
        wait = min(wait, MAX_WAIT_SEC)
        print(f"    [{reason}] waiting {wait:.0f}s before try {attempt + 1}/{MAX_TRIES}", file=sys.stderr)
        time.sleep(wait)
        backoff *= 2
    raise AssertionError("unreachable")


def _retry_after_seconds(response: requests.Response) -> float | None:
    """Return the server's ``retry-after`` value in seconds, or None if absent/unreadable."""
    value = response.headers.get("retry-after")
    try:
        return max(float(value), 1.0) if value else None
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def image_to_b64(image: Image.Image) -> str:
    """Encode a PIL image as PNG and return bare base64 text (no ``data:`` prefix)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def fit_max_pixels(width: int, height: int) -> tuple[int, int]:
    """Return the size the v4 processor would resize (width, height) to.

    Same rule as Qwen2-VL's ``smart_resize`` for large images: shrink keeping
    the aspect ratio until width * height <= MAX_PIXELS, with each side
    rounded down to a multiple of PATCH.
    """
    scale = min(1.0, math.sqrt(MAX_PIXELS / (width * height)))
    new_w = max(PATCH, math.floor(width * scale / PATCH) * PATCH)
    new_h = max(PATCH, math.floor(height * scale / PATCH) * PATCH)
    return new_w, new_h


def shown_fields(payload: dict) -> dict:
    """Return the request fields with the (long) ``input`` replaced by a short label."""
    fields = {k: v for k, v in payload.items() if k != "input"}
    item = payload["input"][0]
    kind = next(iter(item))
    value = item[kind]
    fields["input"] = f"[{{'{kind}': " + (repr(value) if kind == "text" else f"<{len(value):,} chars, starts {value[:22]!r}>") + "}]"
    return fields


def vectors_of(body: dict) -> tuple[str, list]:
    """Return ("single", [vec]) or ("multi", [vec, vec, ...]) for data[0] of a response."""
    item = body["data"][0]
    if "embeddings" in item:
        return "multi", item["embeddings"]
    return "single", [item["embedding"]]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors (1.0 = same direction)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def report(label: str, payload: dict, response: requests.Response) -> dict | None:
    """Print one call's outcome and return the parsed JSON body on HTTP 200, else None."""
    print(f"\n--- {label}")
    print(f"    request fields: {shown_fields(payload)}")
    if response.status_code != 200:
        print(f"    HTTP {response.status_code}: {response.text[:300]}")
        return None
    body = response.json()
    mode, vecs = vectors_of(body)
    lengths = sorted({len(v) for v in vecs})
    norm = float(np.linalg.norm(vecs[0]))
    print(f"    HTTP 200, {mode}-vector: {len(vecs)} vector(s), length(s) {lengths}, first-vector L2 norm {norm:.4f}")
    print(f"    first values: {[round(x, 4) for x in vecs[0][:3]]}")
    print(f"    usage: {body.get('usage')}")
    return body


def rate_headers(response: requests.Response) -> dict:
    """Return the response headers that look rate-limit related."""
    keys = ("ratelimit", "limit", "retry", "quota")
    return {k: v for k, v in response.headers.items() if any(s in k.lower() for s in keys)}


def total_tokens(body: dict) -> int:
    """Return usage.total_tokens from a response body."""
    return int(body["usage"]["total_tokens"])


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------

def main() -> None:
    """Run every probe step in order and print a summary of what worked."""
    model = require("JINA_EMBED_MODEL")
    require("JINA_EMBED_URL")
    require("JINA_API_KEY")
    print("=" * 72)
    print(f"Jina v4 probe | model={model} | page={os.path.basename(PAGE_PATH)}")
    print("=" * 72)

    page = Image.open(PAGE_PATH).convert("RGB")
    full_w, full_h = page.size
    working: dict[str, object] = {}

    # 1. task values (text only, cheap)
    print("\n[1] task values — same text, different task")
    task_vecs: dict[str, list[float]] = {}
    for task in ("retrieval.query", "retrieval.passage", "retrieval", "not.a.real.task"):
        payload = {"model": model, "task": task, "input": [{"text": QUESTION}]}
        body = report(f"task={task!r}", payload, post_embeddings(payload))
        if body:
            task_vecs[task] = vectors_of(body)[1][0]
    if "retrieval.query" in task_vecs and "retrieval.passage" in task_vecs:
        sim = cosine(task_vecs["retrieval.query"], task_vecs["retrieval.passage"])
        print(f"\n    cosine(query, passage) for the same text = {sim:.4f}  (< 1.0 means the task changes the embedding)")
    working["accepted tasks"] = list(task_vecs)

    # 2. multi-vector option (text only)
    print("\n[2] multi-vector option")
    multi_flag = None
    for extra in ({"return_multivector": True}, {"output_type": "multivector"}):
        payload = {"model": model, "task": "retrieval.query", **extra, "input": [{"text": QUESTION}]}
        body = report(f"option {extra}", payload, post_embeddings(payload))
        if body and vectors_of(body)[0] == "multi":
            print("    -> returns multi-vector output")
            multi_flag = multi_flag or extra
        elif body:
            print("    -> accepted but returned a single vector (option ignored)")
    working["multi-vector option"] = multi_flag

    # 3. image format, on a tiny thumbnail (cheap)
    print("\n[3] image format — 64 px wide thumbnail")
    thumb = page.resize((64, round(64 * full_h / full_w)), Image.Resampling.BICUBIC)
    thumb_b64 = image_to_b64(thumb)
    fmt_vecs: dict[str, list[float]] = {}
    for name, value in (("bare base64", thumb_b64), ("data: URI", "data:image/png;base64," + thumb_b64)):
        payload = {"model": model, "task": "retrieval.passage", "input": [{"image": value}]}
        body = report(f"image as {name}", payload, post_embeddings(payload))
        if body:
            fmt_vecs[name] = vectors_of(body)[1][0]
    if len(fmt_vecs) == 2:
        print(f"\n    cosine(bare, data URI) = {cosine(*fmt_vecs.values()):.6f}  (~1.0 means both are read the same)")
    working["image formats that work"] = list(fmt_vecs)
    if not fmt_vecs:
        sys.exit("No image format worked; stopping before the full-size calls.")
    use_prefix = "bare base64" not in fmt_vecs

    def page_input(image: Image.Image) -> dict:
        b64 = image_to_b64(image)
        return {"image": ("data:image/png;base64," + b64) if use_prefix else b64}

    # 4. full page, single-vector
    print(f"\n[4] full page {full_w}x{full_h}, single-vector")
    payload = {"model": model, "task": "retrieval.passage", "input": [page_input(page)]}
    resp_full = post_embeddings(payload)
    full_body = report("page, single", payload, resp_full)

    # 5. full page, multi-vector
    print(f"\n[5] full page {full_w}x{full_h}, multi-vector")
    full_multi_body = None
    if multi_flag:
        payload = {"model": model, "task": "retrieval.passage", **multi_flag, "input": [page_input(page)]}
        full_multi_body = report("page, multi", payload, post_embeddings(payload))
    else:
        print("    skipped: no multi-vector option worked in step 2")

    # 6. query, both modes
    print("\n[6] question as a query, both modes")
    payload = {"model": model, "task": "retrieval.query", "input": [{"text": QUESTION}]}
    query_body = report("query, single", payload, post_embeddings(payload))
    query_multi_body = None
    if multi_flag:
        payload = {"model": model, "task": "retrieval.query", **multi_flag, "input": [{"text": QUESTION}]}
        query_multi_body = report("query, multi", payload, post_embeddings(payload))

    # 7. image size vs. token cost
    half_size = (full_w // 2, round(full_h / 2))
    max_size = fit_max_pixels(full_w, full_h)
    print(f"\n[7] image size vs. cost — half width {half_size[0]}x{half_size[1]}, max-pixels fit {max_size[0]}x{max_size[1]}")
    sized_bodies: dict[str, dict | None] = {"full": full_body}
    for name, size in (("half", half_size), ("max-fit", max_size)):
        resized = page.resize(size, Image.Resampling.BICUBIC)
        payload = {"model": model, "task": "retrieval.passage", "input": [page_input(resized)]}
        sized_bodies[name] = report(f"page {name}, single", payload, post_embeddings(payload))

    sizes = {"full": (full_w, full_h), "half": half_size, "max-fit": max_size}
    print(f"\n    {'size':<8} {'pixels':>12} {'sent':>11} {'total_tokens':>13} {'cosine vs full':>15}")
    for name, (w, h) in sizes.items():
        body = sized_bodies[name]
        tokens = f"{total_tokens(body):,}" if body else "failed"
        sim = f"{cosine(vectors_of(full_body)[1][0], vectors_of(body)[1][0]):.4f}" if body and full_body else "-"
        print(f"    {name:<8} {w * h:>12,} {f'{w}x{h}':>11} {tokens:>13} {sim:>15}")

    # 8. rate limits
    print("\n[8] rate limits")
    headers = rate_headers(resp_full)
    print(f"    rate-limit-like headers on the full-page response: {headers or 'none sent'}")
    for name, body in sized_bodies.items():
        if body:
            per_page = total_tokens(body)
            pages = min(FREE_RPM, FREE_TPM // per_page)
            print(f"    {name:<8}: {per_page:,} tokens/page -> about {pages} pages/min on the free key "
                  f"(min of {FREE_RPM} RPM and {FREE_TPM:,} TPM / tokens per page)")

    # Summary
    print("\n" + "=" * 72)
    print("WORKING REQUEST FIELDS")
    for key, value in working.items():
        print(f"  {key:<24}: {value}")
    print(f"  {'image value':<24}: {'data:image/png;base64,<b64>' if use_prefix else 'bare base64'}")
    if full_body:
        print(f"  {'page single dims':<24}: {len(vectors_of(full_body)[1][0])}")
    if full_multi_body:
        vecs = vectors_of(full_multi_body)[1]
        print(f"  {'page multi':<24}: {len(vecs)} vectors x {len(vecs[0])} dims")
    if query_body:
        print(f"  {'query single dims':<24}: {len(vectors_of(query_body)[1][0])}")
    if query_multi_body:
        vecs = vectors_of(query_multi_body)[1]
        print(f"  {'query multi':<24}: {len(vecs)} vectors x {len(vecs[0])} dims")
    print("=" * 72)


if __name__ == "__main__":
    main()
