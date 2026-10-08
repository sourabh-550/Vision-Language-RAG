"""
probe_clip_v2.py
----------------
One-off probe for the jina-clip-v2 baseline (First real answer, task 8, part 2a).

The old baseline (embed_images.py) only ever embedded full-size page images
as data URIs and never embedded a question. Before the evaluation runner
depends on clip-v2, this makes a few real calls on ONE page and prints:

  1. The cost and vector of the full 150 DPI page, sent as a data URI (old way).
  2. The same page as bare base64 (same vector?).
  3-4. The same page resized to fit 1024 px and 512 px (cost and cosine to
     the full-size vector), to see whether clip-v2 shrinks images itself.
  5-6. One question without ``task`` and with ``task: "retrieval.query"``
     (accepted? does the vector change?).
  7. If the query task is accepted: the 512 px page with
     ``task: "retrieval.passage"``.

Nothing is saved. The API key is never printed.

Run from the repo root:
    python -m backend.scripts.probe_clip_v2
"""

import base64
import os

from PIL import Image

from backend.app.config import require
from backend.scripts.probe_jina_v4 import cosine, image_to_b64, post_embeddings, rate_headers, report, total_tokens

_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Page 2 of the sample (bar chart + text), as rendered by doc_store at 150 DPI.
PAGE_PATH = os.path.join(_BASE, "data", "docs", "5b73880cf3cc", "pages", "page_2.png")
QUESTION = "What was SmartRetail's revenue in FY 2021?"


def fit_long_side(width: int, height: int, long_side: int) -> tuple[int, int]:
    """Return (width, height) shrunk so the longer side is *long_side*, keeping the aspect ratio."""
    scale = long_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def main() -> None:
    model = require("JINA_CLIP_MODEL")
    print("=" * 72)
    print(f"jina-clip-v2 probe | model={model} | page={os.path.relpath(PAGE_PATH)}")
    print("=" * 72)

    with Image.open(PAGE_PATH) as img:
        page = img.convert("RGB")
    with open(PAGE_PATH, "rb") as f:
        original_b64 = base64.b64encode(f.read()).decode("ascii")
    print(f"Page size: {page.width}x{page.height}, PNG {len(original_b64) * 3 // 4:,} bytes")

    def image_payload(value: str, task: str | None = None) -> dict:
        payload = {"model": model, "input": [{"image": value}]}
        if task:
            payload["task"] = task
        return payload

    vectors = {}
    tokens = {}

    # 1. Old way: full-size page as a data URI.
    payload = image_payload(f"data:image/png;base64,{original_b64}")
    response = post_embeddings(payload)
    body = report("1. Full page, data URI (old embed_images.py way)", payload, response)
    print(f"    rate-limit headers: {rate_headers(response) or 'none'}")
    if body is None:
        return
    vectors["full"], tokens["full"] = body["data"][0]["embedding"], total_tokens(body)

    # 2. Same bytes, bare base64.
    payload = image_payload(original_b64)
    body = report("2. Full page, bare base64", payload, post_embeddings(payload))
    if body:
        print(f"    cosine to call 1: {cosine(body['data'][0]['embedding'], vectors['full']):.6f}")

    # 3-4. Resized copies.
    for label, long_side in (("1024", 1024), ("512", 512)):
        size = fit_long_side(page.width, page.height, long_side)
        payload = image_payload(image_to_b64(page.resize(size, Image.Resampling.BICUBIC)))
        body = report(f"{'3' if long_side == 1024 else '4'}. Page resized to {size[0]}x{size[1]}", payload, post_embeddings(payload))
        if body:
            vectors[label], tokens[label] = body["data"][0]["embedding"], total_tokens(body)
            print(f"    cosine to full size: {cosine(vectors[label], vectors['full']):.6f}")

    # 5-6. Question, without and with the query task.
    payload = {"model": model, "input": [{"text": QUESTION}]}
    body = report("5. Question, no task", payload, post_embeddings(payload))
    q_plain = body["data"][0]["embedding"] if body else None

    payload = {"model": model, "task": "retrieval.query", "input": [{"text": QUESTION}]}
    body = report("6. Question, task=retrieval.query", payload, post_embeddings(payload))
    q_task = body["data"][0]["embedding"] if body else None
    if q_plain and q_task:
        print(f"    cosine to call 5 (no task): {cosine(q_task, q_plain):.6f}")

    # 7. Only if the query task exists: does a passage task change the page vector?
    if q_task and "512" in vectors:
        size = fit_long_side(page.width, page.height, 512)
        payload = image_payload(image_to_b64(page.resize(size, Image.Resampling.BICUBIC)), "retrieval.passage")
        body = report("7. 512 px page, task=retrieval.passage", payload, post_embeddings(payload))
        if body:
            print(f"    cosine to call 4 (no task): {cosine(body['data'][0]['embedding'], vectors['512']):.6f}")

    print("\n" + "=" * 72)
    print("Summary (question vs page cosine, no task, for each page size):")
    if q_plain:
        for label, vec in vectors.items():
            print(f"  {label:>5}: page tokens {tokens[label]:>6,}  question-page cosine {cosine(q_plain, vec):.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
