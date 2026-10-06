"""
embed_images.py
---------------
Phase 3 of the Vision-Language RAG pipeline.

Generates visual embeddings for page images using Jina AI's hosted CLIP API
(https://api.jina.ai/v1/embeddings).
"""

import base64
import mimetypes
import os
import sys
import time

import requests

from .config import require

JINA_EMBEDDING_URL = "https://api.jina.ai/v1/embeddings"
MODEL_NAME = "jina-clip-v2"


def embed_image(image_path: str) -> list[float]:
    """Embed a single image file into a vector using Jina AI's API.

    Args:
        image_path (str): Path to the image file (PNG/JPEG).

    Returns:
        list[float]: Embedding vector representing the image.

    Raises:
        FileNotFoundError: If the image file does not exist.
        RuntimeError: If the Jina AI API request fails.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Read image and convert to base64 data URI
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/png"

    with open(image_path, "rb") as f:
        encoded_data = base64.b64encode(f.read()).decode("utf-8")

    data_uri = f"data:{mime_type};base64,{encoded_data}"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {require('JINA_API_KEY')}",
    }

    payload = {
        "model": MODEL_NAME,
        "input": [{"image": data_uri}],
    }

    max_retries = 5
    backoff_sec = 10.0

    for attempt in range(1, max_retries + 1):
        response = requests.post(JINA_EMBEDDING_URL, headers=headers, json=payload)

        if response.status_code == 200:
            res_json = response.json()
            try:
                embedding = res_json["data"][0]["embedding"]
                return embedding
            except (KeyError, IndexError) as e:
                raise RuntimeError(f"Unexpected response format from Jina API: {res_json}") from e

        if response.status_code == 429:
            if attempt < max_retries:
                print(
                    f"    [Rate limit 429 hit] Waiting {backoff_sec:.0f}s before retry {attempt}/{max_retries}…",
                    file=sys.stderr,
                )
                time.sleep(backoff_sec)
                backoff_sec *= 1.5
                continue

        print(f"Error from Jina API (HTTP {response.status_code}):", file=sys.stderr)
        print(response.text, file=sys.stderr)
        raise RuntimeError(
            f"Jina API request failed with status code {response.status_code}: {response.text}"
        )



def embed_page_images(image_paths: list[str]) -> dict[str, list[float]]:
    """Embed a list of image files and return a map of path -> embedding vector.

    Args:
        image_paths (list[str]): Ordered list of paths to image files.

    Returns:
        dict[str, list[float]]: Mapping of image path to embedding vector.
    """
    results = {}
    print(f"Embedding {len(image_paths)} image(s) using Jina AI ({MODEL_NAME})…")

    for idx, path in enumerate(image_paths, start=1):
        filename = os.path.basename(path)
        t0 = time.time()
        vector = embed_image(path)
        elapsed = time.time() - t0

        results[path] = vector
        print(f"  [{idx}/{len(image_paths)}] {filename} -> {len(vector)}-dim vector ({elapsed:.2f}s)")

    return results


if __name__ == "__main__":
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
    print("Jina AI Vision Embedding Module")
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
    print(f"  Total processing time : {total_time:.2f}s")
    print("=" * 60)
