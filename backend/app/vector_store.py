"""
vector_store.py
----------------
Phase 4 of the Vision-Language RAG pipeline.

Manages FAISS vector indexing for image embeddings. Converts high-dimensional
embedding vectors into a FAISS flat L2 index, handles persistence to disk, and
maintains index-to-image-path mapping metadata.
"""

import json
import os
import sys
import faiss
import numpy as np

from .embed_images import embed_page_images


def build_faiss_index(embeddings: dict[str, list[float]]) -> tuple[faiss.IndexFlatL2, list[str]]:
    """Build a FAISS L2 flat index from a mapping of image paths to embedding vectors.

    Args:
        embeddings (dict[str, list[float]]): Dict mapping image file paths to vector lists.

    Returns:
        tuple[faiss.IndexFlatL2, list[str]]:
            - FAISS index containing the added vectors.
            - Ordered list of image paths corresponding to index IDs 0..N-1.

    Raises:
        ValueError: If embeddings dict is empty.
    """
    if not embeddings:
        raise ValueError("Cannot build FAISS index from an empty embeddings dictionary.")

    image_paths = list(embeddings.keys())
    vector_list = [embeddings[path] for path in image_paths]

    # Convert to float32 numpy matrix (N, D)
    vectors_np = np.array(vector_list, dtype=np.float32)

    dimension = vectors_np.shape[1]
    print(f"Building FAISS IndexFlatL2 for {len(image_paths)} vectors (dimension={dimension})…")

    index = faiss.IndexFlatL2(dimension)
    index.add(vectors_np)

    print(f"  Successfully added {index.ntotal} vector(s) to FAISS index.")
    return index, image_paths


def save_index(
    index: faiss.Index,
    image_paths: list[str],
    index_path: str,
    mapping_path: str,
) -> None:
    """Save FAISS index and image mapping JSON to disk.

    Args:
        index (faiss.Index): Populated FAISS index.
        image_paths (list[str]): Ordered list of image file paths matching FAISS indices.
        index_path (str): Destination file path for FAISS index binary file.
        mapping_path (str): Destination file path for JSON path mapping file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(mapping_path)), exist_ok=True)

    print(f"Saving FAISS index to: {os.path.abspath(index_path)}")
    faiss.write_index(index, index_path)

    print(f"Saving image mapping to: {os.path.abspath(mapping_path)}")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(image_paths, f, indent=2)

    print("  Index and mapping successfully saved to disk.")


def load_index(index_path: str, mapping_path: str) -> tuple[faiss.Index, list[str]]:
    """Load a FAISS index and its corresponding image path mapping from disk.

    Args:
        index_path (str): Path to FAISS index binary file.
        mapping_path (str): Path to JSON path mapping file.

    Returns:
        tuple[faiss.Index, list[str]]: Loaded FAISS index and ordered image path list.

    Raises:
        FileNotFoundError: If index or mapping file does not exist.
    """
    if not os.path.isfile(index_path):
        raise FileNotFoundError(f"FAISS index file not found: {index_path}")

    if not os.path.isfile(mapping_path):
        raise FileNotFoundError(f"Mapping JSON file not found: {mapping_path}")

    print(f"Loading FAISS index from: {os.path.abspath(index_path)}")
    index = faiss.read_index(index_path)

    print(f"Loading image mapping from: {os.path.abspath(mapping_path)}")
    with open(mapping_path, "r", encoding="utf-8") as f:
        image_paths = json.load(f)

    print(f"  Loaded index with {index.ntotal} vector(s) and {len(image_paths)} mapping path(s).")
    return index, image_paths


if __name__ == "__main__":
    _BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    _OUTPUT_PAGES_DIR = os.path.join(_BASE, "data", "output_pages")
    _INDEX_PATH = os.path.join(_BASE, "data", "faiss_index.bin")
    _MAPPING_PATH = os.path.join(_BASE, "data", "image_mapping.json")

    # Ensure page images exist (run Phase 2 if needed)
    if not os.path.isdir(_OUTPUT_PAGES_DIR) or not any(
        f.lower().endswith((".png", ".jpg", ".jpeg")) for f in os.listdir(_OUTPUT_PAGES_DIR)
    ):
        print("No page images found — running Phase 2 (pdf_to_image) first…")
        from .pdf_to_image import convert_pdf_to_images

        _DATA_DIR = os.path.join(_BASE, "data")
        pdf_files = sorted(f for f in os.listdir(_DATA_DIR) if f.lower().endswith(".pdf"))
        if not pdf_files:
            print(f"ERROR: No PDF found in {_DATA_DIR}", file=sys.stderr)
            sys.exit(1)

        pdf_path = os.path.join(_DATA_DIR, pdf_files[0])
        convert_pdf_to_images(pdf_path, _OUTPUT_PAGES_DIR)

    image_paths = sorted(
        os.path.join(_OUTPUT_PAGES_DIR, f)
        for f in os.listdir(_OUTPUT_PAGES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    print("=" * 60)
    print("FAISS Vector Storage — Index Build & Persistence Test")
    print("=" * 60)

    # 1. Embed images using Phase 3
    embeddings_map = embed_page_images(image_paths)

    # 2. Build index
    print("\n" + "-" * 60)
    index, mapping = build_faiss_index(embeddings_map)

    # 3. Save index
    print("\n" + "-" * 60)
    save_index(index, mapping, _INDEX_PATH, _MAPPING_PATH)

    # 4. Reload index
    print("\n" + "-" * 60)
    loaded_index, loaded_mapping = load_index(_INDEX_PATH, _MAPPING_PATH)

    # 5. Verify round-trip consistency
    print("\n" + "=" * 60)
    print("Verification Results:")
    print(f"  Original image count : {len(image_paths)}")
    print(f"  Vectors in FAISS     : {loaded_index.ntotal}")
    print(f"  Mapping path count   : {len(loaded_mapping)}")

    assert loaded_index.ntotal == len(image_paths), "Vector count mismatch!"
    assert len(loaded_mapping) == len(image_paths), "Mapping count mismatch!"

    print("  SUCCESS: FAISS index saved, reloaded, and vector count matches!")
    print("=" * 60)
