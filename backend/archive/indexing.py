"""
indexing.py
-----------
Phase 3 of the Vision-Language RAG pipeline.

Uploads a PDF document to the ColiVara API, which internally converts each
page into an image, generates ColPali-style visual embeddings, and indexes
them for retrieval.  No local model or GPU needed.
"""

import os
import time

from colivara_py import ColiVara

from config import COLIVARA_API_KEY


def index_document(
    file_path: str,
    document_name: str,
    collection_name: str = "vlrag_documents",
) -> dict:
    """Upload and index a PDF document via the ColiVara API.

    ColiVara will convert each page to an image, run ColPali-style visual
    embeddings, and store everything server-side for later retrieval.

    Args:
        file_path (str): Path to the PDF file to index.
        document_name (str): A human-readable name for the document
            (used as a unique identifier inside the collection).
        collection_name (str, optional): Name of the ColiVara collection
            to store the document in.  Defaults to ``"vlrag_documents"``.

    Returns:
        dict: The response object from ColiVara containing document
            metadata and indexing results.

    Raises:
        FileNotFoundError: If *file_path* does not exist.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    # Initialise the ColiVara client
    client = ColiVara(
        api_key=COLIVARA_API_KEY,
        base_url="https://api.colivara.com",
    )

    print(f"Indexing '{document_name}' from: {os.path.abspath(file_path)}")
    print(f"  Collection: {collection_name}")
    print(f"  Uploading…")

    t0 = time.time()

    # upsert_document handles PDF → image → embedding internally.
    # Note: wait=False submits the job to ColiVara's server-side background queue.
    result = client.upsert_document(
        name=document_name,
        document_path=file_path,
        collection_name=collection_name,
        wait=False,
    )

    elapsed = time.time() - t0

    # Print confirmation
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Document name : {getattr(result, 'name', document_name)}")

    # The response may expose a page count — print it if available
    num_pages = getattr(result, "num_pages", None)
    if num_pages is not None:
        print(f"  Pages indexed : {num_pages}")

    return result


# ---------------------------------------------------------------------------
# Smoke-test: python backend/app/indexing.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    _BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    _DATA_DIR = os.path.join(_BASE, "data")

    # Auto-detect the first PDF in backend/data/
    pdf_files = sorted(
        f for f in os.listdir(_DATA_DIR) if f.lower().endswith(".pdf")
    )

    if not pdf_files:
        print(f"ERROR: No PDF found in {_DATA_DIR}", file=sys.stderr)
        sys.exit(1)

    pdf_path = os.path.join(_DATA_DIR, pdf_files[0])
    doc_name = os.path.splitext(pdf_files[0])[0]

    print("=" * 55)
    print("ColiVara Document Indexing")
    print("=" * 55)

    result = index_document(pdf_path, doc_name)

    print("\n" + "-" * 55)
    print("Full API response:")
    print(result)
