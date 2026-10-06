"""
pdf_to_image.py
---------------
Phase 2 of the Vision-Language RAG pipeline.

Converts every page of a PDF file into a PNG image so that a
vision-language model can process the pages visually downstream.
No text extraction, no OCR — pure PDF → image conversion.
"""

import os
import pymupdf as fitz  # PyMuPDF (fitz alias kept for API compatibility)


def convert_pdf_to_images(
    pdf_path: str,
    output_dir: str,
    dpi: int = 150,
) -> list[str]:
    """Convert each page of a PDF to a PNG image file.

    Uses PyMuPDF (fitz) to render pages at the specified DPI and saves
    them as ``page_1.png``, ``page_2.png``, … in *output_dir*.

    Args:
        pdf_path (str): Absolute or relative path to the source PDF file.
        output_dir (str): Directory where the rendered PNG images will be
            saved.  Created automatically if it does not already exist.
        dpi (int, optional): Resolution used when rendering each page.
            Higher values produce sharper images at the cost of larger
            file sizes.  Defaults to 150.

    Returns:
        list[str]: Ordered list of absolute paths to the saved PNG files,
            one entry per page (``page_1.png`` first, last page last).

    Raises:
        FileNotFoundError: If *pdf_path* does not point to an existing file.
        fitz.FileDataError: If the file at *pdf_path* is not a valid PDF.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # PyMuPDF zoom factor: 72 pt/inch is the PDF baseline resolution
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    saved_paths: list[str] = []

    with fitz.open(pdf_path) as pdf_document:
        for page_index in range(len(pdf_document)):
            page = pdf_document[page_index]

            # Render the page to a pixel map (RGB, no alpha channel)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)

            # Page numbers are 1-based in the filename
            filename = f"page_{page_index + 1}.png"
            output_path = os.path.join(output_dir, filename)

            pixmap.save(output_path)
            saved_paths.append(os.path.abspath(output_path))

    return saved_paths


# ---------------------------------------------------------------------------
# Quick smoke-test (from the repo root): python -m backend.app.pdf_to_image
# Auto-detects the first PDF found in backend/data/
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    _DATA_DIR = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "data")
    )
    _OUTPUT_DIR = os.path.join(_DATA_DIR, "output_pages")

    # Auto-detect: collect all .pdf files in backend/data/
    pdf_files = sorted(
        f for f in os.listdir(_DATA_DIR) if f.lower().endswith(".pdf")
    )

    if not pdf_files:
        print(
            f"ERROR: No PDF files found in {_DATA_DIR}",
            file=sys.stderr,
        )
        sys.exit(1)

    if len(pdf_files) > 1:
        print(f"Found {len(pdf_files)} PDFs in {_DATA_DIR}:")
        for name in pdf_files:
            print(f"  {name}")
        print(f"Using: {pdf_files[0]}\n")
    else:
        print(f"Auto-detected PDF: {pdf_files[0]}")

    _PDF_PATH = os.path.join(_DATA_DIR, pdf_files[0])

    print(f"Converting: {_PDF_PATH}")
    print(f"Output dir: {os.path.abspath(_OUTPUT_DIR)}")
    print("-" * 50)

    try:
        image_paths = convert_pdf_to_images(_PDF_PATH, _OUTPUT_DIR)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Pages converted: {len(image_paths)}")
    for path in image_paths:
        print(f"  {path}")
