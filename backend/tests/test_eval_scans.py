"""Tests for the scan-like page comparison (no API calls)."""

import numpy as np
from PIL import Image, ImageDraw

from backend.app.embed_v4 import Embedding
from backend.app.eval_scans import METHODS, SCAN, rank_pages, scan_like, to_markdown
from backend.app.eval_retrieval import chance_scores, score_ranking, summarize


def page() -> Image.Image:
    image = Image.new("RGB", (300, 400), "white")
    ImageDraw.Draw(image).rectangle((100, 150, 200, 250), fill="red")
    return image


def test_a_scan_keeps_the_size_loses_color_and_darkens_one_corner():
    scan = scan_like(page(), seed=1)
    pixels = np.asarray(scan).astype(float)
    assert scan.size == (300, 400)
    assert np.allclose(pixels[..., 0], pixels[..., 1]) and np.allclose(pixels[..., 1], pixels[..., 2])
    assert pixels[20:60, 20:60].mean() < pixels[-60:-20, -60:-20].mean() - 20


def test_the_same_seed_gives_the_same_scan_and_another_seed_does_not():
    first = np.asarray(scan_like(page(), seed=1))
    assert np.array_equal(first, np.asarray(scan_like(page(), seed=1)))
    assert not np.array_equal(first, np.asarray(scan_like(page(), seed=2)))


def embedding(*rows) -> Embedding:
    multi = np.array(rows, dtype=np.float32)
    return Embedding(single=multi[0], multi=multi)


def test_pages_are_ranked_by_maxsim_then_single_vector_then_page_number():
    query = embedding([1, 0], [0, 1])
    # Page 1 matches one word, page 2 both; pages 3 and 4 are the same as page 1.
    pages = [embedding([1, 0]), embedding([0, 1], [1, 0]), embedding([1, 0]), embedding([1, 0])]
    assert rank_pages(query, pages) == [2, 1, 3, 4]


def test_the_table_shows_counts_and_chance():
    record = {"id": "q1", "pdf": "a.pdf", "type": "text", "expected_pages": [2],
              "methods": {"clean": {"ranking": [2, 1], **score_ranking([2, 1], [2])},
                          "scan": {"ranking": [1, 2], **score_ranking([1, 2], [2])}},
              "chance": chance_scores(2, 1)}
    text = to_markdown({"created_utc": "now", "scan_settings": SCAN, "summary": {"overall": summarize([record])},
                        "questions": [record]})
    assert "| all | 1 | hit@1 | 1 of 1 | 0 of 1 | 50% |" in text
    assert all(label in text for label in METHODS.values())
