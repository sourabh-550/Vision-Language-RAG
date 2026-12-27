"""Test for the DPI comparison with stand-in pages and vectors (no API calls)."""

from types import SimpleNamespace

import numpy as np

from backend.app import eval_dpi
from backend.app.embed_v4 import Embedding


def embedding(*rows) -> Embedding:
    multi = np.array(rows, dtype=np.float32)
    return Embedding(single=multi[0], multi=multi)


def test_both_versions_are_ranked_and_compared(monkeypatch, tmp_path):
    vectors = {"app1": embedding([1, 0]), "app2": embedding([0, 1]),
               "sharp1": embedding([0, 1]), "sharp2": embedding([1, 0])}  # the sharp pages swap places
    questions = [SimpleNamespace(id="q1", question="?", pdf="a.pdf", expected_pages=(1,)),
                 SimpleNamespace(id="q2", question="?", pdf="a.pdf", expected_pages=())]  # no answer: left out
    asked_dpi = []
    fakes = {
        "check_settings": lambda names: None, "require": lambda name: "model", "check_model": lambda store, model: None,
        "load_eval_set": lambda f, pdf_dirs: SimpleNamespace(pdfs={"a.pdf": SimpleNamespace(path="a.pdf")}, questions=questions),
        "index_pdf": lambda path: tmp_path, "PAGES_DIR": tmp_path, "file_sha256": lambda f: "hash", "git_info": lambda: {},
        "load_store": lambda folder: SimpleNamespace(page_count=2, doc_id="a", page_image=lambda p: f"app{p}"),
        "convert_pdf_to_images": lambda pdf, folder, dpi: asked_dpi.append(dpi) or ["sharp1", "sharp2"],
        "embed_pages": lambda paths: [vectors[p] for p in paths], "embed_query": lambda text: embedding([1, 0]),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(eval_dpi, name, fake)

    result = eval_dpi.run(["questions.json"])

    assert asked_dpi == [300]
    assert [q["id"] for q in result["questions"]] == ["q1"]
    assert result["summary"]["150"] == {"hit@1": 1.0, "hit@3": 1.0, "mrr": 1.0}
    assert result["summary"]["300"] == {"hit@1": 0.0, "hit@3": 1.0, "mrr": 0.5}
    assert result["page_vector_cosine"] == {"a.pdf": [0.0, 0.0]}
    text = eval_dpi.to_markdown(result)
    assert "| 300 DPI | 0 of 1 | 1 of 1 | 0.500 |" in text and "top 3 changed: q1" in text
