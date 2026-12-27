"""Checks on the Kaggle benchmark notebook that need no GPU and no download.

The notebook can't import our code on Kaggle, so it holds copies of a few search
functions. These tests run the notebook's own cells and compare them with the
originals, then run its last steps on a tiny made-up benchmark.
"""

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app import embed_v4, eval_text_baseline
from backend.app.search import maxsim

NOTEBOOK = Path(__file__).resolve().parents[2] / "eval" / "kaggle" / "vidore_v3.ipynb"
IMPORTS = "import glob, io, json, math, os, re, time\nfrom collections import Counter, defaultdict\nimport numpy as np\n"


def cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def cell_with(text):
    found = [c for c in cells() if text in c]
    assert len(found) == 1, f"{len(found)} cells hold {text!r}"
    return found[0]


@pytest.fixture
def nb():
    space = {}
    exec(IMPORTS + cell_with("# scoring functions"), space)
    return space


def test_page_size_rule_matches_the_backend(nb):
    for size in [(1240, 1754), (1700, 2200), (2200, 1700), (500, 700), (4000, 400)]:
        assert nb["fit_max_pixels"](*size) == embed_v4.fit_max_pixels(*size)


def test_keyword_search_matches_the_backend(nb):
    rng = random.Random(1)
    words = ["revenue", "profit", "store", "north", "south", "2021", "margin", "q3", "fy26"]
    pages = [[rng.choice(words) for _ in range(rng.randint(3, 30))] for _ in range(12)]
    question = "What was the profit margin of the south store in 2021?"
    assert nb["words_of"]("1,450 crore in Q3FY26") == eval_text_baseline.words_of("1,450 crore in Q3FY26")
    scores = nb["BM25"](pages).scores(question)
    for page, expected in eval_text_baseline.bm25_rank(question, pages):
        assert scores[page - 1] == pytest.approx(expected)


def test_metrics_by_hand(nb):
    relevant = {7: 2, 9: 1}
    assert nb["ndcg_at"]([7, 9, 1], relevant, 5) == pytest.approx(1.0)
    best = 2 + 1 / math.log2(3)
    assert nb["ndcg_at"]([1, 7, 2], relevant, 5) == pytest.approx((2 / math.log2(3)) / best)
    assert nb["recall_at"]([1, 7, 2], relevant, 5) == 0.5
    assert nb["score"]([1, 2, 3, 7], relevant)["hit@3"] == 0.0


def test_the_last_steps_run_on_a_tiny_benchmark(nb, tmp_path, capsys):
    rng = np.random.default_rng(0)
    corpus_rows = {"corpus_id": list(range(100, 130)), "markdown": [f"page about topic{i}" for i in range(29)] + [None]}
    pages = rng.normal(size=(30, 8))
    pages /= np.linalg.norm(pages, axis=1, keepdims=True)

    class Corpus:
        def __len__(self):
            return 30

        def __getitem__(self, key):
            return {"image": list(range(30))[key]} if isinstance(key, slice) else corpus_rows[key]

    queries = [{"query_id": i, "language": "english", "query": f"topic{i}", "content_type": ["Table"]} for i in range(12)]
    queries += [{"query_id": 50, "language": "french", "query": "sujet", "content_type": ["Text"]}]
    qrels = [{"query_id": i, "corpus_id": 100 + i, "score": 2} for i in range(12)]
    tables = {"corpus": Corpus(), "queries": queries, "qrels": qrels}
    asked = iter(range(12))
    nb.update(
        SUBSETS=["tiny"], BATCH=4, CANDIDATES=20, MODEL="m", REVISION="r", cosines=[0.999],
        torch=SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda i: "none")),
        embed_images=lambda batch: (pages[batch], [pages[[i]] for i in batch]),
        embed_question=lambda text: (lambda i: (pages[i], pages[[i]]))(next(asked)),
        maxsim=maxsim,
    )
    nb["load_dataset"] = lambda repo, table, split: tables[table]
    exec(cell_with("def load_subset").replace("from datasets import load_dataset", ""), nb)
    exec(cell_with("def search(subset)"), nb)
    exec(cell_with("report = ").replace("/kaggle/working", tmp_path.as_posix()), nb)

    saved = json.loads((tmp_path / "vidore_v3_results.json").read_text())["subsets"]["tiny"]
    assert (saved["pages"], saved["questions"]) == (30, 12)  # the French question is left out
    assert saved["overall"]["v4 + maxsim"]["ndcg@10"] == pytest.approx(1.0)
    assert saved["overall"]["bm25"]["hit@3"] == 1.0
    assert "| Table | 12 |" in (tmp_path / "vidore_v3_results.md").read_text()


@pytest.mark.parametrize("free_gb, loads", [(15.6, True), (0.003, False)])
def test_model_cell_run_again_removes_the_old_copy_first(free_gb, loads):
    """Two copies don't fit on the GPU, so a second run must drop the first or say what to do."""
    events = []

    class Model:
        processor = "new processor"

        def to(self, device):
            return self

        def eval(self):
            return self

    def load(*args, **kwargs):
        assert "model" not in space, "the old copy was still there"
        events.append("load")
        return Model()

    cuda = SimpleNamespace(empty_cache=lambda: events.append("empty"), memory_allocated=lambda: 7.9e9,
                           mem_get_info=lambda: (free_gb * 1e9, 15.6e9))
    space = {"torch": SimpleNamespace(cuda=cuda, float16="f16"), "MODEL": "m", "REVISION": "r",
             "AutoModel": SimpleNamespace(from_pretrained=load), "model": "old copy", "processor": "old"}
    code = cell_with("AutoModel.from_pretrained").replace("from transformers import AutoModel", "")
    if loads:
        exec(code, space)
        assert events == ["empty", "load"] and space["processor"] == "new processor"
    else:
        with pytest.raises(AssertionError, match="Restart & clear"):
            exec(code, space)
        assert "load" not in events
