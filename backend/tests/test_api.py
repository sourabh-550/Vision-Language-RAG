"""Tests of the HTTP API (main.py + service.py). Indexing, search and the model are replaced by fakes: no key, no network."""

import io
import json
import threading
import time

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import service as service_module
from backend.app.answer import Answer, AnswerProvider, Citation, DailyLimitError, Usage
from backend.app.doc_store import file_sha256
from backend.app.library import Library
from backend.app.main import create_app
from backend.app.ratelimit import RetriesExhaustedError
from backend.app.search import SearchResult
from backend.app.service import DocumentService
from backend.app.verify import answer_and_check


def make_pdf(pages=2, text="Revenue 1450"):
    with pymupdf.open() as doc:
        for i in range(pages):
            doc.new_page(width=300, height=400).insert_text((40, 60), f"{text} p{i + 1}")
        return doc.tobytes()


class FakeProvider(AnswerProvider):
    name, model = "fake", "fake-model"
    wait = 0.0

    def expected_wait(self, question, page_count):
        return self.wait

    def generate(self, question, pages, retry_note=None):
        raise AssertionError("the tests never call a model")


class World:
    """The fakes behind one test server."""

    def __init__(self, tmp_path):
        self.docs = tmp_path / "docs"
        self.index_error = self.answer_error = None
        self.reply = Answer(True, "1450", [Citation(1, "Revenue 1450")], [1, 2], Usage(10, 5, 15), 1.0, 0.0, 1, "fake", "fake-model")
        self.gate = threading.Event()  # cleared: the answer waits, so a test can look at the progress
        self.gate.set()
        self.index_gate = threading.Event()
        self.index_gate.set()
        self.asked = []
        self.provider = FakeProvider()
        self.service = DocumentService(Library(tmp_path / "test.db"), self.docs, tmp_path / "uploads",
                                       index=self.index, find=self.find, reply=self.answer, provider=self.provider)

    def index(self, path, docs_dir, source_name, progress):
        progress("rendering", 0, 0)
        progress("embedding", 1, 2)
        assert self.index_gate.wait(5)
        if self.index_error:
            raise self.index_error
        folder = docs_dir / file_sha256(path)[:12]
        (folder / "pages").mkdir(parents=True)
        (folder / "source.pdf").write_bytes(path.read_bytes())
        with pymupdf.open(path) as pdf:
            for i, page in enumerate(pdf, start=1):
                page.get_pixmap(dpi=150).save(folder / "pages" / f"page_{i}.png")
            count = pdf.page_count
        (folder / "meta.json").write_text(json.dumps({"source_file": source_name, "page_count": count,
                                                      "source_bytes": 1, "created_at": "t"}))

    def find(self, doc_id, question, top_k, docs_dir):
        return [SearchResult(p, docs_dir / "x.png", 0.5, 3 - p, 9.0 - p, 0.7) for p in (1, 2)]

    def answer(self, question, results, pdf, provider, retry):
        self.asked.append(question)
        assert self.gate.wait(5)
        if self.answer_error:
            raise self.answer_error
        return answer_and_check(question, results, pdf, provider, retry, ask=lambda *a, **k: self.reply)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("JINA_EMBED_MODEL", "fake-embed")
    monkeypatch.delenv("ANSWER_RETRY", raising=False)
    return World(tmp_path)


@pytest.fixture
def client(world):
    with TestClient(create_app(world.service)) as client:
        yield client


def until(check, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("timed out")


def upload(client, data=None, name="report.pdf"):
    return client.post("/api/documents", files={"file": (name, data or make_pdf(), "application/pdf")})


def ready_document(client):
    doc_id = upload(client).json()["doc_id"]
    until(lambda: client.get(f"/api/documents/{doc_id}").json()["status"] == "ready")
    return doc_id


def finished(client, question_id):
    def check():
        row = client.get(f"/api/questions/{question_id}").json()
        return row if row["status"] in ("done", "failed") else None
    return until(check)


# ---- documents --------------------------------------------------------------

def test_health_keeps_its_old_fields_and_tells_the_limits(client):
    body = client.get("/api/health").json()
    assert body["status"] == "healthy" and body["max_pages"] == 50 and body["max_mb"] == 50


def test_upload_shows_progress_then_ready(client, world):
    world.index_gate.clear()
    response = upload(client)
    assert response.status_code == 202
    doc = response.json()
    assert (doc["filename"], doc["page_count"], doc["status"]) == ("report.pdf", 2, "indexing")
    row = until(lambda: (r := client.get(f"/api/documents/{doc['doc_id']}").json())["pages_done"] == 1 and r)
    assert row["stage"] == "embedding"
    world.index_gate.set()
    until(lambda: client.get(f"/api/documents/{doc['doc_id']}").json()["status"] == "ready")
    assert [d["doc_id"] for d in client.get("/api/documents").json()] == [doc["doc_id"]]
    until(lambda: not any(world.service.uploads_dir.iterdir()))  # the upload copy is gone


def test_the_same_pdf_is_not_indexed_twice(client):
    data = make_pdf()
    first = upload(client, data).json()["doc_id"]
    until(lambda: client.get(f"/api/documents/{first}").json()["status"] == "ready")
    again = upload(client, data, "copy.pdf").json()
    assert (again["doc_id"], again["status"], again["filename"]) == (first, "ready", "report.pdf")


def test_not_a_pdf_is_refused_with_the_users_file_name(client):
    response = upload(client, b"hello", "notes.pdf")
    assert response.status_code == 422
    assert response.json()["detail"] == "notes.pdf is not a PDF file."
    assert client.get("/api/documents").json() == []


def test_too_many_pages_is_refused(client, monkeypatch):
    monkeypatch.setenv("MAX_PDF_PAGES", "1")
    response = upload(client)
    assert response.status_code == 422 and "2 pages; the limit is 1" in response.json()["detail"]


def test_too_big_is_refused(client, monkeypatch):
    monkeypatch.setenv("MAX_PDF_MB", "1")
    response = upload(client, b"%PDF-" + b"0" * (1 << 20))
    assert response.status_code == 413 and "larger than 1 MB" in response.json()["detail"]


def test_a_path_in_the_file_name_is_dropped(client):
    assert upload(client, name="..\\..\\evil/report.pdf").json()["filename"] == "report.pdf"


def test_failed_indexing_is_shown_and_can_be_tried_again(client, world):
    world.index_error = RetriesExhaustedError("Jina request failed after 5 tries: HTTP 503")
    data = make_pdf()
    doc_id = upload(client, data).json()["doc_id"]
    row = until(lambda: (r := client.get(f"/api/documents/{doc_id}").json())["status"] == "failed" and r)
    assert "did not respond" in row["error"]
    assert client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).status_code == 409
    world.index_error = None
    assert upload(client, data).json()["status"] == "indexing"
    until(lambda: client.get(f"/api/documents/{doc_id}").json()["status"] == "ready")


def test_an_unknown_error_does_not_leak_details(client, world):
    world.index_error = RuntimeError("secret path C:/keys")
    doc_id = upload(client).json()["doc_id"]
    row = until(lambda: (r := client.get(f"/api/documents/{doc_id}").json())["status"] == "failed" and r)
    assert "secret" not in row["error"]


def test_page_images(client):
    doc_id = ready_document(client)
    full = client.get(f"/api/documents/{doc_id}/pages/1")
    assert full.headers["content-type"] == "image/png" and "immutable" in full.headers["cache-control"]
    small = client.get(f"/api/documents/{doc_id}/pages/2?width=100")
    assert small.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(small.content)).width == 100
    assert client.get(f"/api/documents/{doc_id}/pages/3").status_code == 404
    assert client.get(f"/api/documents/{doc_id}/pages/0").status_code == 404


@pytest.mark.parametrize("doc_id", ["0" * 12, "..", "ABCDEF012345", "%2e%2e%2f%2e%2e"])
def test_unknown_or_odd_ids_are_404(client, doc_id):
    assert client.get(f"/api/documents/{doc_id}").status_code in (404, 405)
    assert client.get(f"/api/documents/{doc_id}/pages/1").status_code == 404


def test_delete_removes_files_and_questions(client, world):
    doc_id = ready_document(client)
    asked = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"]
    finished(client, asked)
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert list(world.docs.iterdir()) == []
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.get(f"/api/questions/{asked}").status_code == 404


def test_delete_waits_for_running_work(client, world):
    world.index_gate.clear()
    doc_id = upload(client).json()["doc_id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 409
    world.index_gate.set()
    until(lambda: client.get(f"/api/documents/{doc_id}").json()["status"] == "ready")
    world.gate.clear()
    asked = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 409
    world.gate.set()
    finished(client, asked)
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204


# ---- questions ----------------------------------------------------------------

def test_ask_and_get_a_checked_answer(client):
    doc_id = ready_document(client)
    asked = client.post(f"/api/documents/{doc_id}/questions", json={"question": " What was revenue? "})
    assert asked.status_code == 202 and "cache_key" not in asked.json()
    row = finished(client, asked.json()["id"])
    result = row["result"]
    assert row["question"] == "What was revenue?"
    assert (result["found"], result["answer"], result["verdict"], result["cached"]) == (True, "1450", "confirmed", False)
    citation = result["citations"][0]
    assert (citation["page"], citation["status"]) == (1, "ok") and len(citation["boxes"][0]) == 4
    assert [(r["page"], r["rank"], r["first_rank"]) for r in result["ranking"]] == [(1, 1, 2), (2, 2, 1)]
    assert [q["id"] for q in client.get(f"/api/documents/{doc_id}/questions").json()] == [row["id"]]


def test_an_invented_quote_reaches_the_screen_as_a_warning(client, world):
    world.reply = Answer(True, "1600", [Citation(1, "1600")], [1, 2], Usage(), 1.0, 0.0, 1, "fake", "fake-model")
    doc_id = ready_document(client)
    result = finished(client, client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"])["result"]
    assert result["verdict"] == "doubtful" and "not on page 1" in result["citations"][0]["reason"]


def test_the_same_question_again_is_answered_from_the_cache(client, world):
    doc_id = ready_document(client)
    finished(client, client.post(f"/api/documents/{doc_id}/questions", json={"question": "What was revenue?"}).json()["id"])
    again = client.post(f"/api/documents/{doc_id}/questions", json={"question": "what was  revenue"}).json()
    assert again["status"] == "done" and again["result"]["cached"] is True
    assert world.asked == ["What was revenue?"]


def test_changing_a_rule_does_not_reuse_old_answers(client, world, monkeypatch):
    doc_id = ready_document(client)
    finished(client, client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"])
    monkeypatch.setattr(service_module, "CHECK_RULE", "a newer rule")
    finished(client, client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"])
    assert world.asked == ["Q?", "Q?"]


def test_progress_shows_the_wait_and_the_queue(client, world):
    doc_id = ready_document(client)
    world.gate.clear()
    world.provider.wait = 42.0
    first = client.post(f"/api/documents/{doc_id}/questions", json={"question": "1?"}).json()["id"]
    second = client.post(f"/api/documents/{doc_id}/questions", json={"question": "2?"}).json()["id"]
    row = until(lambda: (r := client.get(f"/api/questions/{first}").json())["status"] == "waiting" and r)
    assert 35 <= row["wait_seconds"] <= 42
    row = client.get(f"/api/questions/{second}").json()
    assert (row["status"], row["ahead"]) == ("queued", 1)
    world.gate.set()
    finished(client, second)


@pytest.mark.parametrize("question, status", [("", 422), ("   ", 422), ("x" * 501, 422)])
def test_bad_questions(client, question, status):
    doc_id = ready_document(client)
    assert client.post(f"/api/documents/{doc_id}/questions", json={"question": question}).status_code == status


def test_the_daily_limit_is_explained_and_the_next_question_still_works(client, world):
    doc_id = ready_document(client)
    world.answer_error = DailyLimitError("Groq daily token limit reached; try again in about 34 min.")
    row = finished(client, client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"])
    assert row["status"] == "failed" and "34 min" in row["error"]
    world.answer_error = None
    assert finished(client, client.post(f"/api/documents/{doc_id}/questions", json={"question": "Q?"}).json()["id"])["status"] == "done"


def test_only_known_origins_may_call(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:8080"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:8080"
    assert "access-control-allow-origin" not in client.get("/api/health", headers={"Origin": "https://evil.example"}).headers
