"""Unit tests for backend/app/library.py: the SQLite list of documents and questions."""

import json
import sqlite3
import threading

import pytest

from backend.app.library import DONE, FAILED, INDEXING, QUEUED, READY, WAITING, Library, cache_key

A, B = "a" * 12, "b" * 12


@pytest.fixture
def library(tmp_path):
    return Library(tmp_path / "sub" / "doclens.db")


def meta(folder, doc_id, name="report.pdf"):
    (folder / doc_id).mkdir(parents=True)
    (folder / doc_id / "meta.json").write_text(json.dumps(
        {"source_file": name, "page_count": 5, "source_bytes": 100, "created_at": "2026-10-08T00:00:00+00:00"}))


def test_document_life(library):
    row = library.start_document(A, "report.pdf", 5, 100)
    assert (row["status"], row["stage"], row["pages_done"], row["question_count"]) == (INDEXING, "queued", 0, 0)
    library.update_document(A, stage="embedding", pages_done=3)
    assert library.document(A)["pages_done"] == 3
    library.update_document(A, status=READY, stage=None)
    library.add_question(A, "Q?", "k")
    assert library.document(A)["question_count"] == 1
    library.delete_document(A)
    assert library.document(A) is None
    assert library.questions(A) == []  # deleted with the document


def test_a_failed_document_can_be_started_again_and_keeps_its_questions(library):
    library.start_document(A, "old.pdf", 5, 100)
    library.add_question(A, "Q?", "k")
    library.update_document(A, status=FAILED, error="x", pages_done=2)
    row = library.start_document(A, "new.pdf", 5, 100)
    assert (row["status"], row["error"], row["pages_done"], row["filename"]) == (INDEXING, None, 0, "new.pdf")
    assert len(library.questions(A)) == 1


def test_question_life_and_cache(library):
    library.start_document(A, "r.pdf", 5, 100)
    q = library.add_question(A, "Q?", "key")
    assert (q["status"], q["result"]) == (QUEUED, None)
    assert library.find_cached("key") is None  # not finished yet
    library.update_question(q["id"], status=DONE, result={"answer": "₹ 5"}, finished_at="t")
    assert library.question(q["id"])["result"] == {"answer": "₹ 5"}
    assert library.find_cached("key") == {"answer": "₹ 5"}
    again = library.add_question(A, "Q?", "key", {"answer": "₹ 5"})
    assert again["status"] == DONE and again["finished_at"]


def test_a_failed_question_is_never_a_cached_answer(library):
    library.start_document(A, "r.pdf", 5, 100)
    q = library.add_question(A, "Q?", "key")
    library.update_question(q["id"], status=FAILED, error="no")
    assert library.find_cached("key") is None


def test_unfinished_is_in_order_and_per_document(library):
    for doc in (A, B):
        library.start_document(doc, "r.pdf", 5, 100)
    first, second, third = library.add_question(A, "1", "1"), library.add_question(B, "2", "2"), library.add_question(A, "3", "3")
    library.update_question(first["id"], status=WAITING)
    assert library.unfinished() == [first["id"], second["id"], third["id"]]
    assert library.unfinished(A) == [first["id"], third["id"]]


def test_cache_key_ignores_case_spaces_and_the_question_mark_only():
    assert cache_key(A, "What was  Revenue?", "m") == cache_key(A, "what was revenue", "m")
    assert cache_key(A, "What was revenue?", "m") != cache_key(A, "What was revenue in 2021?", "m")
    assert cache_key(A, "Q", "m") != cache_key(B, "Q", "m")
    assert cache_key(A, "Q", "m") != cache_key(A, "Q", "other model")


def test_sync_adds_folders_the_list_does_not_know(library, tmp_path):
    docs = tmp_path / "docs"
    meta(docs, A)
    meta(docs, "not-a-doc-id")
    (docs / f"{B}.tmp-1").mkdir()
    library.sync_from_disk(docs)
    row, = library.documents()
    assert (row["doc_id"], row["status"], row["filename"], row["pages_done"]) == (A, READY, "report.pdf", 5)


def test_sync_marks_what_was_interrupted(library, tmp_path):
    library.start_document(A, "r.pdf", 5, 100)
    library.start_document(B, "s.pdf", 5, 100)
    library.update_document(B, status=READY)
    q = library.add_question(B, "Q?", "k")
    library.sync_from_disk(tmp_path / "docs")
    assert library.document(A)["status"] == FAILED and "interrupted" in library.document(A)["error"]
    assert library.document(B)["status"] == FAILED and "missing" in library.document(B)["error"]
    assert library.question(q["id"])["status"] == FAILED


def test_sync_finishes_a_document_whose_folder_is_complete(library, tmp_path):
    library.start_document(A, "r.pdf", 5, 100)  # the server died after the folder was published
    meta(tmp_path / "docs", A)
    library.sync_from_disk(tmp_path / "docs")
    assert library.document(A)["status"] == READY


def test_only_known_columns_can_be_updated(library):
    with pytest.raises(ValueError):
        library.update_document(A, **{"filename = 'x' --": 1})


def test_a_failed_write_changes_nothing(library):
    with pytest.raises(sqlite3.IntegrityError):
        library.add_question("c" * 12, "Q?", "k")  # no such document
    assert library.unfinished() == []


def test_many_threads_can_write(library):
    library.start_document(A, "r.pdf", 5, 100)
    threads = [threading.Thread(target=library.add_question, args=(A, str(i), str(i))) for i in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(library.questions(A)) == 12
