"""
library.py
----------
The app's memory (milestone 3): which documents exist and what was asked about
them, in one SQLite file.

The PDFs, page images and vectors stay in backend/data/docs/<doc_id>/
(doc_store.py). This file only holds what the screens list: names, progress,
questions and answers. If it is deleted, the documents are found again on the
next start (``sync_from_disk``) and only the question history is lost.

Its place is the DOCLENS_DB_PATH setting, so it can live outside OneDrive,
which may lock a file that is being written.

A finished question also serves as the answer cache: asking the same thing
about the same document again, with the same models and rules, is answered from
here at once and costs no tokens (``find_cached``).
"""

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .doc_store import DOC_ID_LEN, META_FILE

# Document statuses
INDEXING, READY, FAILED = "indexing", "ready", "failed"
# Question statuses, in the order they happen
QUEUED, SEARCHING, WAITING, READING, CHECKING, DONE = "queued", "searching", "waiting", "reading", "checking", "done"
UNFINISHED = (QUEUED, SEARCHING, WAITING, READING, CHECKING)

DOC_ID = re.compile(rf"^[0-9a-f]{{{DOC_ID_LEN}}}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    page_count  INTEGER NOT NULL,
    size_bytes  INTEGER NOT NULL,
    status      TEXT NOT NULL,
    stage       TEXT,
    pages_done  INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    id          TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    question    TEXT NOT NULL,
    cache_key   TEXT NOT NULL,
    status      TEXT NOT NULL,
    result      TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS questions_by_doc ON questions(doc_id, created_at);
CREATE INDEX IF NOT EXISTS questions_by_key ON questions(cache_key, status);
"""


def now() -> str:
    """The current time as an ISO string in UTC."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def cache_key(doc_id: str, question: str, *settings: str) -> str:
    """The key under which an answer can be reused.

    Case, extra spaces and a missing "?" don't matter. Any change of model or
    rules (*settings*) gives a new key, so an old answer is never reused.
    """
    plain = " ".join(question.casefold().split()).rstrip(" ?.!")
    return hashlib.sha256("\x00".join((doc_id, plain, *settings)).encode("utf-8")).hexdigest()


class Library:
    """Reads and writes the SQLite file. Safe to use from several threads: every call opens its own connection."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        """One connection that commits on success, rolls back on an error, and always closes."""
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # ---- documents --------------------------------------------------------

    def documents(self) -> list[dict]:
        """Every document, newest first."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM questions q WHERE q.doc_id = d.doc_id) AS question_count "
                "FROM documents d ORDER BY d.created_at DESC, d.doc_id").fetchall()
        return [dict(r) for r in rows]

    def document(self, doc_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM questions q WHERE q.doc_id = d.doc_id) AS question_count "
                "FROM documents d WHERE d.doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def start_document(self, doc_id: str, filename: str, page_count: int, size_bytes: int) -> dict:
        """Add a document that is about to be indexed (or restart one that failed, keeping its questions)."""
        with self._connect() as db:
            db.execute(
                "INSERT INTO documents (doc_id, filename, page_count, size_bytes, status, stage, created_at) "
                "VALUES (?, ?, ?, ?, ?, 'queued', ?) "
                "ON CONFLICT(doc_id) DO UPDATE SET filename = excluded.filename, status = excluded.status, "
                "stage = excluded.stage, pages_done = 0, error = NULL",
                (doc_id, filename, page_count, size_bytes, INDEXING, now()))
        return self.document(doc_id)

    def update_document(self, doc_id: str, **fields) -> None:
        """Change some of status, stage, pages_done and error."""
        self._update("documents", "doc_id", doc_id, fields, {"status", "stage", "pages_done", "error"})

    def delete_document(self, doc_id: str) -> None:
        """Remove a document's row and its questions (the files are removed by the caller)."""
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def sync_from_disk(self, docs_dir: Path) -> None:
        """Bring the list in line with the document folders, at server start.

        Adds folders that aren't listed (indexed from the command line, or the
        SQLite file was deleted), and marks what the last run left unfinished
        or what lost its folder as failed.
        """
        known = {d["doc_id"]: d for d in self.documents()}
        on_disk = {}
        for meta_path in Path(docs_dir).glob(f"*/{META_FILE}"):
            if DOC_ID.match(meta_path.parent.name):
                try:
                    on_disk[meta_path.parent.name] = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
        with self._connect() as db:
            for doc_id, meta in on_disk.items():
                if doc_id not in known:
                    db.execute(
                        "INSERT INTO documents (doc_id, filename, page_count, size_bytes, status, pages_done, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (doc_id, meta["source_file"], meta["page_count"], meta["source_bytes"], READY,
                         meta["page_count"], meta["created_at"]))
                elif known[doc_id]["status"] != READY:
                    db.execute("UPDATE documents SET status = ?, stage = NULL, error = NULL, pages_done = page_count "
                               "WHERE doc_id = ?", (READY, doc_id))
            for doc_id, row in known.items():
                if doc_id not in on_disk and row["status"] != FAILED:
                    reason = ("Indexing was interrupted. Add the PDF again to continue; finished pages are kept."
                              if row["status"] == INDEXING else "This document's files are missing. Add the PDF again.")
                    db.execute("UPDATE documents SET status = ?, stage = NULL, error = ? WHERE doc_id = ?",
                               (FAILED, reason, doc_id))
            marks = ",".join("?" * len(UNFINISHED))
            db.execute(f"UPDATE questions SET status = ?, error = ?, finished_at = ? WHERE status IN ({marks})",
                       (FAILED, "The server stopped before this was answered. Ask again.", now(), *UNFINISHED))

    # ---- questions --------------------------------------------------------

    @staticmethod
    def _question(row: sqlite3.Row) -> dict:
        out = dict(row)
        out["result"] = json.loads(out["result"]) if out["result"] else None
        return out

    def questions(self, doc_id: str) -> list[dict]:
        """A document's questions, oldest first."""
        with self._connect() as db:
            rows = db.execute("SELECT * FROM questions WHERE doc_id = ? ORDER BY created_at, rowid", (doc_id,)).fetchall()
        return [self._question(r) for r in rows]

    def question(self, question_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
        return self._question(row) if row else None

    def add_question(self, doc_id: str, question: str, key: str, result: dict | None = None) -> dict:
        """Save a new question: queued, or already done when *result* came from the cache."""
        question_id, stamp = uuid.uuid4().hex, now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO questions (id, doc_id, question, cache_key, status, result, created_at, finished_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (question_id, doc_id, question, key, DONE if result else QUEUED,
                 json.dumps(result) if result else None, stamp, stamp if result else None))
        return self.question(question_id)

    def update_question(self, question_id: str, **fields) -> None:
        """Change some of status, result (a dict), error and finished_at."""
        if "result" in fields:
            fields["result"] = json.dumps(fields["result"])
        self._update("questions", "id", question_id, fields, {"status", "result", "error", "finished_at"})

    def find_cached(self, key: str) -> dict | None:
        """The result of the latest finished question with this cache key, or None."""
        with self._connect() as db:
            row = db.execute("SELECT result FROM questions WHERE cache_key = ? AND status = ? "
                             "ORDER BY finished_at DESC LIMIT 1", (key, DONE)).fetchone()
        return json.loads(row["result"]) if row and row["result"] else None

    def unfinished(self, doc_id: str | None = None) -> list[str]:
        """The IDs of questions still waiting or running, oldest first."""
        marks = ",".join("?" * len(UNFINISHED))
        where, args = f"status IN ({marks})", list(UNFINISHED)
        if doc_id is not None:
            where, args = where + " AND doc_id = ?", args + [doc_id]
        with self._connect() as db:
            rows = db.execute(f"SELECT id FROM questions WHERE {where} ORDER BY created_at, rowid", args).fetchall()
        return [r["id"] for r in rows]

    # ---- shared -----------------------------------------------------------

    def _update(self, table: str, key_column: str, key: str, fields: dict, allowed: set[str]) -> None:
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Cannot update {sorted(unknown)} in {table}.")
        if not fields:
            return
        columns = ", ".join(f"{name} = ?" for name in fields)  # names come from `allowed`, never from a request
        with self._connect() as db:
            db.execute(f"UPDATE {table} SET {columns} WHERE {key_column} = ?", (*fields.values(), key))
