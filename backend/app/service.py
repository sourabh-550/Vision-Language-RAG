"""
service.py
----------
What the API does behind its endpoints (milestone 3): adding documents and
answering questions, both in the background.

Why the background: indexing a new page takes several seconds on Jina's free
plan, and Groq's free plan answers about one 3-page question a minute. A
browser request should not stay open that long, so the endpoints return at once
and the screen asks for the progress.

Two worker threads run the jobs, one for documents and one for questions. One
question at a time is on purpose: Groq's per-minute limit would make the others
wait anyway.

  add_document   check_pdf -> save the upload -> [worker] index_pdf
  ask            same question asked before? answer from the library
                 otherwise [worker] search -> answer -> verify.py's checks
"""

import dataclasses
import io
import logging
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO, Callable

import requests
from PIL import Image

from . import library as lib
from .answer import MAX_PAGES, SYSTEM_PROMPT, AnswerProvider, get_provider
from .ask import friendly_error
from .config import get_flag, get_int, get_path, require
from .doc_store import DOC_ID_LEN, DOCS_DIR, SOURCE_PDF, check_pdf, doc_dir, file_sha256, index_pdf, page_image_name, staging_dir
from .library import Library
from .ratelimit import ApiError, RetriesExhaustedError
from .search import DEFAULT_CANDIDATES, SearchResult, search
from .verify import CHECK_RULE, VerifiedReply, answer_and_check

log = logging.getLogger(__name__)

_DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE_PDF = _DATA / "vision_rag_5_page_test_document.pdf"

DEFAULT_MAX_PDF_MB = 50
MAX_QUESTION_CHARS = 500
RANKING_SHOWN = 8  # pages of the search ranking kept with an answer
CHUNK = 1 << 20


class ServiceError(Exception):
    """A request that can't be done; the API turns it into a plain message with this HTTP status."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


def problem_text(error: BaseException) -> str:
    """A message a user can act on. Unknown errors get a general one; the details go to the server's log."""
    known = friendly_error(error)
    if known:
        return known
    if isinstance(error, RetriesExhaustedError):
        return "The AI service did not respond after several tries. Check the internet connection and try again."
    if isinstance(error, ApiError):
        return f"The AI service refused the request (HTTP {error.status}). Try again in a minute."
    if isinstance(error, requests.RequestException):
        return "The AI service could not be reached. Check the internet connection and try again."
    return "Something went wrong on the server. Its log has the details."


class DocumentService:
    """Documents and questions, with one background thread for each kind of work."""

    def __init__(
        self,
        library: Library | None = None,
        docs_dir: Path = DOCS_DIR,
        uploads_dir: Path = _DATA / "uploads",
        index: Callable[..., str] = index_pdf,
        find: Callable[..., list[SearchResult]] = search,
        reply: Callable[..., VerifiedReply] = answer_and_check,
        provider: AnswerProvider | None = None,
    ) -> None:
        self.library = library or Library(get_path("DOCLENS_DB_PATH", _DATA / "doclens.db"))
        self.docs_dir = Path(docs_dir)
        self.uploads_dir = Path(uploads_dir)
        self._index, self._find, self._reply, self._provider = index, find, reply, provider
        self._waiting_until: dict[str, float] = {}  # question id -> monotonic time its rate-limit wait ends
        self.library.sync_from_disk(self.docs_dir)
        shutil.rmtree(self.uploads_dir, ignore_errors=True)  # leftovers of an interrupted run
        self._indexer = ThreadPoolExecutor(1, thread_name_prefix="index")
        self._answerer = ThreadPoolExecutor(1, thread_name_prefix="answer")

    def close(self) -> None:
        """Stop taking work; a job that is running finishes in the background."""
        self._indexer.shutdown(wait=False, cancel_futures=True)
        self._answerer.shutdown(wait=False, cancel_futures=True)

    # ---- documents --------------------------------------------------------

    def add_document(self, stream: BinaryIO, filename: str) -> dict:
        """Save an uploaded PDF, check it, and start indexing it unless it is already there.

        Raises:
            ServiceError: 413 if it is too big.
            PdfError: If it is not a usable PDF or has too many pages.
        """
        name = Path(filename.replace("\\", "/")).name.strip() or "document.pdf"
        limit_mb = get_int("MAX_PDF_MB", DEFAULT_MAX_PDF_MB)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        # A folder of its own, so error messages can name the user's file rather than a random one.
        folder = self.uploads_dir / uuid.uuid4().hex
        folder.mkdir()
        upload = folder / "upload.pdf"
        try:
            size = 0
            with open(upload, "wb") as out:
                while chunk := stream.read(CHUNK):
                    size += len(chunk)
                    if size > limit_mb * CHUNK:
                        raise ServiceError(f"{name} is larger than {limit_mb} MB.", 413)
                    out.write(chunk)
            document, started = self._register(upload, name, size)
            if not started:
                shutil.rmtree(folder, ignore_errors=True)
            return document
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def add_sample(self) -> dict:
        """Add the project's own 5-page sample report."""
        with open(SAMPLE_PDF, "rb") as stream:
            return self.add_document(stream, SAMPLE_PDF.name)

    def _register(self, upload: Path, name: str, size: int) -> tuple[dict, bool]:
        """Check the saved file and queue it; returns (document, whether indexing was started)."""
        try:
            pages = check_pdf(upload)
        except ValueError as e:  # PdfError names the file it was given
            raise type(e)(str(e).replace(upload.name, name, 1)) from None
        doc_id = file_sha256(upload)[:DOC_ID_LEN]
        existing = self.library.document(doc_id)
        if existing and existing["status"] in (lib.READY, lib.INDEXING):
            return existing, False
        document = self.library.start_document(doc_id, name, pages, size)
        self._indexer.submit(self._index_job, doc_id, upload, name)
        return document, True

    def _index_job(self, doc_id: str, upload: Path, name: str) -> None:
        def progress(stage: str, done: int, total: int) -> None:
            self.library.update_document(doc_id, stage=stage, pages_done=done)

        try:
            self._index(upload, docs_dir=self.docs_dir, source_name=name, progress=progress)
            row = self.library.document(doc_id)
            self.library.update_document(doc_id, status=lib.READY, stage=None, pages_done=row["page_count"], error=None)
        except Exception as e:
            log.exception("Indexing %s failed", doc_id)
            self.library.update_document(doc_id, status=lib.FAILED, stage=None, error=problem_text(e))
        finally:
            shutil.rmtree(upload.parent, ignore_errors=True)

    def document(self, doc_id: str) -> dict:
        """One document's row.

        Raises:
            ServiceError: 404 if there is no such document.
        """
        row = self.library.document(doc_id) if lib.DOC_ID.match(doc_id) else None
        if row is None:
            raise ServiceError("This document is not in the library.", 404)
        return row

    def delete_document(self, doc_id: str) -> None:
        """Delete a document: its PDF, page images, vectors, questions and answers.

        The embedding cache stays (it holds only numbers, named by a hash), so
        adding the same PDF again costs no tokens.
        """
        row = self.document(doc_id)
        if row["status"] == lib.INDEXING:
            raise ServiceError("This document is still being indexed. Delete it when that is done.", 409)
        if self.library.unfinished(doc_id):
            raise ServiceError("A question about this document is still running. Delete it when that is done.", 409)
        folder = doc_dir(doc_id, self.docs_dir)
        if folder.exists():
            # Rename first: if OneDrive holds a file open, no half-deleted document is left under its real name.
            trash = self.docs_dir / f"{doc_id}.deleted-{uuid.uuid4().hex[:8]}"
            try:
                os.replace(folder, trash)
            except PermissionError:
                raise ServiceError("The document's files are in use (OneDrive may be syncing them). Try again.", 409) from None
            shutil.rmtree(trash, ignore_errors=True)
        self.library.delete_document(doc_id)

    def page_image(self, doc_id: str, page: int, width: int | None = None) -> tuple[bytes, str]:
        """A page's image as (bytes, media type), scaled down to *width* pixels if given.

        Works while the document is still being indexed, as soon as the page is rendered.

        Raises:
            ServiceError: 404 if there is no such document or page.
        """
        row = self.document(doc_id)
        if not 1 <= page <= row["page_count"]:
            raise ServiceError(f"This document has no page {page}.", 404)
        for folder in (doc_dir(doc_id, self.docs_dir), staging_dir(doc_id, self.docs_dir)):
            path = folder / page_image_name(page)
            try:
                data = path.read_bytes()
                if width is None:
                    return data, "image/png"
                with Image.open(io.BytesIO(data)) as image:
                    if image.width <= width:
                        return data, "image/png"
                    small = image.convert("RGB").resize(
                        (width, max(1, round(image.height * width / image.width))), Image.Resampling.LANCZOS)
            except OSError:  # not there yet, or still being written
                continue
            buffer = io.BytesIO()
            small.save(buffer, format="JPEG", quality=82)
            return buffer.getvalue(), "image/jpeg"
        raise ServiceError(f"Page {page} has not been rendered yet.", 404)

    # ---- questions --------------------------------------------------------

    def _provider_now(self) -> AnswerProvider:
        return self._provider or get_provider()

    def _key(self, doc_id: str, question: str, retry: bool) -> str:
        return lib.cache_key(doc_id, question, self._provider_now().model, require("JINA_EMBED_MODEL"),
                             SYSTEM_PROMPT, CHECK_RULE, f"retry={retry}")

    def ask(self, doc_id: str, question: str) -> dict:
        """Save a question and start answering it; the same question asked again is answered at once.

        Raises:
            ServiceError: 404 unknown document, 409 not indexed yet, 422 empty or too long.
        """
        row = self.document(doc_id)
        if row["status"] != lib.READY:
            raise ServiceError("This document is not ready yet.", 409)
        question = question.strip()
        if not question:
            raise ServiceError("The question is empty.", 422)
        if len(question) > MAX_QUESTION_CHARS:
            raise ServiceError(f"The question is longer than {MAX_QUESTION_CHARS} characters.", 422)
        key = self._key(doc_id, question, get_flag("ANSWER_RETRY", False))
        cached = self.library.find_cached(key)
        if cached is not None:
            return self.library.add_question(doc_id, question, key, {**cached, "cached": True})
        saved = self.library.add_question(doc_id, question, key)
        self._answerer.submit(self._answer_job, saved["id"], doc_id, question)
        return saved

    def _answer_job(self, question_id: str, doc_id: str, question: str) -> None:
        def step(status: str) -> None:
            self.library.update_question(question_id, status=status)

        try:
            started = time.monotonic()
            step(lib.SEARCHING)
            ranked = self._find(doc_id, question, top_k=DEFAULT_CANDIDATES, docs_dir=self.docs_dir)
            sent = ranked[:MAX_PAGES]
            provider = self._provider_now()
            wait = provider.expected_wait(question, len(sent))
            if wait > 0:
                self._waiting_until[question_id] = time.monotonic() + wait
                step(lib.WAITING)
            else:
                step(lib.READING)
            pdf = doc_dir(doc_id, self.docs_dir) / SOURCE_PDF
            outcome = self._reply(question, sent, pdf, provider=provider, retry=get_flag("ANSWER_RETRY", False))
            step(lib.CHECKING)
            result = to_result(outcome, ranked, time.monotonic() - started)
            self.library.update_question(question_id, status=lib.DONE, result=result, finished_at=lib.now())
        except Exception as e:
            log.exception("Question %s failed", question_id)
            self.library.update_question(question_id, status=lib.FAILED, error=problem_text(e), finished_at=lib.now())
        finally:
            self._waiting_until.pop(question_id, None)

    def with_progress(self, row: dict) -> dict:
        """Add what a waiting screen needs: seconds left of a rate-limit wait, and questions ahead in the queue."""
        out = {k: v for k, v in row.items() if k != "cache_key"}
        out["wait_seconds"], out["ahead"] = 0, 0
        if row["status"] == lib.WAITING:
            left = self._waiting_until.get(row["id"], 0.0) - time.monotonic()
            if left > 0:
                out["wait_seconds"] = round(left)
            else:
                out["status"] = lib.READING
        elif row["status"] == lib.QUEUED:
            queue = self.library.unfinished()
            out["ahead"] = queue.index(row["id"]) if row["id"] in queue else 0
        return out

    def question(self, question_id: str) -> dict:
        row = self.library.question(question_id)
        if row is None:
            raise ServiceError("This question does not exist.", 404)
        return self.with_progress(row)

    def questions(self, doc_id: str) -> list[dict]:
        self.document(doc_id)
        return [self.with_progress(row) for row in self.library.questions(doc_id)]


def to_result(outcome: VerifiedReply, ranked: list[SearchResult], seconds: float) -> dict:
    """The JSON an answer is stored and sent as."""
    checked, reply = outcome.checked, outcome.reply
    return {
        "found": checked.found,
        "answer": checked.answer,
        "note": checked.note,
        "verdict": checked.verdict,
        "citations": [dataclasses.asdict(c) for c in checked.citations],
        "pages_sent": reply.pages_sent,
        "ranking": [{"page": r.page, "rank": i, "first_rank": r.faiss_rank, "maxsim": round(r.maxsim, 3),
                     "cosine": round(r.faiss_score, 4)}
                    for i, r in enumerate(ranked[:RANKING_SHOWN], start=1)],
        "model": reply.model,
        "seconds": round(seconds, 1),
        "wait_seconds": round(sum(r.wait_seconds for r in outcome.replies), 1),
        "tokens": sum(r.usage.total_tokens for r in outcome.replies),
        "retried": outcome.retried,
        "cached": False,
    }
