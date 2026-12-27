"""
main.py
-------
FastAPI application entry point for the Vision-Language RAG backend.

Run from the repo root with:
    uvicorn backend.app.main:app --reload --port 8000

  GET    /api/health                          is the server up, and its limits
  GET    /api/documents                       the library
  POST   /api/documents                       add a PDF (form field "file"); indexing starts
  POST   /api/documents/sample                add the sample report
  GET    /api/documents/{doc_id}              one document, with its indexing progress
  DELETE /api/documents/{doc_id}              delete it with its questions
  GET    /api/documents/{doc_id}/pages/{n}    a page image (?width=240 for a small one)
  GET    /api/documents/{doc_id}/questions    its questions and answers
  POST   /api/documents/{doc_id}/questions    ask ({"question": "..."}); answering starts
  GET    /api/questions/{question_id}         one question, with its progress or answer

The work itself is in service.py. Interactive API docs: http://localhost:8000/docs
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .config import MissingConfigError, get_int
from .doc_store import PdfError, max_pdf_pages
from .service import DEFAULT_MAX_PDF_MB, DocumentService, ServiceError

# The frontend dev server (port 8080), and a fallback in case the port changes.
DEFAULT_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080,http://localhost:3000"


class QuestionIn(BaseModel):
    question: str


def create_app(service: DocumentService | None = None) -> FastAPI:
    """Build the app. Tests pass their own *service*; otherwise it is created when the server starts."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or DocumentService()
        yield
        app.state.service.close()

    app = FastAPI(
        title="Vision-Language RAG API",
        description="Backend API for the DocLens vision-language document assistant.",
        version="0.2.0",
        lifespan=lifespan,
    )
    origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    def problem(status: int, message: str) -> JSONResponse:
        return JSONResponse({"detail": message}, status_code=status)

    @app.exception_handler(ServiceError)
    async def on_service_error(_: Request, e: ServiceError):
        return problem(e.status, str(e))

    @app.exception_handler(PdfError)
    async def on_pdf_error(_: Request, e: PdfError):
        return problem(422, str(e))

    @app.exception_handler(MissingConfigError)
    async def on_missing_config(_: Request, e: MissingConfigError):
        return problem(503, str(e).split("\n")[0] + " Add it to backend/.env.")

    # The endpoints are plain functions (not async), so FastAPI runs them in
    # its own threads and a slow disk never blocks the other requests.

    @app.get("/api/health")
    def health_check():
        """Return a simple health status to confirm the backend is reachable."""
        return {
            "status": "healthy",
            "message": "Vision-Language RAG backend is running",
            "max_pages": max_pdf_pages(),
            "max_mb": get_int("MAX_PDF_MB", DEFAULT_MAX_PDF_MB),
        }

    @app.get("/api/documents")
    def list_documents(request: Request):
        return request.app.state.service.library.documents()

    @app.post("/api/documents", status_code=202)
    def add_document(request: Request, file: UploadFile):
        return request.app.state.service.add_document(file.file, file.filename or "document.pdf")

    @app.post("/api/documents/sample", status_code=202)
    def add_sample(request: Request):
        return request.app.state.service.add_sample()

    @app.get("/api/documents/{doc_id}")
    def get_document(request: Request, doc_id: str):
        return request.app.state.service.document(doc_id)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(request: Request, doc_id: str):
        request.app.state.service.delete_document(doc_id)

    @app.get("/api/documents/{doc_id}/pages/{page}")
    def get_page(request: Request, doc_id: str, page: int, width: int | None = None):
        size = None if width is None else min(max(width, 40), 2000)
        data, media_type = request.app.state.service.page_image(doc_id, page, size)
        # The ID is a hash of the PDF, so a page never changes.
        return Response(data, media_type=media_type, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.get("/api/documents/{doc_id}/questions")
    def list_questions(request: Request, doc_id: str):
        return request.app.state.service.questions(doc_id)

    @app.post("/api/documents/{doc_id}/questions", status_code=202)
    def ask_question(request: Request, doc_id: str, body: QuestionIn):
        service = request.app.state.service
        return service.with_progress(service.ask(doc_id, body.question))

    @app.get("/api/questions/{question_id}")
    def get_question(request: Request, question_id: str):
        return request.app.state.service.question(question_id)

    return app


app = create_app()
