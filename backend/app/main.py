"""
main.py
-------
FastAPI application entry point for the Vision-Language RAG backend.

Run with:
    uvicorn backend.app.main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Vision-Language RAG API",
    description="Backend API for the DocLens vision-language document assistant.",
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# CORS — allow the frontend dev server
# ---------------------------------------------------------------------------
origins = [
    "http://localhost:8080",   # Vite dev server (configured by @lovable.dev)
    "http://127.0.0.1:8080",
    "http://localhost:3000",   # fallback in case port changes
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health_check():
    """Return a simple health status to confirm the backend is reachable."""
    return {
        "status": "healthy",
        "message": "Vision-Language RAG backend is running",
    }
