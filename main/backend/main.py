"""
main/backend/main.py
─────────────────────────────────────────────────────────────────────────────
Central FastAPI application entrypoint.

Responsibilities (and ONLY these):
  1. Create the FastAPI app instance
  2. Configure CORS middleware
  3. Register all API routers
  4. Mount the frontend/ static directory (must be LAST)

No business logic lives here. Never import services directly here.

Run:
    uvicorn backend.main:app --reload --app-dir main/
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from backend.core.config import settings
from backend.api import analyze, nptel, tts

# ── App init ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Juwi Talent Intelligence",
    version="2.0.0",
    description=(
        "Multi-agent technical candidate evaluation platform. "
        "Impact Areas 01 (Skill Verification) & 02 (Learning Trajectory)."
    ),
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(analyze.router, prefix="/api", tags=["Candidate Analysis"])
app.include_router(nptel.router,   prefix="/api", tags=["NPTEL Verification"])
app.include_router(tts.router,     prefix="/api", tags=["Learning Trajectory"])

# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/api/health", tags=["Meta"])
async def health():
    return {"status": "healthy", "version": app.version}

# ── Static frontend (MUST be mounted last so API routes take priority) ────────
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
