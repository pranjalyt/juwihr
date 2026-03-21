"""
main/backend/api/tts.py
─────────────────────────────────────────────────────────────────────────────
Router: Learning Trajectory / Time-To-Productivity (Impact Area 02)

Exposes a standalone endpoint so the TTS engine can be called independently
(e.g., for testing or by an external orchestrator) without running the full
analysis pipeline.

Endpoint:
  POST /api/trajectory
    - Accepts verified skills, missing skills, and raw telemetry
    - Returns learning velocity, gap breakdown, and weeks-to-onboard
"""

from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.tts.ttp_service import simulate_trajectory

router = APIRouter()


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class TrajectoryRequest(BaseModel):
    verified_skills: List[str]
    missing_skills:  List[str]
    telemetry:       Dict[str, Any] = {}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/trajectory", summary="Simulate learning trajectory for skill gaps")
async def get_trajectory(req: TrajectoryRequest):
    """
    Runs the TTS (Time-To-Productivity) simulation:
    - Uses a NetworkX skill-distance graph (Dijkstra) for gap difficulty
    - Adjusts velocity using LeetCode, GitHub commit entropy, and CF rating
    - Returns per-skill estimated days and total weeks-to-onboard
    """
    try:
        result = simulate_trajectory(
            req.verified_skills,
            req.missing_skills,
            req.telemetry,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
