"""
main/backend/api/analyze.py
─────────────────────────────────────────────────────────────────────────────
Router: Candidate Analysis (Impact Area 01 + 02)

Endpoint:
  POST /api/analyze
    - Accepts a Job Description + candidate platform handles
    - Orchestrates multi-agent verification via analyze_service
    - Returns a structured payload: score, skills, trajectory, receipt
"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.analyze_service import run_candidate_analysis

router = APIRouter()


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class CandidateProfiles(BaseModel):
    name: str
    github:      Optional[str] = None
    leetcode:    Optional[str] = None
    gfg:         Optional[str] = None
    codechef:    Optional[str] = None
    codeforces:  Optional[str] = None
    hackerrank:  Optional[str] = None
    kaggle:      Optional[str] = None


class AnalyzeRequest(BaseModel):
    jd_text:   str
    candidate: CandidateProfiles


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/analyze", summary="Run multi-agent candidate analysis")
async def analyze_candidate(req: AnalyzeRequest):
    """
    Orchestrates the full candidate verification pipeline:
    - JD semantic parsing (LLM)
    - Parallel platform telemetry fetch (GitHub, LeetCode, CF, etc.)
    - Skill gap scoring (Impact Area 01)
    - Learning trajectory simulation (Impact Area 02 / TTS)
    - Explainability receipt generation (LLM)
    """
    try:
        # Strip None values so services don't receive empty handles
        profiles_dict = {
            k: v for k, v in req.candidate.model_dump().items() if v is not None
        }
        result = await run_candidate_analysis(req.jd_text, profiles_dict)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
