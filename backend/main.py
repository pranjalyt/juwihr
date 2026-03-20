from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional
from pydantic import BaseModel

# Service Imports
from backend.services.platform_services import (
    fetch_leetcode, fetch_gfg, fetch_codechef,
    fetch_codeforces, fetch_hackerrank, fetch_kaggle
)
from backend.services.nptel.nptel_service import verify_nptel_certificate
from backend.services.analyze_service import run_candidate_analysis

app = FastAPI(title="Juwi Talent Intelligence", version="1.0.0")

# --- Pydantic Models ---
class CandidateProfiles(BaseModel):
    name: str
    github: Optional[str] = None
    leetcode: Optional[str] = None
    gfg: Optional[str] = None
    codechef: Optional[str] = None
    codeforces: Optional[str] = None
    hackerrank: Optional[str] = None
    kaggle: Optional[str] = None

class AnalyzeRequest(BaseModel):
    jd_text: str
    candidate: CandidateProfiles

# --- Endpoints ---

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/analyze")
async def analyze_candidate_endpoint(req: AnalyzeRequest):
    try:
        profiles_dict = {k: v for k, v in req.candidate.model_dump().items() if v is not None}
        result = await run_candidate_analysis(req.jd_text, profiles_dict)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/verify/nptel")
async def verify_nptel_endpoint(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        result = await verify_nptel_certificate(
            file_filename=file.filename,
            file_content_type=file.content_type,
            image_bytes=image_bytes
        )
        return JSONResponse(content=result)
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"NPTEL Error: {str(e)}")

# Mount the UI (Must be at the bottom)
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")