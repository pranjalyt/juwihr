# New Platform Services
from backend.services.platform_services import (
    fetch_leetcode,
    fetch_gfg,
    fetch_codechef,
    fetch_codeforces,
    fetch_hackerrank,
    fetch_kaggle
)


from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool

# Existing services
from backend.services.llm_service import llm_call
from backend.services.github_service import analyze_github
from backend.services.nptel.nptel_service import verify_nptel_certificate

from typing import Optional
from pydantic import BaseModel
from backend.services.analyze_service import run_candidate_analysis

from fastapi.staticfiles import StaticFiles





app = FastAPI(title="Juwi Talent Intelligence", version="1.0.0")

@app.get("/health")
async def health():
    return {"status": "healthy"}

# --- Existing Endpoints ---
@app.get("/test/github/{username}")
async def test_github(username: str, skills: str = ""):
    claimed = [s.strip() for s in skills.split(",") if s.strip()]
    result = await run_in_threadpool(analyze_github, username, claimed)
    return result


# --- Pydantic Models for the Request ---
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


# --- NEW: Platform Verification Endpoints ---


@app.get("/test/leetcode/{username}")
async def test_leetcode_endpoint(username: str):
    try:
        # Natively async, no threadpool needed!
        result = await fetch_leetcode(username)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/test/gfg/{username}")
async def test_gfg_endpoint(username: str):
    try:
        result = await fetch_gfg(username)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/test/codechef/{username}")
async def test_codechef_endpoint(username: str):
    try:
        result = await fetch_codechef(username)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/test/codeforces/{username}")
async def test_codeforces_endpoint(username: str):
    try:
        result = await fetch_codeforces(username)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/test/hackerrank/{username}")
async def test_hackerrank_endpoint(username: str):
    try:
        result = await fetch_hackerrank(username)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/test/kaggle/{username}")
async def test_kaggle_endpoint(username: str):
    try:
        result = await fetch_kaggle(username)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/verify/nptel")
async def verify_nptel_endpoint(file: UploadFile = File(...)):
    """
    Expects a Multipart form-data upload of an NPTEL certificate (PDF or Image).
    Returns the QR URL, Scraped Data, and the Tamper Verification result.
    """
    try:
        # Read the file bytes directly in the endpoint
        image_bytes = await file.read()
        
        # Pass to the orchestrator service
        result = await verify_nptel_certificate(
            file_filename=file.filename,
            file_content_type=file.content_type,
            image_bytes=image_bytes
        )
        return JSONResponse(content=result)
        
    except HTTPException as e:
        # Re-raise HTTP exceptions to pass the proper status code (400, 502, etc)
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload processing failed: {str(e)}")


# --- The Unified Analysis Endpoint ---
@app.post("/api/analyze")
async def analyze_candidate_endpoint(req: AnalyzeRequest):
    """
    Takes a Job Description and a list of candidate platform handles.
    Fires all APIs in parallel and returns a final score and explainability receipt.
    """
    try:
        # Convert Pydantic model to dict, dropping None values
        profiles_dict = {k: v for k, v in req.candidate.model_dump().items() if v is not None}
        
        result = await run_candidate_analysis(req.jd_text, profiles_dict)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")