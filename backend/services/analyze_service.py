import asyncio
import json
from fastapi.concurrency import run_in_threadpool

# Import your existing services
from backend.services.llm_service import llm_call
from backend.services.github_service import analyze_github
from backend.services.platform_services import (
    fetch_leetcode, fetch_gfg, fetch_codechef, 
    fetch_codeforces, fetch_hackerrank, fetch_kaggle
)

async def _safe_fetch(platform_name: str, func, *args):
    """Safely executes an API call and returns the platform name with the result."""
    try:
        if asyncio.iscoroutinefunction(func):
            res = await func(*args)
        else:
            res = await run_in_threadpool(func, *args)
        
        # Handle Pydantic models vs dicts
        return platform_name, res.model_dump() if hasattr(res, "model_dump") else res
    except Exception as e:
        return platform_name, {"error": str(e)}

async def run_candidate_analysis(jd_text: str, candidate_profiles: dict) -> dict:
    """
    candidate_profiles example: {"name": "Pranjal", "github": "pranjalyt", "leetcode": "pranjalyt"}
    Ignores missing platforms dynamically.
    """
    
    # 1. Parse JD using fast Cloud LLM
    jd_prompt = """
    You are a strict skill extraction engine. Extract technical skills from the Job Description. 
    Return ONLY valid JSON with this exact schema: {"required": ["skill1"], "preferred": ["skill2"]}. 
    Do not output markdown formatting, backticks, or explanations.
    """
    jd_skills_raw = await llm_call(system=jd_prompt, user_msg=jd_text, expect_json=True)
    
    try:
        jd_skills = jd_skills_raw if isinstance(jd_skills_raw, dict) else json.loads(jd_skills_raw)
        all_jd_skills = jd_skills.get("required", []) + jd_skills.get("preferred", [])
    except Exception:
        all_jd_skills = ["Python", "JavaScript", "Problem Solving"] # Fallback
        
    # 2. Dynamically build parallel tasks based on provided profiles
    tasks = []
    if "github" in candidate_profiles and candidate_profiles["github"]:
        tasks.append(_safe_fetch("github", analyze_github, candidate_profiles["github"], all_jd_skills))
    if "leetcode" in candidate_profiles and candidate_profiles["leetcode"]:
        tasks.append(_safe_fetch("leetcode", fetch_leetcode, candidate_profiles["leetcode"]))
    if "gfg" in candidate_profiles and candidate_profiles["gfg"]:
        tasks.append(_safe_fetch("gfg", fetch_gfg, candidate_profiles["gfg"]))
    if "codechef" in candidate_profiles and candidate_profiles["codechef"]:
        tasks.append(_safe_fetch("codechef", fetch_codechef, candidate_profiles["codechef"]))
    if "codeforces" in candidate_profiles and candidate_profiles["codeforces"]:
        tasks.append(_safe_fetch("codeforces", fetch_codeforces, candidate_profiles["codeforces"]))
    if "hackerrank" in candidate_profiles and candidate_profiles["hackerrank"]:
        tasks.append(_safe_fetch("hackerrank", fetch_hackerrank, candidate_profiles["hackerrank"]))
    if "kaggle" in candidate_profiles and candidate_profiles["kaggle"]:
        tasks.append(_safe_fetch("kaggle", fetch_kaggle, candidate_profiles["kaggle"]))

    # Execute all provided platforms at the exact same time
    results = await asyncio.gather(*tasks)
    telemetry = {platform: data for platform, data in results}

    # 3. Calculate Base Score
    total_weight = 0.0
    earned_score = 0.0
    verified_skills = []

    if "github" in telemetry and "error" not in telemetry["github"]:
        gh_data = telemetry["github"]
        gh_score = gh_data.get("score_raw", 0.0)
        earned_score += gh_score * 0.40
        total_weight += 0.40
        verified_skills.extend([s for s, v in gh_data.get("skill_verification", {}).items() if v.get("verdict") == "verified"])

    if "leetcode" in telemetry and "error" not in telemetry["leetcode"]:
        lc_score = telemetry["leetcode"].get("job_fitness_percent", 0.0) / 100.0
        earned_score += lc_score * 0.30
        total_weight += 0.30

    if "codechef" in telemetry and "error" not in telemetry["codechef"]:
        cc_rating = telemetry["codechef"].get("rating") or 1000
        cc_score = min(cc_rating / 2500.0, 1.0)
        earned_score += cc_score * 0.20
        total_weight += 0.20
        
    final_score = (earned_score / total_weight) * 100 if total_weight > 0 else 0.0

    # 4. The Explainability Receipt
    receipt_prompt = f"""
    You are an expert technical recruiter AI.
    Job Requirements: {all_jd_skills}
    Candidate Name: {candidate_profiles.get('name', 'Candidate')}
    Raw Telemetry Data: {json.dumps(telemetry)[:2000]} 

    TASK: Write a 3-sentence explainable report proving why this candidate matches (or doesn't match) the JD.
    CRITICAL CONSTRAINT: You MUST use the exact phrasing format: "We believe this candidate has [Skill/Trait] because of [Specific Evidence from Telemetry]". 
    Do not hallucinate. Use ONLY the provided telemetry data (e.g., GitHub commit entropy, LeetCode contest rating, verified AST imports).
    """
    
    receipt = await llm_call(system="You are a precise technical hiring assistant.", user_msg=receipt_prompt)

    # 5. Return structured payload
    return {
        "candidate_name": candidate_profiles.get("name", "Unknown"),
        "final_score_out_of_100": round(final_score, 1),
        "explainability_receipt": receipt,
        "skills": {
            "required_by_jd": all_jd_skills,
            "verified_via_evidence": list(set(verified_skills)),
            "missing_or_unverified": list(set(all_jd_skills) - set(verified_skills))
        },
        "raw_telemetry": telemetry
    }