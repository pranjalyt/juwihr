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

# NEW: Impact Area 02 Service
from tts.ttp_service import simulate_trajectory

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
    Orchestrates the verification of current skills AND the prediction of 
    learning potential (Impact Areas 01 & 02).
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
        required_skills = jd_skills.get("required", [])
        preferred_skills = jd_skills.get("preferred", [])
        all_jd_skills = required_skills + preferred_skills
    except Exception:
        all_jd_skills = ["Python", "JavaScript", "Problem Solving"]
        
    # 2. Dynamically build parallel tasks based on provided profiles
    tasks = []
    # Core Platforms
    if "github" in candidate_profiles and candidate_profiles["github"]:
        tasks.append(_safe_fetch("github", analyze_github, candidate_profiles["github"], all_jd_skills))
    if "leetcode" in candidate_profiles and candidate_profiles["leetcode"]:
        tasks.append(_safe_fetch("leetcode", fetch_leetcode, candidate_profiles["leetcode"]))
    
    # Competitive Programming / Extra Signals
    platforms = ["gfg", "codechef", "codeforces", "hackerrank", "kaggle"]
    funcs = [fetch_gfg, fetch_codechef, fetch_codeforces, fetch_hackerrank, fetch_kaggle]
    
    for platform, func in zip(platforms, funcs):
        if platform in candidate_profiles and candidate_profiles[platform]:
            tasks.append(_safe_fetch(platform, func, candidate_profiles[platform]))

    # Execute all provided platforms at the exact same time
    results = await asyncio.gather(*tasks)
    telemetry = {platform: data for platform, data in results}

    # 3. Calculate Base Score (Impact Area 01)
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

    # 4. LEARNING TRAJECTORY SIMULATION (Impact Area 02)
    missing_skills = list(set(all_jd_skills) - set(verified_skills))
    ttp_data = simulate_trajectory(verified_skills, missing_skills, telemetry)

    # 5. The Explainability Receipt
    receipt_prompt = f"""
    You are an expert technical recruiter AI.
    Job Requirements: {all_jd_skills}
    Candidate Name: {candidate_profiles.get('name', 'Candidate')}
    Trajectory Prediction: {ttp_data['total_weeks_to_onboard']} weeks onboarding.
    Verified Skills: {verified_skills}

    TASK: Write a 3-sentence report. 
    Sentence 1 must use: "We believe this candidate has [Skill] because of [Specific Evidence from Telemetry]". 
    Sentence 2 must analyze their learning potential/TTP based on their competitive programming/github signals.
    Sentence 3 must be a final verdict on adaptability.
    """
    
    receipt = await llm_call(system="You are a precise technical hiring assistant.", user_msg=receipt_prompt)

    # 6. Return comprehensive payload
    return {
        "candidate_name": candidate_profiles.get("name", "Unknown"),
        "final_score_out_of_100": round(final_score, 1),
        "explainability_receipt": receipt,
        "trajectory": ttp_data,
        "skills": {
            "required_by_jd": all_jd_skills,
            "verified_via_evidence": list(set(verified_skills)),
            "missing_or_unverified": missing_skills
        },
        "raw_telemetry": telemetry
    }