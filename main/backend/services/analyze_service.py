"""
main/backend/services/analyze_service.py
─────────────────────────────────────────────────────────────────────────────
Central orchestration engine for candidate analysis.

Coordinates:
  1. JD semantic parsing         → LLM agent
  2. Parallel platform telemetry → GitHub, LeetCode, GFG, CodeChef, CF, HR, Kaggle
  3. Base score calculation      → weighted platform signals (Impact Area 01)
  4. Learning trajectory         → TTS engine                (Impact Area 02)
  5. Explainability receipt      → LLM agent

Returns a comprehensive structured payload consumed by /api/analyze.
"""

import asyncio
import json
import logging
from fastapi.concurrency import run_in_threadpool

from backend.services.llm_service import llm_call
from backend.services.github_service import analyze_github
from backend.services.platform_services import (
    fetch_leetcode, fetch_gfg, fetch_codechef,
    fetch_codeforces, fetch_hackerrank, fetch_kaggle,
)
from backend.services.tts.ttp_service import simulate_trajectory

logger = logging.getLogger(__name__)

GITHUB_TIMEOUT = 60   # seconds — generous ceiling for the full repo scan


# ── Internal helpers ──────────────────────────────────────────────────────────

async def _safe_fetch(platform_name: str, func, *args) -> tuple:
    """
    Safely executes a platform API call (sync or async).
    Always returns (platform_name, result_dict) — never raises.
    """
    logger.info("[telemetry] ▶ starting %s fetch", platform_name)
    try:
        if asyncio.iscoroutinefunction(func):
            res = await func(*args)
        else:
            res = await run_in_threadpool(func, *args)
        result = res.model_dump() if hasattr(res, "model_dump") else res
        logger.info("[telemetry] ✓ finished %s fetch", platform_name)
        return platform_name, result
    except Exception as e:
        logger.warning("[telemetry] ✗ %s fetch failed: %s", platform_name, e)
        return platform_name, {"error": str(e)}


# ── Public API ────────────────────────────────────────────────────────────────

async def run_candidate_analysis(jd_text: str, candidate_profiles: dict) -> dict:
    """
    Full analysis pipeline for a single candidate against a Job Description.

    Args:
        jd_text:            Raw Job Description text.
        candidate_profiles: Dict of {platform: handle, ...} with 'name' key.

    Returns:
        Structured dict with:
          - candidate_name
          - final_score_out_of_100
          - explainability_receipt
          - trajectory  (TTS output)
          - skills      (required / verified / missing)
          - raw_telemetry
    """

    # ── Step 1: Parse JD with LLM ─────────────────────────────────────────────
    jd_prompt = (
        "You are a strict skill extraction engine. Extract technical skills from "
        "the Job Description. Return ONLY valid JSON with this exact schema: "
        '{"required": ["skill1"], "preferred": ["skill2"]}. '
        "Do not output markdown formatting, backticks, or explanations."
    )
    jd_skills_raw = await llm_call(system=jd_prompt, user_msg=jd_text, expect_json=True)

    try:
        jd_skills    = jd_skills_raw if isinstance(jd_skills_raw, dict) else json.loads(jd_skills_raw)
        required     = jd_skills.get("required", [])
        preferred    = jd_skills.get("preferred", [])
        all_jd_skills = required + preferred
    except Exception:
        all_jd_skills = ["Python", "JavaScript", "Problem Solving"]

    # ── Step 2: Build & execute parallel platform tasks ───────────────────────
    tasks = []

    if candidate_profiles.get("github"):
        # Wrap in wait_for so a slow/hanging GitHub API never blocks the whole request
        async def _github_with_timeout():
            logger.info("[telemetry] ▶ starting github fetch (timeout=%ds)", GITHUB_TIMEOUT)
            try:
                result = await asyncio.wait_for(
                    run_in_threadpool(
                        analyze_github,
                        candidate_profiles["github"],
                        all_jd_skills,
                    ),
                    timeout=GITHUB_TIMEOUT,
                )
                logger.info("[telemetry] ✓ finished github fetch")
                return "github", result
            except asyncio.TimeoutError:
                logger.warning("[telemetry] ✗ github fetch timed out after %ds", GITHUB_TIMEOUT)
                return "github", {"error": f"GitHub analysis timed out after {GITHUB_TIMEOUT}s"}
            except Exception as e:
                logger.warning("[telemetry] ✗ github fetch failed: %s", e)
                return "github", {"error": str(e)}

        tasks.append(_github_with_timeout())

    if candidate_profiles.get("leetcode"):
        tasks.append(_safe_fetch("leetcode", fetch_leetcode, candidate_profiles["leetcode"]))

    _extra = [
        ("gfg",        fetch_gfg),
        ("codechef",   fetch_codechef),
        ("codeforces", fetch_codeforces),
        ("hackerrank", fetch_hackerrank),
        ("kaggle",     fetch_kaggle),
    ]
    for platform, func in _extra:
        if candidate_profiles.get(platform):
            tasks.append(_safe_fetch(platform, func, candidate_profiles[platform]))

    logger.info("[telemetry] running %d platform tasks in parallel", len(tasks))
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    telemetry: dict = {}
    for item in raw_results:
        if isinstance(item, Exception):
            logger.error("[telemetry] unhandled exception in gather: %s", item)
            continue
        platform_name, data = item
        telemetry[platform_name] = data
    logger.info("[telemetry] all tasks done — platforms: %s", list(telemetry.keys()))

    # ── Step 3: Weighted base score (Impact Area 01) ──────────────────────────
    total_weight  = 0.0
    earned_score  = 0.0
    verified_skills: list[str] = []

    if "github" in telemetry and "error" not in telemetry["github"]:
        gh    = telemetry["github"]
        score = gh.get("score_raw", 0.0)
        earned_score  += score * 0.40
        total_weight  += 0.40
        verified_skills.extend(
            s for s, v in gh.get("skill_verification", {}).items()
            if v.get("verdict") == "verified"
        )

    if "leetcode" in telemetry and "error" not in telemetry["leetcode"]:
        lc_score      = telemetry["leetcode"].get("job_fitness_percent", 0.0) / 100.0
        earned_score  += lc_score * 0.30
        total_weight  += 0.30

    if "codechef" in telemetry and "error" not in telemetry["codechef"]:
        cc_rating     = telemetry["codechef"].get("rating") or 1000
        cc_score      = min(cc_rating / 2500.0, 1.0)
        earned_score  += cc_score * 0.20
        total_weight  += 0.20

    final_score = (earned_score / total_weight) * 100 if total_weight > 0 else 0.0

    # ── Step 4: Learning trajectory (Impact Area 02) ──────────────────────────
    missing_skills = list(set(all_jd_skills) - set(verified_skills))
    ttp_data       = simulate_trajectory(verified_skills, missing_skills, telemetry)

    # ── Step 5: Explainability receipt (LLM) ──────────────────────────────────
    receipt_prompt = (
        f"You are an expert technical recruiter AI.\n"
        f"Job Requirements: {all_jd_skills}\n"
        f"Candidate Name: {candidate_profiles.get('name', 'Candidate')}\n"
        f"Trajectory Prediction: {ttp_data['total_weeks_to_onboard']} weeks onboarding.\n"
        f"Verified Skills: {verified_skills}\n\n"
        "TASK: Write a 3-sentence report.\n"
        "Sentence 1: Use \"We believe this candidate has [Skill] because of [Specific Evidence from Telemetry]\".\n"
        "Sentence 2: Analyze their learning potential/TTP based on competitive programming/GitHub signals.\n"
        "Sentence 3: Give a final verdict on adaptability."
    )
    receipt = await llm_call(
        system="You are a precise technical hiring assistant.",
        user_msg=receipt_prompt,
    )

    # ── Step 6: Return unified payload ────────────────────────────────────────
    return {
        "candidate_name":        candidate_profiles.get("name", "Unknown"),
        "final_score_out_of_100": round(final_score, 1),
        "explainability_receipt": receipt,
        "trajectory":             ttp_data,
        "skills": {
            "required_by_jd":       all_jd_skills,
            "verified_via_evidence": list(set(verified_skills)),
            "missing_or_unverified": missing_skills,
        },
        "raw_telemetry": telemetry,
    }
