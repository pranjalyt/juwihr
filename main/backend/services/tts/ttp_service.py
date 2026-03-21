"""
main/backend/services/tts/ttp_service.py
─────────────────────────────────────────────────────────────────────────────
Time-To-Productivity (TTP) simulation engine.

Combines:
  - Skill-distance graph   (graph_service.find_learning_distance)
  - Learning velocity      (velocity_service.calculate_learning_velocity)

TTP Formula per skill:
  skill_ttp_weeks = distance × velocity × BASE_WEEKS_PER_UNIT

Usage:
    from backend.services.tts.ttp_service import simulate_trajectory
    result = simulate_trajectory(verified_skills, missing_skills, telemetry)
"""

from backend.services.tts.graph_service import find_learning_distance
from backend.services.tts.velocity_service import calculate_learning_velocity

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_WEEKS_PER_UNIT = 2.0   # Weeks a baseline learner needs per distance unit
DAYS_PER_WEEK       = 5     # Working days


def simulate_trajectory(
    verified_skills: list[str],
    missing_skills: list[str],
    telemetry: dict,
) -> dict:
    """
    Simulates how quickly a candidate can close their skill gaps.

    Args:
        verified_skills: Skills confirmed by platform telemetry.
        missing_skills:  Skills required by the JD but not verified.
        telemetry:       Raw telemetry dict from all platform fetches.

    Returns:
        {
          "total_weeks_to_onboard": float,
          "learning_velocity_index": float,   # e.g. 2.5 means 2.5× faster
          "gap_breakdown": [
              {"skill": str, "difficulty": "Low"|"Medium"|"High",
               "estimated_days": int}, ...
          ]
        }
    """
    velocity    = calculate_learning_velocity(telemetry)
    gap_analysis: list[dict] = []
    total_weeks = 0.0

    for skill in missing_skills:
        distance  = find_learning_distance(verified_skills, skill)
        skill_ttp = round(distance * velocity * BASE_WEEKS_PER_UNIT, 1)
        total_weeks += skill_ttp

        if distance < 0.5:
            difficulty = "Low"
        elif distance < 1.5:
            difficulty = "Medium"
        else:
            difficulty = "High"

        gap_analysis.append({
            "skill":          skill,
            "difficulty":     difficulty,
            "estimated_days": round(skill_ttp * DAYS_PER_WEEK),
        })

    # Sort: quickest wins first so the UI shows easiest items at the top
    gap_analysis.sort(key=lambda x: x["estimated_days"])

    velocity_index = round(1.0 / velocity, 2)   # >1.0 means faster than baseline

    return {
        "total_weeks_to_onboard":  round(total_weeks, 1),
        "learning_velocity_index": velocity_index,
        "gap_breakdown":           gap_analysis,
    }
