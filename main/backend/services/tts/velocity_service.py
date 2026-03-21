"""
main/backend/services/tts/velocity_service.py
─────────────────────────────────────────────────────────────────────────────
Learning velocity calculator.

Computes a velocity multiplier (< 1.0 = faster learner, 1.0 = baseline)
from three platform signals:
  - LeetCode: problem-solving volume and depth
  - GitHub:   commit entropy (diversity / consistency of work)
  - Codeforces: contest rating (algorithmic reasoning power)

Usage:
    from backend.services.tts.velocity_service import calculate_learning_velocity
    v = calculate_learning_velocity(telemetry_dict)
"""


def calculate_learning_velocity(telemetry: dict) -> float:
    """
    Returns a float in [0.4, 1.0].
      - 1.0 → average learner (baseline)
      - 0.4 → maximum speed (absolute prodigy cap)

    The lower the value, the faster the candidate learns missing skills.
    """
    velocity = 1.0

    # ── Signal 1: LeetCode volume ─────────────────────────────────────────────
    lc = telemetry.get("leetcode", {})
    if not lc.get("error"):
        raw_stats    = lc.get("raw_stats", {})
        total_solved = raw_stats.get("total", 0) or lc.get("total_solved", 0)

        if total_solved > 500:  velocity -= 0.20
        if total_solved > 1000: velocity -= 0.10

        # Hard problem density → advanced reasoning
        hard_solved = raw_stats.get("hard", 0)
        if hard_solved > 100:   velocity -= 0.05

    # ── Signal 2: GitHub commit entropy ───────────────────────────────────────
    gh = telemetry.get("github", {})
    if not gh.get("error"):
        commit_stats = gh.get("commit_stats", {})
        entropy      = commit_stats.get("entropy_score", 0.0)
        if entropy > 12:  velocity -= 0.10   # Diverse, high-volume committer
        elif entropy > 8: velocity -= 0.05

        # Low AI-risk score → authentic, organic learner
        ai_risk = commit_stats.get("ai_risk_score", 1.0)
        if ai_risk < 0.2: velocity -= 0.05

    # ── Signal 3: Codeforces rating (genius multiplier) ───────────────────────
    cf = telemetry.get("codeforces", {})
    if not cf.get("error"):
        rating = cf.get("rating", 1200)
        if rating >= 2100:  velocity -= 0.35   # Grandmaster / LGM
        elif rating >= 1900: velocity -= 0.25  # Master
        elif rating >= 1600: velocity -= 0.15  # Expert

    return round(max(0.4, velocity), 4)
