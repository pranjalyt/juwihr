from tts.graph_service import find_learning_distance
from tts.velocity_service import calculate_learning_velocity

def simulate_trajectory(verified_skills, missing_skills, telemetry):
    velocity = calculate_learning_velocity(telemetry)
    gap_analysis = []
    total_weeks = 0
    
    for skill in missing_skills:
        distance = find_learning_distance(verified_skills, skill)
        
        # TTP Formula: (Distance * Velocity) * Baseline 2 weeks per unit
        skill_ttp = round((distance * velocity) * 2, 1)
        total_weeks += skill_ttp
        
        gap_analysis.append({
            "skill": skill,
            "difficulty": "Low" if distance < 0.5 else "Medium" if distance < 1.5 else "High",
            "estimated_days": round(skill_ttp * 5) # 5 day work week
        })
        
    return {
        "total_weeks_to_onboard": round(total_weeks, 1),
        "learning_velocity_index": round(1/velocity, 2), # e.g. 2.5x speed
        "gap_breakdown": gap_analysis
    }