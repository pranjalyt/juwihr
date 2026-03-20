def calculate_learning_velocity(telemetry):
    """
    Calculates a multiplier where < 1.0 is a 'High Speed Learner'.
    """
    base_velocity = 1.0
    
    # Signal 1: LeetCode (Problem Solving Foundation)
    lc = telemetry.get("leetcode", {})
    if not lc.get("error"):
        # If they are in the top % or solve many problems, they learn faster
        total_solved = lc.get("total_solved", 0)
        if total_solved > 500: base_velocity -= 0.2
        if total_solved > 1000: base_velocity -= 0.1
    
    # Signal 2: GitHub (Build Consistency)
    gh = telemetry.get("github", {})
    if not gh.get("error"):
        # High commit entropy = active brain
        entropy = gh.get("commit_entropy", 0.5)
        if entropy > 0.8: base_velocity -= 0.15
    
    # Signal 3: Codeforces (The 'Genius' Multiplier)
    cf = telemetry.get("codeforces", {})
    if not cf.get("error"):
        rating = cf.get("rating", 1200)
        if rating > 1600: base_velocity -= 0.3 # Expert level absorbs tech instantly
        
    return max(0.4, base_velocity) # Caps at 0.4x speed for absolute prodigies