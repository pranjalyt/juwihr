import networkx as nx

def get_skill_graph():
    G = nx.Graph()
    
    # Relationships: (Node A, Node B, Weight) 
    # Weight represents "Learning Difficulty Distance" (Lower = Easier to pivot)
    skills = [
        # Frontend Ecosystem
        ("JavaScript", "TypeScript", 0.3), ("React", "Next.js", 0.2), 
        ("React", "Vue", 0.8), ("Vue", "Svelte", 0.7),
        
        # Backend Ecosystem
        ("Python", "FastAPI", 0.2), ("Python", "Django", 0.6),
        ("FastAPI", "Go", 1.5), ("Node.js", "Express", 0.2),
        
        # Systems & Low Level
        ("C++", "Rust", 1.2), ("C", "C++", 0.4), ("C++", "Embedded", 0.8),
        
        # AI & Data
        ("Python", "PyTorch", 0.5), ("PyTorch", "TensorFlow", 0.4),
        ("SQL", "PostgreSQL", 0.1), ("PostgreSQL", "Redis", 1.2),
        
        # DevOps
        ("Docker", "Kubernetes", 1.5), ("AWS", "Terraform", 1.0)
    ]
    
    G.add_weighted_edges_from(skills)
    return G

def find_learning_distance(owned_skills, target_skill):
    G = get_skill_graph()
    if target_skill in owned_skills: return 0.0
    
    # If target skill isn't in our graph, default to "Hard" (3.0 units)
    if not G.has_node(target_skill): return 3.0
    
    min_dist = 5.0 # Starting high
    for skill in owned_skills:
        if G.has_node(skill):
            try:
                # Use Dijkstra to find the easiest learning path
                path_len = nx.shortest_path_length(G, source=skill, target=target_skill, weight='weight')
                min_dist = min(min_dist, path_len)
            except nx.NetworkXNoPath:
                continue
    return min_dist