"""
main/backend/services/tts/graph_service.py
─────────────────────────────────────────────────────────────────────────────
Skill-distance graph using NetworkX.

Models the "cognitive distance" between technical skills using a weighted
undirected graph. Dijkstra's algorithm finds the shortest (easiest) learning
path between any two nodes.

Usage:
    from backend.services.tts.graph_service import find_learning_distance
    dist = find_learning_distance(["Python", "FastAPI"], "Docker")
"""

import networkx as nx


def get_skill_graph() -> nx.Graph:
    """
    Build and return the skill-relationship graph.
    Edge weights represent Learning Difficulty Distance:
      low  (< 0.5)  → skills practically co-learned
      mid  (0.5–1.5)→ adjacent but distinct
      high (> 1.5)  → significant pivot required
    """
    G = nx.Graph()

    edges = [
        # ── Frontend ecosystem ────────────────────────────────────────────
        ("JavaScript",  "TypeScript",   0.3),
        ("React",       "Next.js",      0.2),
        ("React",       "Vue",          0.8),
        ("Vue",         "Svelte",       0.7),
        ("JavaScript",  "React",        0.5),

        # ── Backend ecosystem ─────────────────────────────────────────────
        ("Python",      "FastAPI",      0.2),
        ("Python",      "Django",       0.6),
        ("FastAPI",     "Go",           1.5),
        ("Node.js",     "Express",      0.2),
        ("Node.js",     "JavaScript",   0.1),

        # ── Systems & low-level ────────────────────────────────────────────
        ("C++",         "Rust",         1.2),
        ("C",           "C++",          0.4),
        ("C++",         "Embedded",     0.8),

        # ── AI & data ─────────────────────────────────────────────────────
        ("Python",      "PyTorch",      0.5),
        ("PyTorch",     "TensorFlow",   0.4),
        ("Python",      "NumPy",        0.3),
        ("NumPy",       "Pandas",       0.2),

        # ── Databases ─────────────────────────────────────────────────────
        ("SQL",         "PostgreSQL",   0.1),
        ("PostgreSQL",  "MySQL",        0.3),
        ("PostgreSQL",  "Redis",        1.2),
        ("Redis",       "Memcached",    0.4),

        # ── DevOps & infra ────────────────────────────────────────────────
        ("Docker",      "Kubernetes",   1.5),
        ("Docker",      "Linux",        0.6),
        ("AWS",         "Terraform",    1.0),
        ("AWS",         "GCP",          0.8),
        ("Linux",       "Bash",         0.3),
    ]

    G.add_weighted_edges_from(edges)
    return G


def find_learning_distance(owned_skills: list[str], target_skill: str) -> float:
    """
    Return the minimum learning-difficulty distance from any owned skill to
    the target skill in the graph.

    Returns:
      0.0    — candidate already has this skill
      3.0    — target not in our graph (treat as hard)
      0–5.0  — Dijkstra shortest-path weight
    """
    if target_skill in owned_skills:
        return 0.0

    G = get_skill_graph()

    if not G.has_node(target_skill):
        return 3.0   # Unknown skill → default to Hard

    min_dist = 5.0
    for skill in owned_skills:
        if G.has_node(skill):
            try:
                path_len = nx.shortest_path_length(
                    G, source=skill, target=target_skill, weight="weight"
                )
                min_dist = min(min_dist, path_len)
            except nx.NetworkXNoPath:
                continue

    return min_dist
