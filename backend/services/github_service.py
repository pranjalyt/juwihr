import ast as py_ast
import re
import statistics
import datetime
from github import Github, GithubException

# Security Note: Consider moving this token to a .env file using python-dotenv in production!
_gh = Github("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")

ENTRY_POINTS = [
    "main.py", "app.py", "run.py", "server.py", "__init__.py",
    "app/main.py", "src/main.py", "api/main.py", "app/__init__.py"
]
DEP_FILES = ["requirements.txt", "pyproject.toml", "setup.py", "Pipfile"]


def analyze_github(username: str, claimed_skills: list[str]) -> dict:
    """Analyzes a GitHub profile synchronously. (Run via threadpool in FastAPI)."""
    try:
        user  = _gh.get_user(username)
        repos = [r for r in user.get_repos() if not r.fork][:10]

        lang_totals = {}
        for repo in repos:
            try:
                for lang, count in repo.get_languages().items():
                    lang_totals[lang] = lang_totals.get(lang, 0) + count
            except GithubException:
                continue

        commits       = _get_commits(user, repos)
        skill_results = _verify_skills(repos, claimed_skills)
        score         = _compute_score(user, lang_totals, commits, skill_results)

        return {
            "username":           username,
            "public_repos":       user.public_repos,
            "account_age_days":   (
                datetime.datetime.now(datetime.timezone.utc) - user.created_at
            ).days,
            "top_languages":      dict(
                sorted(lang_totals.items(), key=lambda x: -x[1])[:6]
            ),
            "commit_stats":       commits,
            "skill_verification": skill_results,
            "score_raw":          score,
            "skill_level":        _categorize_skill_level(score),
        }

    except GithubException as e:
        return {"error": str(e), "username": username, "score_raw": 0.0, "skill_level": "Low"}


def _categorize_skill_level(score: float) -> str:
    if score >= 0.75:
        return "High"
    elif score >= 0.45:
        return "Mid"
    else:
        return "Low"


def _get_commits(user, repos) -> dict:
    messages = []
    for repo in repos[:8]:
        try:
            for c in repo.get_commits(author=user):
                messages.append(c.commit.message.split("\n")[0])
                if len(messages) >= 100:
                    break
        except GithubException:
            continue

    if not messages:
        return {"count": 0, "ai_risk_score": 0.5}

    lengths    = [len(m) for m in messages]
    entropy    = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
    todo_count = sum(
        1 for m in messages
        if re.search(r"\b(fix|bug|wip|hack|todo|refactor)\b", m, re.I)
    )

    ai_risk = 0.0
    if entropy < 8:       ai_risk += 0.3
    if todo_count == 0:   ai_risk += 0.2
    if len(messages) < 5: ai_risk += 0.2

    return {
        "count":          len(messages),
        "entropy_score":  round(entropy, 2),
        "todo_count":     todo_count,
        "ai_risk_score":  round(min(ai_risk, 1.0), 2),
    }


def _verify_skills(repos, claimed_skills: list[str]) -> dict:
    results = {}

    for skill in claimed_skills:
        skill_lower = skill.lower()
        matched     = []

        for repo in repos:
            if not _skill_in_deps(repo, skill_lower):
                continue
            ast_result = _analyze_entry_point(repo)
            matched.append({
                "repo":         repo.name,
                "in_deps":      True,
                "ast_analysis": ast_result,
            })

        results[skill] = {
            "verdict":       "verified" if matched else "claimed_not_found",
            "matched_repos": matched[:2],
        }

    return results


def _skill_in_deps(repo, skill_lower: str) -> bool:
    for dep_file in DEP_FILES:
        try:
            content = repo.get_contents(dep_file).decoded_content.decode(
                "utf-8", errors="ignore"
            )
            if skill_lower in content.lower():
                return True
        except Exception:
            continue
    return False


def _analyze_entry_point(repo) -> dict:
    for fname in ENTRY_POINTS:
        try:
            code = repo.get_contents(fname).decoded_content.decode(
                "utf-8", errors="ignore"
            )
            return _ast_metrics(code, fname)
        except Exception:
            continue
    return {"error": "no entry point found"}


def _ast_metrics(code: str, filename: str) -> dict:
    try:
        tree = py_ast.parse(code)
    except SyntaxError:
        return {"error": "syntax error"}

    functions = [
        n for n in py_ast.walk(tree)
        if isinstance(n, (py_ast.FunctionDef, py_ast.AsyncFunctionDef))
    ]

    depths    = [_loop_depth(fn) for fn in functions]
    max_depth = max(depths, default=0)

    dump         = py_ast.dump(tree)
    has_router   = "APIRouter"       in dump
    has_pydantic = "BaseModel"       in dump
    has_depends  = "Depends"         in dump
    has_http_exc = "HTTPException"   in dump
    has_bg_tasks = "BackgroundTasks" in dump
    has_yield    = "Yield"           in dump 
    
    # Updated out of 6 points to account for advanced FastAPI concepts
    arch_score   = sum([has_router, has_pydantic, has_depends, has_http_exc, has_bg_tasks, has_yield]) / 6.0

    lines         = code.splitlines()
    todo_count    = sum(1 for l in lines if re.search(r"\b(TODO|FIXME|HACK)\b", l, re.I))
    comment_ratio = sum(1 for l in lines if l.strip().startswith("#")) / max(len(lines), 1)

    return {
        "file":                filename,
        "lines":               len(lines),
        "max_nesting_depth":   max_depth,
        "arch_score":          round(arch_score, 2),
        "todo_count":          todo_count,
        "comment_ratio":       round(comment_ratio, 2),
    }


def _loop_depth(node, current=0) -> int:
    if isinstance(node, (py_ast.For, py_ast.While)):
        current += 1
    return max(
        (_loop_depth(child, current) for child in py_ast.iter_child_nodes(node)),
        default=current,
    )


def _compute_score(user, lang_totals, commits, skill_results) -> float:
    score = 0.0

    age_days = (
        datetime.datetime.now(datetime.timezone.utc) - user.created_at
    ).days
    score += min(age_days / 730, 1.0) * 0.15
    score += min(len(lang_totals) / 6, 1.0) * 0.10
    score += min(commits.get("count", 0) / 150, 1.0) * 0.15

    verified = sum(
        1 for v in skill_results.values() if v["verdict"] == "verified"
    )
    total  = max(len(skill_results), 1)
    score += (verified / total) * 0.40

    ai_risk = commits.get("ai_risk_score", 0.0)
    score  -= ai_risk * 0.10

    return round(max(0.0, min(score, 1.0)), 4)