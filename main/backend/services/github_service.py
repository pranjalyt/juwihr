"""
main/backend/services/github_service.py
─────────────────────────────────────────────────────────────────────────────
GitHub profile analysis agent.

Pipeline (per candidate × JD skills):
  1. Fetch all non-fork repos (up to 15).
  2. Scan dep files per skill → find which repos USE the JD skills.
  3. Gather commit signals across repos.
  4. Discover primary entry point (main.py / app.py / …), read ≤5 000 chars.
  5. Code-quality analysis on the sample – 6 axes:
       • Modularity      – fn/class count, avg len, nesting depth
       • Security        – hardcoded secrets, SQL injection, eval, bare except
       • Architecture    – routers, DI, Pydantic, env config, type hints
       • Maintainability – comment ratio, docstring coverage, TODO density
       • Async Patterns  – async fn %, proper awaiting, mixed sync/async
       • Code Patterns   – wildcard imports, type-annotated fns, error handling
  6. Repo-level analysis – 4 new axes per matched repo:
       • Testing         – test files present, test-to-code ratio
       • CI / CD         – GitHub Actions, Travis, CircleCI, pre-commit
       • Repo Health     – README, license, open-issues, description
       • Dependency Health – dep count, pinned-version ratio, dev-deps present
  7. Per-skill verdict ("verified" | "claimed_not_found") + evidence.

All functions are synchronous / CPU-bound; call via
  `await run_in_threadpool(analyze_github, username, skills)`
from async contexts.
"""

import ast as py_ast
import re
import statistics
import datetime

from github import Github, GithubException

from backend.core.config import settings

import logging
_log = logging.getLogger(__name__)

# ── Authenticated GitHub client (singleton) ───────────────────────────────────
_pat = getattr(settings, "GITHUB_PAT", "") or ""
_gh  = Github(_pat) if _pat and not _pat.startswith("PASTE_") else Github()
# Note: unauthenticated = 60 req/hr; authenticated = 5000 req/hr


# ── Constants ─────────────────────────────────────────────────────────────────
MAX_REPOS         = 1           # non-fork repos to examine (only most recently pushed)
CODE_SAMPLE_CHARS = 5_000       # max chars read from an entry-point file

ENTRY_POINTS = [
    "main.py", "app.py", "run.py", "server.py",
    "app/main.py", "src/main.py", "api/main.py",
    "src/app.py",  "app/__init__.py",
]

DEP_FILES = [
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "Pipfile",
    "setup.cfg",
]

# Canonical package names that map onto common "skill" labels coming from the LLM.
# key → list of dep strings that prove the skill.
SKILL_ALIASES: dict[str, list[str]] = {
    "python":      ["python"],                         # present in pyproject.toml python_requires
    "fastapi":     ["fastapi"],
    "django":      ["django"],
    "flask":       ["flask"],
    "sqlalchemy":  ["sqlalchemy", "sqlmodel"],
    "postgresql":  ["psycopg2", "asyncpg", "psycopg"],
    "mysql":       ["mysqlclient", "pymysql", "aiomysql"],
    "redis":       ["redis", "aioredis"],
    "celery":      ["celery"],
    "docker":      ["docker"],                          # rare in deps, but some use docker-py
    "pytorch":     ["torch", "pytorch"],
    "tensorflow":  ["tensorflow", "tf-nightly"],
    "numpy":       ["numpy"],
    "pandas":      ["pandas"],
    "react":       ["react"],                           # JS – checked in package.json too
    "next.js":     ["next"],
    "typescript":  ["typescript", "ts-node"],
    "javascript":  ["node", "npm"],
    "node.js":     ["node", "express"],
    "express":     ["express"],
    "mongodb":     ["pymongo", "motor", "mongoose"],
    "graphql":     ["graphene", "strawberry", "ariadne", "graphql"],
    "kubernetes":  ["kubernetes"],
    "aws":         ["boto3", "botocore", "awscli"],
    "gcp":         ["google-cloud", "google-auth"],
    "terraform":   ["terraform"],                       # rarely in deps
    "go":          [],                                  # detected via lang stats
    "rust":        [],
    "java":        [],
    "c++":         [],
}

# JS dependency files (for React / Node projects)
JS_DEP_FILES = ["package.json"]


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_github(username: str, claimed_skills: list[str]) -> dict:
    """
    Main entry point. Synchronous – wrap in threadpool for FastAPI contexts.

    Returns a rich dict with:
      - username, public_repos, account_age_days
      - top_languages
      - commit_stats
      - skill_verification  (the core evidence map)
      - matched_projects    (repos that passed the dep scan, with quality scores)
      - score_raw
      - skill_level
    """
    try:
        user  = _gh.get_user(username)
        
        # Sort by most recently pushed; break early to avoid fetching all pages
        repos_lazy = user.get_repos(type="owner", sort="pushed", direction="desc")
        repos = []
        for r in repos_lazy:
            if not r.fork:
                repos.append(r)
            if len(repos) >= MAX_REPOS:
                break
        _log.info("[github] user=%s  repos_to_scan=%d", username, len(repos))

        # ── Language totals (aggregate across all repos) ──────────────────────
        lang_totals: dict[str, int] = {}
        for repo in repos:
            try:
                for lang, count in repo.get_languages().items():
                    lang_totals[lang] = lang_totals.get(lang, 0) + count
            except GithubException:
                continue

        # ── Commit signals ────────────────────────────────────────────────────
        commit_stats = _get_commits(user, repos)

        # ── Core: skill verification with project evidence ────────────────────
        skill_results, matched_projects = _verify_skills_with_evidence(
            repos, claimed_skills, lang_totals
        )

        # ── Final score ───────────────────────────────────────────────────────
        score = _compute_score(user, lang_totals, commit_stats, skill_results)

        return {
            "username":          username,
            "public_repos":      user.public_repos,
            "account_age_days":  (
                datetime.datetime.now(datetime.timezone.utc) - user.created_at
            ).days,
            "top_languages":     dict(
                sorted(lang_totals.items(), key=lambda x: -x[1])[:6]
            ),
            "commit_stats":      commit_stats,
            "skill_verification": skill_results,
            "matched_projects":  matched_projects,
            "score_raw":         score,
            "skill_level":       _categorize_skill_level(score),
        }

    except GithubException as e:
        _log.info("[github] done — score=%.3f  skill_level=%s  matched_projects=%d",
                  score, _categorize_skill_level(score), len(matched_projects))

        return {
            "error":       str(e),
            "username":    username,
            "score_raw":   0.0,
            "skill_level": "Low",
        }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 – SKILL VERIFICATION WITH PROJECT-LEVEL EVIDENCE
# ═══════════════════════════════════════════════════════════════════════════════

def _verify_skills_with_evidence(
    repos, claimed_skills: list[str], lang_totals: dict
) -> tuple[dict, list[dict]]:
    """
    For every JD-required skill:
      1. Scan every repo's dependency files for that skill token.
      2. For repos that match, read the primary entry point (≤5 000 chars).
      3. Run multi-axis quality analysis on the code sample.
      4. Emit a verdict + evidence.

    Also returns `matched_projects` — a flat list of analysed repo objects
    (deduplicated) for the top-level response.
    """
    # Map skill → canonical dep tokens to look for
    skill_tokens = _build_skill_tokens(claimed_skills)

    # repo_name → analysis cache (avoid re-analysing same repo for diff skills)
    repo_cache: dict[str, dict] = {}

    skill_results: dict = {}
    matched_projects: list[dict] = []
    seen_repos: set[str] = set()

    for skill in claimed_skills:
        tokens = skill_tokens.get(skill.lower(), [skill.lower()])
        matched_evidence: list[dict] = []

        for repo in repos:
            dep_match = _repo_matches_skill(repo, tokens, lang_totals, skill.lower())
            if not dep_match["matched"]:
                continue

            # Analyse the repo if not cached
            if repo.name not in repo_cache:
                analysis = _analyse_repo(repo)
                repo_cache[repo.name] = analysis
            else:
                analysis = repo_cache[repo.name]

            evidence = {
                "repo":          repo.name,
                "repo_url":      repo.html_url,
                "dep_file_hit":  dep_match["dep_file"],
                "matched_token": dep_match["token"],
                "stars":         repo.stargazers_count,
                "last_pushed":   repo.pushed_at.strftime("%Y-%m-%d") if repo.pushed_at else None,
                "code_quality":  analysis.get("quality"),
                "entry_point":   analysis.get("entry_point"),
                "testing":       analysis.get("testing"),
                "ci_cd":         analysis.get("ci_cd"),
                "repo_health":   analysis.get("repo_health"),
                "dep_health":    analysis.get("dep_health"),
            }
            matched_evidence.append(evidence)

            # Add to matched_projects (deduped)
            if repo.name not in seen_repos:
                seen_repos.add(repo.name)
                matched_projects.append({
                    "repo":         repo.name,
                    "repo_url":     repo.html_url,
                    "stars":        repo.stargazers_count,
                    "skills_found": [],
                    "entry_point":  analysis.get("entry_point"),
                    "quality":      analysis.get("quality"),
                    "testing":      analysis.get("testing"),
                    "ci_cd":        analysis.get("ci_cd"),
                    "repo_health":  analysis.get("repo_health"),
                    "dep_health":   analysis.get("dep_health"),
                })
            # Tag the skill onto the project
            for proj in matched_projects:
                if proj["repo"] == repo.name and skill not in proj["skills_found"]:
                    proj["skills_found"].append(skill)

        is_lang_hit = any(k.lower() == skill.lower() for k in lang_totals.keys())
        verdict = "verified" if (matched_evidence or is_lang_hit) else "claimed_not_found"

        skill_results[skill] = {
            "verdict":         verdict,
            "matched_repos":   matched_evidence[:3],          # top 3 evidence repos
            "repos_scanned":   len(repos),
        }

    return skill_results, matched_projects


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 – DEP-FILE SCANNING
# ═══════════════════════════════════════════════════════════════════════════════

def _build_skill_tokens(skills: list[str]) -> dict[str, list[str]]:
    """Map each raw skill label to the dep strings we should search for."""
    result = {}
    for skill in skills:
        key = skill.lower().strip()
        canonical = SKILL_ALIASES.get(key)
        if canonical is not None:
            result[key] = canonical if canonical else [key]
        else:
            result[key] = [key]
    return result


def _repo_matches_skill(
    repo, tokens: list[str], lang_totals: dict, skill_lower: str
) -> dict:
    """
    Returns {"matched": bool, "dep_file": str, "token": str}.

    Strategy:
      • For Python skills: scan requirements.txt, pyproject.toml, setup.py, Pipfile.
      • For JS skills: scan package.json.
      • For language skills without dep tokens (Go, Rust, Java, C++):
        fall back to the repo's detected language list.
    """
    # Language-only fallback (Go, Rust, Java, C++)
    if skill_lower in ("go", "rust", "java", "c++", "c", "kotlin", "swift"):
        try:
            languages = repo.get_languages()
            for lang in languages:
                if lang.lower() == skill_lower.replace("c++", "c++"):
                    return {"matched": True, "dep_file": "language_stats", "token": lang}
        except Exception:
            pass
        return {"matched": False, "dep_file": None, "token": None}

    # Python dep files
    for dep_file in DEP_FILES:
        try:
            content = repo.get_contents(dep_file).decoded_content.decode(
                "utf-8", errors="ignore"
            ).lower()
            for token in tokens:
                if _token_in_deps(token, content, dep_file):
                    return {"matched": True, "dep_file": dep_file, "token": token}
        except Exception:
            continue

    # JS dep files (package.json)
    for dep_file in JS_DEP_FILES:
        try:
            content = repo.get_contents(dep_file).decoded_content.decode(
                "utf-8", errors="ignore"
            ).lower()
            for token in tokens:
                if token in content:
                    return {"matched": True, "dep_file": dep_file, "token": token}
        except Exception:
            continue

    return {"matched": False, "dep_file": None, "token": None}


def _token_in_deps(token: str, content_lower: str, dep_file: str) -> bool:
    """
    Smarter matching than a bare substring search.
    requirements.txt: "fastapi" must appear as a package name (not inside a word).
    pyproject.toml: look for the token in [dependencies] / install_requires blocks.
    """
    if not token:
        return False
    # Word-boundary match so "flask" doesn't match "flaskext"
    pattern = r"(?<![a-z0-9_-])" + re.escape(token) + r"(?![a-z0-9_-])"
    return bool(re.search(pattern, content_lower))


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 – ENTRY-POINT DISCOVERY + CODE QUALITY (5 000 chars)
# ═══════════════════════════════════════════════════════════════════════════════

def _analyse_repo(repo) -> dict:
    """
    Fetch root_items ONCE, then pass them to all sub-analysers to
    eliminate redundant get_contents("") network calls.
    """
    _log.info("[github]   analysing repo: %s", repo.name)

    # ── ONE root listing for all sub-analysers ─────────────────────────────
    try:
        root_files = repo.get_contents("")          # single network call
        root_items = [f.name for f in root_files]
    except Exception:
        root_files = []
        root_items = []

    # ── Entry-point code quality ───────────────────────────────────────────
    quality     = None
    entry_point = None
    total_chars = 0
    sampled     = 0

    for fname in ENTRY_POINTS:
        try:
            raw         = repo.get_contents(fname).decoded_content.decode(
                "utf-8", errors="ignore"
            )
            code_sample = raw[:CODE_SAMPLE_CHARS]
            quality     = _code_quality(code_sample, fname)
            entry_point = fname
            total_chars = len(raw)
            sampled     = len(code_sample)
            break
        except Exception:
            continue

    # ── Repo-level axes (share root_items — no extra network calls) ────────
    testing     = _analyse_testing(repo, root_items, root_files)
    ci_cd       = _analyse_cicd(repo, root_items)
    repo_health = _analyse_repo_health(repo, root_items)
    dep_health  = _analyse_dep_health(repo)

    return {
        "entry_point":   entry_point,
        "total_chars":   total_chars,
        "sampled_chars": sampled,
        "quality":       quality,
        "testing":       testing,
        "ci_cd":         ci_cd,
        "repo_health":   repo_health,
        "dep_health":    dep_health,
    }


# ── Repo-level: Testing ────────────────────────────────────────────────────────

def _analyse_testing(repo, root_items: list, root_files: list) -> dict:
    """
    Detect tests using pre-fetched root listings (no extra network call).
    """
    has_tests        = False
    test_file_count  = 0
    has_pytest_cfg   = False
    has_conftest     = False

    # root_items already fetched by _analyse_repo
    if "tests" in root_items or "test" in root_items:
        has_tests = True
    if "pytest.ini" in root_items or "conftest.py" in root_items:
        has_pytest_cfg = True
    if "conftest.py" in root_items:
        has_conftest = True

    # Count test_*.py files in root (use root_files list, no extra call)
    for f in root_files:
        if f.name.startswith("test_") and f.name.endswith(".py"):
            has_tests = True
            test_file_count += 1

    # Count inside tests/ dir (one extra call, only when dir exists)
    if has_tests:
        for folder in ("tests", "test"):
            try:
                items = repo.get_contents(folder)
                test_file_count += sum(
                    1 for f in items
                    if f.name.endswith(".py") and f.name.startswith("test_")
                )
                break
            except Exception:
                pass

    return {
        "has_tests":       has_tests,
        "test_file_count": test_file_count,
        "has_pytest_cfg":  has_pytest_cfg,
        "has_conftest":    has_conftest,
        "testing_score":   round(
            (0.5 if has_tests else 0.0)
            + (0.3 if test_file_count >= 3 else test_file_count * 0.1)
            + (0.2 if has_pytest_cfg or has_conftest else 0.0),
            3,
        ),
    }


# ── Repo-level: CI / CD ─────────────────────────────────────────────────────

def _analyse_cicd(repo, root_items: list) -> dict:
    """Detect CI/CD tooling using pre-fetched root listing."""
    has_github_actions = False
    has_travis         = False
    has_circleci       = False
    has_pre_commit     = False
    has_makefile       = False
    workflow_names: list[str] = []

    # root_items already fetched
    if ".travis.yml" in root_items:
        has_travis = True
    if ".pre-commit-config.yaml" in root_items:
        has_pre_commit = True
    if "Makefile" in root_items or "makefile" in root_items:
        has_makefile = True

    try:
        repo.get_contents(".circleci")
        has_circleci = True
    except Exception:
        pass

    try:
        workflows = repo.get_contents(".github/workflows")
        has_github_actions = True
        workflow_names = [w.name for w in workflows if w.name.endswith(".yml")][:5]
    except Exception:
        pass

    ci_score = round(
        0.5 * int(has_github_actions)
        + 0.3 * int(has_travis or has_circleci)
        + 0.1 * int(has_pre_commit)
        + 0.1 * int(has_makefile),
        3,
    )

    return {
        "has_github_actions": has_github_actions,
        "workflow_files":     workflow_names,
        "has_travis":         has_travis,
        "has_circleci":       has_circleci,
        "has_pre_commit":     has_pre_commit,
        "has_makefile":       has_makefile,
        "ci_score":           ci_score,
    }


# ── Repo-level: Repo Health ─────────────────────────────────────────────────

def _analyse_repo_health(repo, root_items: list) -> dict:
    """Assess documentation hygiene using pre-fetched root listing."""
    has_readme       = False
    readme_length    = 0
    has_license      = False
    has_contributing = False
    has_description  = bool(repo.description)
    open_issues      = repo.open_issues_count or 0
    forks            = repo.forks_count or 0
    stars            = repo.stargazers_count or 0

    root_names = [n.lower() for n in root_items]

    readme_candidates = [n for n in root_names if n.startswith("readme")]
    if readme_candidates:
        has_readme = True
        try:
            readme_raw = repo.get_readme().decoded_content.decode(
                "utf-8", errors="ignore"
            )
            readme_length = len(readme_raw)
        except Exception:
            pass

    if any(n.startswith("license") for n in root_names):
        has_license = True
    if "contributing.md" in root_names or "contributing.rst" in root_names:
        has_contributing = True

    health_score = round(
        0.30 * int(has_readme)
        + 0.10 * min(readme_length / 1000, 1.0)
        + 0.20 * int(has_license)
        + 0.10 * int(has_description)
        + 0.10 * int(has_contributing)
        + 0.20 * min(stars / 10, 1.0),
        3,
    )

    return {
        "has_readme":       has_readme,
        "readme_length":    readme_length,
        "has_license":      has_license,
        "has_description":  has_description,
        "has_contributing": has_contributing,
        "open_issues":      open_issues,
        "forks":            forks,
        "stars":            stars,
        "health_score":     health_score,
    }


# ── Repo-level: Dependency Health ─────────────────────────────────────────────

def _analyse_dep_health(repo) -> dict:
    """
    Parse requirements.txt (primary) to assess dependency discipline:
    – total dep count
    – pinned ratio  (dep==x.y.z vs dep>=x or bare dep)
    – dev-deps present  (requirements-dev.txt / requirements_test.txt)
    """
    total_deps    = 0
    pinned_deps   = 0
    has_dev_deps  = False
    dep_file_used = None

    # Try requirements.txt first, then pyproject.toml
    for fname in ("requirements.txt", "requirements-dev.txt",
                  "requirements_dev.txt", "requirements_test.txt"):
        try:
            content = repo.get_contents(fname).decoded_content.decode(
                "utf-8", errors="ignore"
            )
            if fname.startswith("requirements-") or "dev" in fname or "test" in fname:
                has_dev_deps = True
                continue
            dep_file_used = fname
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                total_deps += 1
                if re.search(r"==", line):
                    pinned_deps += 1
        except Exception:
            continue

    pinned_ratio = round(pinned_deps / max(total_deps, 1), 3)

    dep_score = round(
        0.4 * pinned_ratio                              # pinning discipline
        + 0.3 * min(total_deps / 10, 1.0)              # has meaningful deps
        + 0.2 * int(has_dev_deps)                      # separates dev/prod
        + 0.1 * int(dep_file_used is not None),        # has a dep file at all
        3,
    )

    return {
        "dep_file":       dep_file_used,
        "total_deps":     total_deps,
        "pinned_deps":    pinned_deps,
        "pinned_ratio":   pinned_ratio,
        "has_dev_deps":   has_dev_deps,
        "dep_score":      dep_score,
    }


def _code_quality(code: str, filename: str) -> dict:
    """
    Multi-axis quality analysis on a ≤5 000-char code sample.

    Axes:
      1. Modularity      – fn/class count, avg fn length, nesting depth
      2. Security        – hardcoded secrets, SQL injection, eval, bare except
      3. Architecture    – routers, DI, Pydantic, env config, type hints
      4. Maintainability – comment ratio, docstring coverage, TODO density
      5. Async Patterns  – async fn ratio, mixed sync/async detection
      6. Code Patterns   – wildcard imports, return-type annotations, error handling

    Returns per-axis scores (0.0–1.0) + composite quality_score.
    """
    lines = code.splitlines()

    # ── AST (best-effort; truncated samples may have SyntaxError at EOF) ──
    ast_data      = _safe_ast(code)
    functions     = ast_data.get("functions", [])
    classes       = ast_data.get("classes", [])
    max_depth     = ast_data.get("max_depth", 0)
    fn_lengths    = ast_data.get("fn_lengths", [])
    async_fns     = ast_data.get("async_functions", [])
    annotated_fns = ast_data.get("annotated_functions", [])

    fn_count = len(functions)

    # ── 1. MODULARITY ─────────────────────────────────────────────────────
    cls_count  = len(classes)
    avg_fn_len = round(statistics.mean(fn_lengths), 1) if fn_lengths else 0

    fn_score   = min(fn_count / 5.0, 1.0)
    depth_ok   = 1.0 if max_depth <= 3 else max(0.0, 1.0 - (max_depth - 3) * 0.2)
    fn_len_ok  = 1.0 if 5 <= avg_fn_len <= 60 else 0.5 if avg_fn_len > 0 else 0.0
    modularity = round(fn_score * 0.5 + depth_ok * 0.3 + fn_len_ok * 0.2, 3)

    # ── 2. SECURITY ───────────────────────────────────────────────────────
    sec_issues: list[str] = []

    if re.search(
        r'(?:password|secret|api_?key|token|passwd)\s*=\s*["\'][^"\']{4,}["\']',
        code, re.I
    ):
        sec_issues.append("hardcoded_secret_detected")

    if re.search(r'execute\s*\(\s*f["\']|execute\s*\(.*%\s*[(\[]', code, re.I):
        sec_issues.append("sql_injection_risk")

    bare_excepts = len(re.findall(r'\bexcept\s*:', code))
    if bare_excepts:
        sec_issues.append(f"bare_except_x{bare_excepts}")

    if re.search(r'\beval\s*\(|\bexec\s*\(', code):
        sec_issues.append("eval_or_exec_usage")

    if re.search(r'\bDEBUG\s*=\s*True', code):
        sec_issues.append("debug_true_in_code")

    if re.search(r'["\']https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0)', code):
        sec_issues.append("hardcoded_url")

    # SSRF risk: user-controlled URL passed to requests/httpx without validation
    if re.search(r'requests\.(?:get|post|put)\s*\(\s*(?:request|url|data)', code, re.I):
        sec_issues.append("potential_ssrf")

    security = round(max(0.0, 1.0 - len(sec_issues) * 0.15), 3)

    # ── 3. ARCHITECTURE ───────────────────────────────────────────────────
    arch_signals = {
        "uses_api_router":     bool(re.search(r'\bAPIRouter\b', code)),
        "uses_pydantic_model": bool(re.search(r'\bBaseModel\b', code)),
        "uses_depends":        bool(re.search(r'\bDepends\b', code)),
        "uses_http_exception": bool(re.search(r'\bHTTPException\b', code)),
        "uses_env_config":     bool(re.search(
            r'os\.(?:environ|getenv)|BaseSettings|load_dotenv|settings\.', code
        )),
        "uses_logging":        bool(re.search(r'\blogging\b|\bgetLogger\b', code)),
        "no_hardcoded_urls":   not bool(re.search(
            r'["\']https?://(?:localhost|127\.0\.0\.1)', code
        )),
        "has_type_hints":      bool(re.search(r'def \w+\([^)]*:\s*\w+', code)),
    }
    arch_score = round(sum(arch_signals.values()) / len(arch_signals), 3)

    # ── 4. MAINTAINABILITY ────────────────────────────────────────────────
    comment_lines = sum(1 for l in lines if l.strip().startswith("#"))
    comment_ratio = round(comment_lines / max(len(lines), 1), 3)
    todo_count    = len(re.findall(r'\b(?:TODO|FIXME|HACK|XXX)\b', code, re.I))
    fn_with_docs  = len([f for f in functions if f.get("has_docstring")])
    doc_coverage  = round(fn_with_docs / max(fn_count, 1), 3)

    maintain_score = round(
        min(comment_ratio / 0.10, 1.0) * 0.3
        + doc_coverage * 0.5
        + max(0.0, 1.0 - todo_count * 0.1) * 0.2,
        3,
    )

    # ── 5. ASYNC PATTERNS ─────────────────────────────────────────────────
    async_fn_count  = len(async_fns)
    sync_fn_count   = fn_count - async_fn_count
    async_ratio     = round(async_fn_count / max(fn_count, 1), 3)

    # Detect await usage (good) vs async def without await (bad pattern)
    has_await           = bool(re.search(r'\bawait\b', code))
    async_without_await = async_fn_count > 0 and not has_await

    # Mixing blocking I/O calls inside async functions (risk)
    blocking_in_async = bool(re.search(
        r'\btime\.sleep\b|\brequests\.(?:get|post)\b', code
    )) and async_fn_count > 0

    uses_asyncio    = bool(re.search(r'\basyncio\b', code))
    uses_gather     = bool(re.search(r'asyncio\.gather\b', code))
    uses_run_in_tp  = bool(re.search(r'run_in_threadpool\b', code))

    async_issues: list[str] = []
    if async_without_await:
        async_issues.append("async_fn_missing_await")
    if blocking_in_async:
        async_issues.append("blocking_io_in_async_fn")

    # Score: reward meaningful async usage, penalise anti-patterns
    async_score = round(
        0.4 * int(has_await)
        + 0.2 * int(uses_asyncio or uses_gather)
        + 0.2 * int(uses_run_in_tp)          # properly offloading CPU work
        + 0.2 * max(0.0, 1.0 - len(async_issues) * 0.5),
        3,
    ) if async_fn_count > 0 else None        # None = not an async codebase

    # ── 6. CODE PATTERNS ──────────────────────────────────────────────────
    wildcard_imports   = len(re.findall(r'^\s*from\s+\S+\s+import\s+\*', code, re.M))
    annotated_fn_count = len(annotated_fns)
    type_annot_ratio   = round(annotated_fn_count / max(fn_count, 1), 3)

    # Error handling: try/except blocks (broader than bare except)
    try_blocks         = len(re.findall(r'\btry\s*:', code))
    specific_excepts   = len(re.findall(r'\bexcept\s+\w+', code))  # typed excepts
    eh_ratio           = round(specific_excepts / max(try_blocks, 1), 3)

    # Magic numbers heuristic: numeric literals not in type hints / defaults
    magic_numbers      = len(re.findall(r'(?<![\w.])(?!0\.)[2-9]\d{2,}(?![\w.])', code))

    # Global mutable state
    global_vars        = len(re.findall(r'^(?!\s*#)\s*[A-Z_]{3,}\s*=', code, re.M))

    cp_issues: list[str] = []
    if wildcard_imports:
        cp_issues.append(f"wildcard_import_x{wildcard_imports}")
    if magic_numbers > 5:
        cp_issues.append(f"magic_numbers_x{magic_numbers}")

    cp_score = round(
        0.4 * type_annot_ratio                          # type discipline
        + 0.3 * min(eh_ratio, 1.0)                     # typed error handling
        + 0.2 * max(0.0, 1.0 - len(cp_issues) * 0.3)  # anti-pattern penalty
        + 0.1 * min(1.0, 1.0 - global_vars * 0.05),   # less globals = better
        3,
    )

    # ── Composite (weighted across all active axes) ────────────────────────
    composite_axes = [
        (modularity,    0.20),
        (security,      0.25),
        (arch_score,    0.25),
        (maintain_score, 0.15),
        (cp_score,      0.10),
    ]
    if async_score is not None:
        # Redistribute 5% from architecture to async if codebase uses async
        composite_axes = [
            (modularity,    0.20),
            (security,      0.25),
            (arch_score,    0.20),
            (maintain_score, 0.15),
            (async_score,   0.10),
            (cp_score,      0.10),
        ]

    composite = round(sum(s * w for s, w in composite_axes), 3)

    return {
        "file":          filename,
        "sampled_lines": len(lines),
        "modularity": {
            "score":          modularity,
            "function_count": fn_count,
            "class_count":    cls_count,
            "avg_fn_length":  avg_fn_len,
            "max_nesting":    max_depth,
        },
        "security": {
            "score":  security,
            "issues": sec_issues,
        },
        "architecture": {
            "score":   arch_score,
            "signals": arch_signals,
        },
        "maintainability": {
            "score":         maintain_score,
            "comment_ratio": comment_ratio,
            "todo_count":    todo_count,
            "doc_coverage":  doc_coverage,
        },
        "async_patterns": {
            "score":              async_score,
            "async_fn_count":     async_fn_count,
            "sync_fn_count":      sync_fn_count,
            "async_ratio":        async_ratio,
            "uses_await":         has_await,
            "uses_gather":        uses_gather,
            "uses_run_in_tp":     uses_run_in_tp,
            "issues":             async_issues,
        },
        "code_patterns": {
            "score":              cp_score,
            "type_annot_ratio":   type_annot_ratio,
            "annotated_fns":      annotated_fn_count,
            "error_handling_ratio": eh_ratio,
            "try_blocks":         try_blocks,
            "specific_excepts":   specific_excepts,
            "wildcard_imports":   wildcard_imports,
            "magic_numbers":      magic_numbers,
            "global_constants":   global_vars,
            "issues":             cp_issues,
        },
        "quality_score": composite,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# AST HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_ast(code: str) -> dict:
    """
    Parse code (best-effort — truncated samples may fail at EOF).
    Returns rich metadata including async/annotated function lists.
    """
    try:
        tree = py_ast.parse(code)
    except SyntaxError:
        return {
            "functions": [], "classes": [], "max_depth": 0, "fn_lengths": [],
            "async_functions": [], "annotated_functions": [],
        }

    functions:          list[dict] = []
    async_functions:    list[dict] = []
    annotated_functions: list[dict] = []

    for node in py_ast.walk(tree):
        if not isinstance(node, (py_ast.FunctionDef, py_ast.AsyncFunctionDef)):
            continue

        body_lines = (
            node.end_lineno - node.lineno
            if hasattr(node, "end_lineno") else 0
        )
        has_docstring = (
            bool(node.body)
            and isinstance(node.body[0], py_ast.Expr)
            and isinstance(node.body[0].value, py_ast.Constant)
            and isinstance(node.body[0].value.value, str)
        )
        # Return-type annotation present?
        has_return_annotation = node.returns is not None
        # Any arg with an annotation?
        has_arg_annotations   = any(
            a.annotation is not None for a in node.args.args
        )
        is_annotated = has_return_annotation or has_arg_annotations

        record = {
            "name":          node.name,
            "line":          node.lineno,
            "length_lines":  body_lines,
            "has_docstring": has_docstring,
            "is_async":      isinstance(node, py_ast.AsyncFunctionDef),
            "is_annotated":  is_annotated,
        }
        functions.append(record)
        if record["is_async"]:
            async_functions.append(record)
        if is_annotated:
            annotated_functions.append(record)

    classes = [
        {"name": node.name, "line": node.lineno}
        for node in py_ast.walk(tree)
        if isinstance(node, py_ast.ClassDef)
    ]

    all_depths = [
        _loop_depth(n) for n in py_ast.walk(tree)
        if isinstance(n, (py_ast.FunctionDef, py_ast.AsyncFunctionDef))
    ]
    max_depth  = max(all_depths, default=0)
    fn_lengths = [f["length_lines"] for f in functions if f["length_lines"] > 0]

    return {
        "functions":           functions,
        "async_functions":     async_functions,
        "annotated_functions": annotated_functions,
        "classes":             classes,
        "max_depth":           max_depth,
        "fn_lengths":          fn_lengths,
    }


def _loop_depth(node, current: int = 0) -> int:
    if isinstance(node, (py_ast.For, py_ast.While, py_ast.If)):
        current += 1
    return max(
        (_loop_depth(child, current) for child in py_ast.iter_child_nodes(node)),
        default=current,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# COMMIT SIGNALS
# ═══════════════════════════════════════════════════════════════════════════════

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
        "count":         len(messages),
        "entropy_score": round(entropy, 2),
        "todo_count":    todo_count,
        "ai_risk_score": round(min(ai_risk, 1.0), 2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def _categorize_skill_level(score: float) -> str:
    if score >= 0.75: return "High"
    if score >= 0.45: return "Mid"
    return "Low"


def _compute_score(user, lang_totals, commits, skill_results) -> float:
    score = 0.0

    age_days = (datetime.datetime.now(datetime.timezone.utc) - user.created_at).days
    score += min(age_days / 730, 1.0) * 0.15
    score += min(len(lang_totals) / 6, 1.0) * 0.10
    score += min(commits.get("count", 0) / 150, 1.0) * 0.15

    verified = sum(1 for v in skill_results.values() if v["verdict"] == "verified")
    total    = max(len(skill_results), 1)
    score   += (verified / total) * 0.40

    # Quality bonus: average composite quality across verified repos
    quality_scores = []
    for v in skill_results.values():
        for repo_ev in v.get("matched_repos", []):
            q = (repo_ev.get("code_quality") or {}).get("quality_score")
            if q is not None:
                quality_scores.append(q)
    if quality_scores:
        avg_quality = statistics.mean(quality_scores)
        score += avg_quality * 0.10   # up to 10% bonus for clean code

    ai_risk = commits.get("ai_risk_score", 0.0)
    score  -= ai_risk * 0.10

    return round(max(0.0, min(score, 1.0)), 4)
