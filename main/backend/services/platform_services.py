import asyncio
import json
import re
import math
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

def _dump_json(model) -> str:
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json(indent=2)
    return model.json(indent=2)

"""
Codeforces Profile Evaluator — Official REST API
Endpoints: user.info, user.rating, user.status
"""

# ── Models ───────────────────────────────────────────────────────────────────

class CFSubmission(BaseModel):
    problem_name: str
    problem_index: str
    tags: List[str]
    verdict: str
    language: str
    date: str
    contest_id: Optional[int] = None

class CFContestResult(BaseModel):
    contest_name: str
    rank: int
    old_rating: int
    new_rating: int
    delta: int
    date: str

class CodeforcesProfile(BaseModel):
    handle: str
    rating: int
    max_rating: int
    rank: str
    max_rank: str
    organization: Optional[str] = None
    contribution: int = 0
    friend_count: int = 0
    registered: str
    recent_submissions: List[CFSubmission]
    recent_contests: List[CFContestResult]
    total_problems_solved: int
    problems_by_tag: dict

# ── API Client ───────────────────────────────────────────────────────────────

API_BASE = "https://codeforces.com/api"

async def _cf_get(endpoint: str, params: dict) -> dict:
    """Make a GET request to the Codeforces API with retries."""
    url = f"{API_BASE}/{endpoint}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        for attempt in range(3):
            try:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()
                if data.get("status") != "OK":
                    comment = data.get("comment", "Unknown error")
                    raise ValueError(f"Codeforces API error: {comment}")
                return data["result"]
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 400:
                    # Usually means handle not found
                    try:
                        err = e.response.json()
                        raise ValueError(f"Codeforces: {err.get('comment', 'User not found')}")
                    except Exception:
                        raise ValueError(f"Codeforces: User not found")
                if attempt < 2:
                    await asyncio.sleep(2 ** (attempt + 1))
                    continue
                raise ValueError(f"Codeforces API error: HTTP {e.response.status_code}")
            except httpx.RequestError as e:
                if attempt < 2:
                    await asyncio.sleep(2 ** (attempt + 1))
                    continue
                raise ValueError(f"Codeforces network error: {e}")
    raise ValueError("Codeforces: all retries exhausted")

# ── Core ─────────────────────────────────────────────────────────────────────

async def fetch_codeforces(handle: str) -> CodeforcesProfile:
    """Fetch a complete Codeforces profile."""
    # Parallel API calls
    info_task = _cf_get("user.info", {"handles": handle})
    status_task = _cf_get("user.status", {"handle": handle, "from": 1, "count": 50})
    rating_task = _cf_get("user.rating", {"handle": handle})

    info_result, status_result, rating_result = await asyncio.gather(
        info_task, status_task, rating_task
    )

    # ── User info ────────────────────────────────────────────────────────
    user = info_result[0]

    # ── Recent submissions ───────────────────────────────────────────────
    recent_submissions = []
    solved_problems = set()
    tag_counter: dict[str, int] = {}

    for sub in status_result:
        problem = sub.get("problem", {})
        verdict = sub.get("verdict", "UNKNOWN")
        p_name = problem.get("name", "Unknown")
        p_index = problem.get("index", "?")
        p_tags = problem.get("tags", [])
        contest_id = sub.get("contestId")

        # Track unique solved problems
        p_key = f"{contest_id}-{p_index}" if contest_id else p_name
        if verdict == "OK":
            solved_problems.add(p_key)
            for tag in p_tags:
                tag_counter[tag] = tag_counter.get(tag, 0) + 1

        recent_submissions.append(CFSubmission(
            problem_name=p_name,
            problem_index=p_index,
            tags=p_tags,
            verdict=verdict,
            language=sub.get("programmingLanguage", "unknown"),
            date=datetime.fromtimestamp(sub.get("creationTimeSeconds", 0)).strftime("%Y-%m-%d %H:%M"),
            contest_id=contest_id,
        ))

    # ── Contest history (last 10) ────────────────────────────────────────
    recent_contests = []
    for c in rating_result[-10:]:
        delta = c["newRating"] - c["oldRating"]
        recent_contests.append(CFContestResult(
            contest_name=c["contestName"],
            rank=c["rank"],
            old_rating=c["oldRating"],
            new_rating=c["newRating"],
            delta=delta,
            date=datetime.fromtimestamp(c["ratingUpdateTimeSeconds"]).strftime("%Y-%m-%d"),
        ))
    recent_contests.reverse()  # most recent first

    return CodeforcesProfile(
        handle=user["handle"],
        rating=user.get("rating", 0),
        max_rating=user.get("maxRating", 0),
        rank=user.get("rank", "unrated"),
        max_rank=user.get("maxRank", "unrated"),
        organization=user.get("organization") or None,
        contribution=user.get("contribution", 0),
        friend_count=user.get("friendOfCount", 0),
        registered=datetime.fromtimestamp(user.get("registrationTimeSeconds", 0)).strftime("%Y-%m-%d"),
        recent_submissions=recent_submissions[:20],  # limit output to 20
        recent_contests=recent_contests,
        total_problems_solved=len(solved_problems),
        problems_by_tag=dict(sorted(tag_counter.items(), key=lambda x: x[1], reverse=True)),
    )

"""
Kaggle Profile Evaluator
Supports two modes:
  1. Authenticated (via ~/.kaggle/kaggle.json) — full API access
  2. Unauthenticated — scrapes public meta tags from profile page

Setup for full API access:
  1. Go to https://www.kaggle.com/settings → API → Create New Token
  2. Save kaggle.json to ~/.kaggle/kaggle.json
  3. chmod 600 ~/.kaggle/kaggle.json
"""

# ── Models ───────────────────────────────────────────────────────────────────

class KaggleCompetition(BaseModel):
    name: str
    description: Optional[str] = None
    rank: Optional[int] = None
    total_teams: Optional[int] = None
    medal: Optional[str] = None
    date: Optional[str] = None

class KaggleMedals(BaseModel):
    gold: int = 0
    silver: int = 0
    bronze: int = 0

class KaggleProfile(BaseModel):
    username: str
    display_name: Optional[str] = None
    bio: Optional[str] = None
    tier: Optional[str] = None  # e.g., "Grandmaster", "Master", "Expert"
    ranking: Optional[int] = None
    total_competitions: Optional[int] = None
    competitions: List[KaggleCompetition] = []
    medals: Optional[KaggleMedals] = None
    datasets_count: Optional[int] = None
    notebooks_count: Optional[int] = None
    api_mode: str = "unauthenticated"

# ── Kaggle Official API (Authenticated) ──────────────────────────────────────

def _has_kaggle_credentials() -> bool:
    """Check if kaggle.json exists."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()

def _get_kaggle_creds() -> tuple:
    """Read Kaggle API credentials."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    with open(kaggle_json) as f:
        creds = json.load(f)
    return creds["username"], creds["key"]

async def _fetch_kaggle_authenticated(handle: str) -> KaggleProfile:
    """Fetch via Kaggle REST API with Basic auth."""
    username, key = _get_kaggle_creds()
    auth = (username, key)
    base = "https://www.kaggle.com/api/v1"
    headers = {"User-Agent": "Kaggle API/2.0"}

    async with httpx.AsyncClient(timeout=15.0) as client:
        # ── User profile ─────────────────────────────────────────────────
        profile_data = {}
        try:
            resp = await client.get(
                f"{base}/users/{handle}",
                auth=auth, headers=headers
            )
            if resp.status_code == 200:
                profile_data = resp.json()
            elif resp.status_code == 404:
                raise ValueError(f"Kaggle user '{handle}' not found.")
        except httpx.RequestError as e:
            raise ValueError(f"Kaggle API error: {e}")

        # ── Competitions ─────────────────────────────────────────────────
        competitions = []
        try:
            resp = await client.get(
                f"{base}/competitions/list",
                auth=auth, headers=headers,
                params={"search": "", "page": 1}
            )
            if resp.status_code == 200:
                comp_list = resp.json()
                for c in comp_list[:20]:
                    competitions.append(KaggleCompetition(
                        name=c.get("title", c.get("ref", "Unknown")),
                        description=c.get("description"),
                        date=c.get("deadline"),
                    ))
        except Exception:
            pass

    display_name = profile_data.get("displayName") or profile_data.get("userName", handle)
    tier = profile_data.get("tier") or profile_data.get("performanceTier")

    return KaggleProfile(
        username=handle,
        display_name=display_name,
        bio=profile_data.get("bio"),
        tier=tier,
        ranking=profile_data.get("ranking"),
        total_competitions=profile_data.get("totalCompetitions") or len(competitions),
        competitions=competitions,
        datasets_count=profile_data.get("totalDatasets"),
        notebooks_count=profile_data.get("totalScripts"),
        api_mode="authenticated",
    )

# ── Unauthenticated scraping ────────────────────────────────────────────────

async def _fetch_kaggle_unauthenticated(handle: str) -> KaggleProfile:
    """Scrape what we can from Kaggle's public profile page (meta tags)."""
    url = f"https://www.kaggle.com/{handle}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml",
    }

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        try:
            resp = await client.get(url, headers=headers)
            if resp.status_code == 404:
                raise ValueError(f"Kaggle user '{handle}' not found.")
            resp.raise_for_status()
        except httpx.RequestError as e:
            raise ValueError(f"Kaggle network error: {e}")

    html = resp.text

    # ── Extract from OpenGraph / meta tags ───────────────────────────────
    display_name = None
    bio = None

    og_title = re.search(r'<meta\s+property="og:title"\s+content="([^"]*)"', html)
    if og_title:
        display_name = og_title.group(1).strip()

    og_desc = re.search(r'<meta\s+(?:property|name)="(?:og:)?description"\s+content="([^"]*)"', html)
    if og_desc:
        bio = og_desc.group(1).strip()

    # ── Try extracting from Kaggle's SSR script state ────────────────────
    tier = None
    ranking = None
    competitions_count = None
    medals = None

    # Look for embedded JSON state
    state_match = re.search(r'window\.Kaggle\s*=\s*({.*?});\s*</script>', html, re.DOTALL)
    if state_match:
        try:
            state = json.loads(state_match.group(1))
            user_data = state.get("user", {})
            tier = user_data.get("tier") or user_data.get("performanceTier")
            ranking = user_data.get("ranking")
        except (json.JSONDecodeError, KeyError):
            pass

    return KaggleProfile(
        username=handle,
        display_name=display_name,
        bio=bio,
        tier=tier,
        ranking=ranking,
        total_competitions=competitions_count,
        medals=medals,
        api_mode="unauthenticated (limited — set up ~/.kaggle/kaggle.json for full data)",
    )

# ── Public interface ─────────────────────────────────────────────────────────

async def fetch_kaggle(handle: str) -> KaggleProfile:
    """Fetch a Kaggle profile — uses authenticated API if credentials exist."""
    if _has_kaggle_credentials():
        return await _fetch_kaggle_authenticated(handle)
    return await _fetch_kaggle_unauthenticated(handle)

"""
LeetCode Profile Evaluator — GraphQL API
Fetches comprehensive profile data from LeetCode's GraphQL endpoint.
"""

# ── Pydantic Models ──────────────────────────────────────────────────────────

class QuestionPoolCount(BaseModel):
    """Total questions available on LeetCode by difficulty."""
    easy: int
    medium: int
    hard: int
    total: int

class RawStats(BaseModel):
    easy: int
    medium: int
    hard: int
    total: int = 0

class BeatsStats(BaseModel):
    """Percentile ranking — what % of users you beat per difficulty."""
    easy: Optional[float] = None
    medium: Optional[float] = None
    hard: Optional[float] = None

class ScoreBreakdown(BaseModel):
    effective_easies: float
    base_score: float
    hard_ratio: float
    depth_multiplier: float
    final_raw_score: float

class RecentSubmission(BaseModel):
    title: str
    title_slug: str
    date: str
    language: str

class LanguageStat(BaseModel):
    language: str
    problems_solved: int

class ContestInfo(BaseModel):
    rating: float
    global_ranking: int
    total_participants: int
    contests_attended: int
    top_percentage: float

class Badge(BaseModel):
    name: str
    icon: str
    date: str

class ActivitySummary(BaseModel):
    total_active_days: int
    max_streak: int
    current_streak: int
    active_years: List[int]
    dcc_badges: List[Badge]

class ACDSEvaluation(BaseModel):
    username: str
    total_questions_on_leetcode: QuestionPoolCount
    raw_stats: RawStats
    beats_stats: BeatsStats
    scoring_breakdown: ScoreBreakdown
    job_fitness_percent: float
    recent_submissions: List[RecentSubmission]
    languages: List[LanguageStat]
    contest: Optional[ContestInfo] = None
    activity: ActivitySummary

# ── Helpers ──────────────────────────────────────────────────────────────────

def extract_username(profile_input: str) -> str:
    """
    Extracts the LeetCode username from a valid URL or returns the input as-is.
    """
    profile_input = profile_input.strip().rstrip('/')
    match = re.search(r'leetcode\.com/(?:u/)?([^/]+)', profile_input)
    if match:
        return match.group(1)
    return profile_input

def _compute_streaks(calendar_map: dict) -> tuple[int, int, int]:
    """Return (total_active_days, max_streak, current_streak) from submission calendar."""
    if not calendar_map:
        return 0, 0, 0

    total_active_days = sum(1 for v in calendar_map.values() if v > 0)

    sorted_dates = sorted(
        datetime.fromtimestamp(int(ts)).date()
        for ts, count in calendar_map.items()
        if count > 0
    )
    if not sorted_dates:
        return 0, 0, 0

    max_streak = 1
    streak = 1
    for i in range(1, len(sorted_dates)):
        if (sorted_dates[i] - sorted_dates[i - 1]).days == 1:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 1

    # Current streak: count backwards from today
    today = datetime.now().date()
    current_streak = 0
    for d in reversed(sorted_dates):
        expected = today if current_streak == 0 else today.__class__.fromordinal(today.toordinal() - current_streak)
        diff = (expected - d).days
        if diff <= 1:
            current_streak += 1
        else:
            break

    return total_active_days, max_streak, current_streak

# ── Combined GraphQL Query (all Postman-documented endpoints) ────────────────

COMBINED_QUERY = """
query fullProfile($username: String!) {
    allQuestionsCount {
        difficulty
        count
    }
    matchedUser(username: $username) {
        problemsSolvedBeatsStats {
            difficulty
            percentage
        }
        submitStatsGlobal {
            acSubmissionNum {
                difficulty
                count
            }
        }
        languageProblemCount {
            languageName
            problemsSolved
        }
        userCalendar {
            activeYears
            streak
            totalActiveDays
            dccBadges {
                timestamp
                badge {
                    name
                    icon
                }
            }
            submissionCalendar
        }
        profile {
            ranking
        }
    }
    recentAcSubmissionList(username: $username, limit: 20) {
        id
        title
        titleSlug
        timestamp
        lang
    }
    userContestRanking(username: $username) {
        rating
        globalRanking
        totalParticipants
        attendedContestsCount
        topPercentage
    }
}
"""

# ── API Client ───────────────────────────────────────────────────────────────

async def _fetch_graphql(username: str, query: str, variables: dict) -> dict:
    """Send a GraphQL request to LeetCode with retry logic."""
    graphql_url = "https://leetcode.com/graphql"
    headers = {
        "Content-Type": "application/json",
        "Referer": f"https://leetcode.com/{username}/",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    }
    payload = {"query": query, "variables": variables}

    max_retries = 3
    async with httpx.AsyncClient(timeout=15.0) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(graphql_url, json=payload, headers=headers)

                if response.status_code == 429:
                    if attempt < max_retries - 1:
                        wait = 2 ** (attempt + 1)
                        print(f"  Rate limited, retrying in {wait}s...")
                        await asyncio.sleep(wait)
                        continue
                    raise ValueError(f"Rate limited by LeetCode after {max_retries} retries.")

                response.raise_for_status()
                data = response.json()

                if "errors" in data:
                    raise ValueError(f"Failed to fetch stats for '{username}'. User may not exist.")

                return data

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    raise ValueError(f"User '{username}' not found on LeetCode.")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** (attempt + 1))
                    continue
                raise ValueError(f"API error for '{username}': HTTP {e.response.status_code}")
            except httpx.RequestError as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** (attempt + 1))
                    continue
                raise ValueError(f"Network error: {e}")

    raise ValueError("Unexpected: all retries exhausted.")

# ── Core Logic ───────────────────────────────────────────────────────────────

async def fetch_leetcode(profile_input: str) -> ACDSEvaluation:
    """
    Fetches a candidate's full LeetCode profile from the official GraphQL API
    and evaluates their fitness based on the ACDS algorithm.
    """
    username = extract_username(profile_input)

    data = await _fetch_graphql(username, COMBINED_QUERY, {"username": username})
    api = data["data"]

    matched_user = api.get("matchedUser")
    if matched_user is None:
        raise ValueError(f"User '{username}' not found on LeetCode.")

    # ── Total question pool on LeetCode ──────────────────────────────────
    all_q = api.get("allQuestionsCount") or []
    all_q_map = {item["difficulty"]: item["count"] for item in all_q}
    question_pool = QuestionPoolCount(
        easy=all_q_map.get("Easy", 0),
        medium=all_q_map.get("Medium", 0),
        hard=all_q_map.get("Hard", 0),
        total=all_q_map.get("All", 0),
    )

    # ── Problem stats ────────────────────────────────────────────────────
    ac_nums = matched_user["submitStatsGlobal"]["acSubmissionNum"]
    stats_map = {item["difficulty"]: item["count"] for item in ac_nums}
    easy = stats_map.get("Easy", 0)
    medium = stats_map.get("Medium", 0)
    hard = stats_map.get("Hard", 0)
    total = stats_map.get("All", easy + medium + hard)

    # ── Beats / percentile stats ─────────────────────────────────────────
    beats_raw = matched_user.get("problemsSolvedBeatsStats") or []
    beats_map = {item["difficulty"]: item["percentage"] for item in beats_raw}
    beats = BeatsStats(
        easy=round(beats_map["Easy"], 2) if "Easy" in beats_map and beats_map["Easy"] is not None else None,
        medium=round(beats_map["Medium"], 2) if "Medium" in beats_map and beats_map["Medium"] is not None else None,
        hard=round(beats_map["Hard"], 2) if "Hard" in beats_map and beats_map["Hard"] is not None else None,
    )

    # ── Recent submissions ───────────────────────────────────────────────
    recent_raw = api.get("recentAcSubmissionList") or []
    recent_submissions = [
        RecentSubmission(
            title=s["title"],
            title_slug=s["titleSlug"],
            date=datetime.fromtimestamp(int(s["timestamp"])).strftime("%Y-%m-%d %H:%M"),
            language=s.get("lang", "unknown"),
        )
        for s in recent_raw
    ]

    # ── Language breakdown ───────────────────────────────────────────────
    lang_raw = matched_user.get("languageProblemCount") or []
    languages = sorted(
        [LanguageStat(language=l["languageName"], problems_solved=l["problemsSolved"])
         for l in lang_raw if l["problemsSolved"] > 0],
        key=lambda x: x.problems_solved,
        reverse=True,
    )

    # ── Contest info ─────────────────────────────────────────────────────
    contest_raw = api.get("userContestRanking")
    contest = None
    if contest_raw and contest_raw.get("attendedContestsCount", 0) > 0:
        contest = ContestInfo(
            rating=round(contest_raw["rating"], 1),
            global_ranking=contest_raw["globalRanking"],
            total_participants=contest_raw["totalParticipants"],
            contests_attended=contest_raw["attendedContestsCount"],
            top_percentage=round(contest_raw.get("topPercentage", 0), 2),
        )

    # ── Activity / streaks / badges ──────────────────────────────────────
    cal_data = matched_user.get("userCalendar") or {}
    calendar_json = cal_data.get("submissionCalendar", "{}")
    calendar_map = json.loads(calendar_json) if isinstance(calendar_json, str) else {}
    total_active, max_streak, cur_streak = _compute_streaks(calendar_map)

    # DCC badges
    dcc_raw = cal_data.get("dccBadges") or []
    dcc_badges = [
        Badge(
            name=b["badge"]["name"],
            icon=b["badge"]["icon"],
            date=datetime.fromtimestamp(int(b["timestamp"])).strftime("%Y-%m-%d"),
        )
        for b in dcc_raw
        if b.get("badge")
    ]

    active_years = cal_data.get("activeYears") or []

    activity = ActivitySummary(
        total_active_days=cal_data.get("totalActiveDays", total_active),
        max_streak=max_streak,
        current_streak=cur_streak,
        active_years=active_years,
        dcc_badges=dcc_badges,
    )

    # ── ACDS scoring ─────────────────────────────────────────────────────
    effective_easies = min(float(easy), (float(medium) * 1.5) + 20.0)
    base_score = (effective_easies * 1.0) + (medium * 3.0) + (hard * 8.0)
    hard_ratio = hard / (medium + 1.0)
    depth_multiplier = min(1.0 + (hard_ratio * 2.0), 1.5)
    final_raw_score = base_score * depth_multiplier
    fitness_percent = min((final_raw_score / 800.0) * 100.0, 100.0)

    return ACDSEvaluation(
        username=username,
        total_questions_on_leetcode=question_pool,
        raw_stats=RawStats(easy=easy, medium=medium, hard=hard, total=total),
        beats_stats=beats,
        scoring_breakdown=ScoreBreakdown(
            effective_easies=round(effective_easies, 2),
            base_score=round(base_score, 2),
            hard_ratio=round(hard_ratio, 4),
            depth_multiplier=round(depth_multiplier, 4),
            final_raw_score=round(final_raw_score, 2),
        ),
        job_fitness_percent=round(fitness_percent, 2),
        recent_submissions=recent_submissions,
        languages=languages,
        contest=contest,
        activity=activity,
    )

# Keep backward compatibility
evaluate_candidate = fetch_leetcode

"""
GeeksforGeeks Profile Evaluator — HTML Scraping
Scrapes: geeksforgeeks.org/user/{handle}/
GFG is a React SPA, so static HTML may have limited data.
Falls back to the unofficial GFG Stats API.
"""

# ── Models ───────────────────────────────────────────────────────────────────

class GFGProfile(BaseModel):
    handle: str
    name: Optional[str] = None
    institution: Optional[str] = None
    coding_score: Optional[int] = None
    total_problems_solved: Optional[int] = None
    problems_by_difficulty: Dict[str, int] = {}
    monthly_score: Optional[int] = None
    current_streak: Optional[int] = None
    max_streak: Optional[int] = None

# ── API / Scraper ────────────────────────────────────────────────────────────

GFG_API_URLS = [
    "https://geeks-for-geeks-stats-api.vercel.app/?userName={handle}&raw=y",
    "https://gfg-api-fefa.onrender.com/{handle}",
]

async def _try_gfg_api(client: httpx.AsyncClient, handle: str) -> Optional[dict]:
    """Try unofficial GFG APIs to get stats."""
    for url_template in GFG_API_URLS:
        url = url_template.format(handle=handle)
        try:
            resp = await client.get(url, timeout=10.0)
            if resp.status_code == 200:
                data = resp.json()
                if data and not data.get("error"):
                    return data
        except Exception:
            continue
    return None

async def _scrape_gfg_html(client: httpx.AsyncClient, handle: str) -> dict:
    """Scrape GFG profile page for SSR-rendered data."""
    url = f"https://www.geeksforgeeks.org/user/{handle}/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml",
    }
    data = {}

    try:
        resp = await client.get(url, headers=headers, follow_redirects=True)
        if resp.status_code == 404:
            raise ValueError(f"GFG user '{handle}' not found.")
        resp.raise_for_status()
    except httpx.RequestError as e:
        raise ValueError(f"GFG network error: {e}")

    soup = BeautifulSoup(resp.text, "lxml")

    # ── Name from title ──────────────────────────────────────────────────
    title = soup.find("title")
    if title:
        title_text = title.get_text(strip=True)
        # Format: "Name - Institution | GeeksforGeeks Profile"
        name_match = re.match(r'^(.+?)\s*[-|]', title_text)
        if name_match:
            data["name"] = name_match.group(1).strip()

    # ── Try extracting from NEXT_DATA (like GeeksForGeeksAPI) ────────────
    script_tag = soup.find("script", id="__NEXT_DATA__", type="application/json")
    if script_tag and script_tag.string:
        try:
            user_data = json.loads(script_tag.string)
            user_info = user_data.get("props", {}).get("pageProps", {}).get("userInfo", {})
            user_submissions = user_data.get("props", {}).get("pageProps", {}).get("userSubmissionsInfo", {})

            if user_info:
                data["name"] = user_info.get("name", data.get("name"))
                data["institution"] = user_info.get("institute_name")
                data["coding_score"] = user_info.get("score", 0)
                data["monthly_score"] = user_info.get("monthly_score", 0)
                data["total_problems_solved"] = user_info.get("total_problems_solved", 0)
                
                streak_str = user_info.get("pod_solved_longest_streak", "0")
                data["current_streak"] = int(streak_str) if str(streak_str).isdigit() else 0
                
                max_streak_str = user_info.get("pod_solved_global_longest_streak", "0")
                data["max_streak"] = int(max_streak_str) if str(max_streak_str).isdigit() else 0

            if user_submissions:
                diff_counts = {}
                for diff, problems in user_submissions.items():
                    if isinstance(problems, dict):
                        diff_counts[diff.capitalize()] = len(problems)
                data["problems_by_difficulty"] = diff_counts
                
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    # ── Fallback extracting from other basic scripts ─────────────────────
    if "total_problems_solved" not in data:
        for script in soup.find_all("script"):
            text = script.string or ""
            # Look for JSON data in Next.js chunks
            if "totalProblemsSolved" in text or "codingScore" in text:
                # Try to extract numbers
                solved_match = re.search(r'"totalProblemsSolved"\s*:\s*(\d+)', text)
                if solved_match:
                    data["total_problems_solved"] = int(solved_match.group(1))

                score_match = re.search(r'"codingScore"\s*:\s*(\d+)', text)
                if score_match:
                    data["coding_score"] = int(score_match.group(1))

                # Problems by difficulty
                for diff in ["School", "Basic", "Easy", "Medium", "Hard"]:
                    diff_match = re.search(rf'"{diff}"\s*:\s*(\d+)', text, re.I)
                    if diff_match:
                        if "problems_by_difficulty" not in data:
                            data["problems_by_difficulty"] = {}
                        data["problems_by_difficulty"][diff] = int(diff_match.group(1))

    # ── Streaks from HTML ────────────────────────────────────────────────
    for el in soup.find_all(string=re.compile(r'streak', re.I)):
        parent = el.parent
        if parent:
            num_match = re.search(r'(\d+)', parent.get_text())
            if num_match:
                num = int(num_match.group(1))
                text = parent.get_text(strip=True).lower()
                if "current" in text:
                    data["current_streak"] = num
                elif "max" in text or "longest" in text:
                    data["max_streak"] = num

    return data

async def fetch_gfg(handle: str) -> GFGProfile:
    """Fetch a GeeksforGeeks profile using API + scraping fallback."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        # Try unofficial APIs first
        api_data = await _try_gfg_api(client, handle)

        if api_data:
            # Parse API response (varies by API)
            total_solved = (
                api_data.get("totalProblemsSolved")
                or api_data.get("total_problems_solved")
                or api_data.get("totalSolved")
            )
            coding_score = api_data.get("codingScore") or api_data.get("coding_score")
            name = api_data.get("name") or api_data.get("userName")

            problems_by_diff = {}
            for diff in ["School", "Basic", "Easy", "Medium", "Hard"]:
                val = api_data.get(diff) or api_data.get(diff.lower())
                if val is not None:
                    try:
                        problems_by_diff[diff] = int(val)
                    except (ValueError, TypeError):
                        pass

            return GFGProfile(
                handle=handle,
                name=name,
                institution=api_data.get("institution") or api_data.get("college"),
                coding_score=int(coding_score) if coding_score else None,
                total_problems_solved=int(total_solved) if total_solved else None,
                problems_by_difficulty=problems_by_diff,
                monthly_score=api_data.get("monthlyScore"),
                current_streak=api_data.get("currentStreak"),
                max_streak=api_data.get("maxStreak"),
            )

        # Fallback: scrape HTML
        scraped = await _scrape_gfg_html(client, handle)

        return GFGProfile(
            handle=handle,
            name=scraped.get("name"),
            coding_score=scraped.get("coding_score"),
            total_problems_solved=scraped.get("total_problems_solved"),
            problems_by_difficulty=scraped.get("problems_by_difficulty", {}),
            current_streak=scraped.get("current_streak"),
            max_streak=scraped.get("max_streak"),
        )

"""
HackerRank Profile Evaluator — HTML Scraping
Scrapes: hackerrank.com/profile/{handle}
"""

# ── Models ───────────────────────────────────────────────────────────────────

class HRBadge(BaseModel):
    name: str
    stars: Optional[int] = None

class HackerRankProfile(BaseModel):
    handle: str
    name: Optional[str] = None
    badges: List[HRBadge]
    certificates: List[str]
    scores_by_domain: Dict[str, float]

# ── Scraper ──────────────────────────────────────────────────────────────────

async def fetch_hackerrank(handle: str) -> HackerRankProfile:
    """Scrape a HackerRank user profile using their REST API."""
    profile_url = f"https://www.hackerrank.com/rest/contests/master/hackers/{handle}/profile"
    badges_url = f"https://www.hackerrank.com/rest/hackers/{handle}/badges"
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "application/json",
    }

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        try:
            profile_resp = await client.get(profile_url, headers=headers)
            if profile_resp.status_code == 404 or "Not Found" in profile_resp.text:
                raise ValueError(f"HackerRank user '{handle}' not found.")
            profile_resp.raise_for_status()
            
            badges_resp = await client.get(badges_url, headers=headers)
        except httpx.RequestError as e:
            raise ValueError(f"HackerRank network error: {e}")

    try:
        profile_data = profile_resp.json().get("model", {})
    except json.JSONDecodeError:
        profile_data = {}

    try:
        badges_data = badges_resp.json().get("models", [])
    except json.JSONDecodeError:
        badges_data = []

    name = profile_data.get("name") or profile_data.get("personal_first_name", "")
    if profile_data.get("personal_last_name"):
        name += " " + profile_data.get("personal_last_name")
    name = name.strip() or None

    badges: List[HRBadge] = []
    scores_by_domain: Dict[str, float] = {}
    certificates: List[str] = []

    for b in badges_data:
        bname = b.get("badge_name")
        stars = b.get("stars", 0)
        score = b.get("current_points", 0)
        
        if bname:
            badges.append(HRBadge(name=bname, stars=stars))
            scores_by_domain[bname] = float(score)

    return HackerRankProfile(
        handle=handle,
        name=name,
        badges=badges,
        certificates=certificates, # Note: Certificates may require separate endpoint
        scores_by_domain=scores_by_domain,
    )

"""
CodeChef Profile Evaluator — HTML Scraping
Scrapes: codechef.com/users/{handle}
"""

# ── Models ───────────────────────────────────────────────────────────────────

class CodeChefProfile(BaseModel):
    handle: str
    country: Optional[str] = None
    rating: Optional[int] = None
    stars: Optional[str] = None
    global_rank: Optional[int] = None
    country_rank: Optional[int] = None
    total_problems_solved: Optional[int] = None
    highest_rating: Optional[int] = None

# ── Scraper ──────────────────────────────────────────────────────────────────

async def fetch_codechef(handle: str) -> CodeChefProfile:
    """Scrape a CodeChef user profile."""
    url = f"https://www.codechef.com/users/{handle}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml",
    }

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        for attempt in range(3):
            try:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 404:
                    raise ValueError(f"CodeChef user '{handle}' not found.")
                resp.raise_for_status()
                break
            except httpx.RequestError as e:
                if attempt < 2:
                    await asyncio.sleep(2 ** (attempt + 1))
                    continue
                raise ValueError(f"CodeChef network error: {e}")

    soup = BeautifulSoup(resp.text, "lxml")

    # Check if profile exists
    if "not a valid CodeChef" in resp.text or resp.status_code == 404:
        raise ValueError(f"CodeChef user '{handle}' not found.")

    # ── Rating ───────────────────────────────────────────────────────────
    rating = None
    rating_el = soup.select_one(".rating-number")
    if rating_el:
        try:
            rating = int(rating_el.get_text(strip=True))
        except ValueError:
            pass

    # ── Stars ────────────────────────────────────────────────────────────
    stars = None
    stars_el = soup.select_one(".rating-star span")
    if stars_el:
        stars = stars_el.get_text(strip=True)
    else:
        # Count star icons
        star_icons = soup.select(".rating-star .star-icon, .rating-star span")
        if star_icons:
            stars = f"{len(star_icons)}★"

    # ── Highest rating ───────────────────────────────────────────────────
    highest_rating = None
    for small in soup.find_all("small"):
        text = small.get_text(strip=True)
        match = re.search(r'Highest Rating\s*(\d+)', text)
        if match:
            highest_rating = int(match.group(1))
            break
    if not highest_rating:
        # Try alternate location
        hl = soup.find(string=re.compile(r'Highest Rating', re.I))
        if hl:
            m = re.search(r'(\d+)', hl.parent.get_text() if hl.parent else "")
            if m:
                highest_rating = int(m.group(1))

    # ── Country ──────────────────────────────────────────────────────────
    country = None
    country_el = soup.select_one(".user-country-name")
    if country_el:
        country = country_el.get_text(strip=True)

    # ── Ranks ────────────────────────────────────────────────────────────
    global_rank = None
    country_rank = None
    for rank_li in soup.select(".rating-ranks li"):
        text = rank_li.get_text(strip=True)
        num_match = re.search(r'(\d+)', text.replace(",", ""))
        if num_match:
            num = int(num_match.group(1))
            if "Global" in text:
                global_rank = num
            elif "Country" in text:
                country_rank = num

    # ── Problems solved ──────────────────────────────────────────────────
    total_solved = None
    problems_section = soup.find("h5", string=re.compile(r"Total Problems Solved", re.I))
    if problems_section:
        m = re.search(r'(\d+)', problems_section.get_text())
        if m:
            total_solved = int(m.group(1))
    if total_solved is None:
        # Try alternate: count from section header
        for h3 in soup.find_all(["h3", "h5"]):
            if "problem" in h3.get_text(strip=True).lower() and "solved" in h3.get_text(strip=True).lower():
                m = re.search(r'(\d+)', h3.get_text())
                if m:
                    total_solved = int(m.group(1))
                    break

    return CodeChefProfile(
        handle=handle,
        country=country,
        rating=rating,
        stars=stars,
        global_rank=global_rank,
        country_rank=country_rank,
        total_problems_solved=total_solved,
        highest_rating=highest_rating,
    )
