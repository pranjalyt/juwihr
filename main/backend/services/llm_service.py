"""
main/backend/services/llm_service.py
─────────────────────────────────────────────────────────────────────────────
Thin async wrapper around any OpenAI-compatible LLM endpoint.

Config is pulled from settings (main/.env):
  LLM_BASE_URL  — e.g. "http://127.0.0.1:1234/v1"  (LM Studio default)
  LLM_API_KEY   — "local" for LM Studio; your key for OpenAI/cloud
  LLM_MODEL     — model id string  e.g. "qwen3-2b"

Usage:
    from backend.services.llm_service import llm_call
    result = await llm_call(system="...", user_msg="...", expect_json=True)
"""

import json
from openai import AsyncOpenAI
from backend.core.config import settings

# ── Client (initialised once at import time from env-backed settings) ─────────
_client = AsyncOpenAI(
    base_url=settings.LLM_BASE_URL,
    api_key=settings.LLM_API_KEY,
)


async def llm_call(
    system: str,
    user_msg: str,
    expect_json: bool = False,
) -> str | dict:
    """
    Make a single chat-completion call.

    Args:
        system:      System-role prompt.
        user_msg:    User-role message.
        expect_json: If True, strips markdown fences and parses the
                     response as JSON. Returns a dict or an error dict.

    Returns:
        str  — When expect_json is False (raw LLM output, stripped).
        dict — When expect_json is True (parsed JSON or error dict).
    """
    resp = await _client.chat.completions.create(
        model=settings.LLM_MODEL,
        max_tokens=1000,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user_msg},
        ],
    )

    raw = resp.choices[0].message.content or ""

    if not expect_json:
        return raw.strip()

    # Strip markdown code fences if the model wraps its JSON
    clean = raw.strip()
    for fence in ["```json", "```"]:
        if clean.startswith(fence):
            clean = clean[len(fence):]
        if clean.endswith("```"):
            clean = clean[:-3]

    try:
        return json.loads(clean.strip())
    except json.JSONDecodeError:
        return {"error": "json_parse_failed", "raw": raw[:300]}
