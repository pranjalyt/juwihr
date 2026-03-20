from openai import AsyncOpenAI
import json

client = AsyncOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="local",
)

MODEL = "qwen3.5-2b"  # replace with exact id from curl above

async def llm_call(system: str, user_msg: str, expect_json: bool = False) -> str | dict:
    resp = await client.chat.completions.create(
        model=MODEL,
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