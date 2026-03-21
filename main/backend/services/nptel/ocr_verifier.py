"""
main/backend/services/nptel/ocr_verifier.py
─────────────────────────────────────────────────────────────────────────────
OCR + LLM field-level document verifier for NPTEL certificates.

Steps:
  1. extract_text_from_image() — Tesseract OCR with OpenCV pre-processing
  2. verify_extracted_data()  — LLM comparison (primary) or regex (fallback)

The LLM endpoint is sourced from settings (LLM_BASE_URL / LLM_API_KEY),
eliminating the hardcoded localhost URL from the original code.
"""

import re
import json
import logging

import cv2
import numpy as np
import httpx
import pytesseract

from backend.core.config import settings

logger = logging.getLogger("uvicorn.error")


# ── Step 1: OCR extraction ────────────────────────────────────────────────────

def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Converts raw image bytes to a lowercase OCR text string.
    Uses greyscale + binary threshold to enhance character extraction.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return ""

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Threshold for mathematical character isolation
    _, _thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

    text = pytesseract.image_to_string(gray)
    return text.lower()


# ── LLM helper ────────────────────────────────────────────────────────────────

async def _llm_field_comparison(official_text: str, uploaded_text: str) -> dict | None:
    """
    Uses the configured LLM (via settings.LLM_BASE_URL) to compare
    official certificate text with OCR-extracted uploaded text.

    Returns a parsed dict or None on failure.
    """
    prompt = f"""You are an expert document verifier analyzing for forgery.

I will provide two completely distinct texts: [OFFICIAL TEXT] and [UPLOADED TEXT].

Critical task: Independently extract 3 fields (Candidate Name, Course Name, Score/Marks)
from EACH text. Do NOT mix them.
Set "matches" to true only if ALL fields match exactly.
List manipulated fields in "mismatched_fields".

[OFFICIAL TEXT BEGIN]
{official_text}
[OFFICIAL TEXT END]

[UPLOADED TEXT BEGIN]
{uploaded_text}
[UPLOADED TEXT END]

Output STRICTLY in this JSON format and nothing else:
{{
  "matches": false,
  "mismatched_fields": ["Name", "Score"],
  "extracted_data": {{
      "Name":   {{"official": "...", "uploaded": "..."}},
      "Course": {{"official": "...", "uploaded": "..."}},
      "Score":  {{"official": "...", "uploaded": "..."}}
  }}
}}"""

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{settings.LLM_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {settings.LLM_API_KEY}"},
                json={
                    "model": settings.LLM_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a JSON-only bot. Output only valid JSON, no markdown, no explanation.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens":  300,
                },
                timeout=60.0,
            )

        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            logger.info(f"LLM verifier raw response: {content[:300]}")
            # Strip optional markdown fences
            content = content.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            return json.loads(json_match.group() if json_match else content)
        else:
            logger.error(f"LLM verifier HTTP {resp.status_code}: {resp.text[:200]}")

    except json.JSONDecodeError as e:
        logger.error(f"LLM verifier returned invalid JSON: {e}")
    except Exception as e:
        logger.error(f"LLM verifier call failed: {e}")

    return None


# ── Helper: name extraction from NPTEL official text ─────────────────────────

def _extract_name_from_official(official_text: str) -> str | None:
    """
    Heuristic: NPTEL PDFs use the pattern
      "... <Course Name> ALL-CAPS-NAME 24.94/25 ..."
    """
    # Primary: ALL-CAPS block right before the score
    match = re.search(
        r"([A-Z][A-Z]+(?:\s+[A-Z][A-Z]+)+)\s+\d+\.?\d*/\d+", official_text
    )
    if match:
        return match.group(1).strip()

    # Fallback: sequences of ALL-CAPS words
    ignore = {"NPTEL", "IIT", "NOC", "SEM", "ONLINE", "CERTIFICATION", "COURSE", "ROLL", "NO", "TO", "VERIFY"}
    for seq in re.findall(r"\b([A-Z]{2,}(?:\s+[A-Z]{2,})+)\b", official_text):
        words = seq.split()
        if all(w not in ignore for w in words) and len(seq) > 4:
            return seq

    return None


# ── Step 2: Verification ──────────────────────────────────────────────────────

async def verify_extracted_data(scraped_data: dict, ocr_text: str) -> dict:
    """
    Compares the official NPTEL data (scraped from portal) with
    the OCR-extracted candidate-uploaded text.

    Strategy:
      Primary  → LLM field comparison (if official_text is available)
      Fallback → Regex/string matching on Name, Score, Course, Institute
    """
    ocr_lower = ocr_text.lower().replace("\n", " ")

    # ── Primary: LLM field comparison ─────────────────────────────────────
    if "official_text" in scraped_data:
        llm_result = await _llm_field_comparison(scraped_data["official_text"], ocr_text)
        if llm_result:
            return {
                "verified":          llm_result.get("matches", False),
                "details":           llm_result.get("extracted_data", {}),
                "mismatched_fields": llm_result.get("mismatched_fields", []),
                "note":              "Verified by LLM (configured LLM_BASE_URL).",
            }

        # ── Fallback: mathematical / regex field extraction ────────────────
        official_text = scraped_data["official_text"]
        raw_text      = scraped_data.get("official_text_raw", official_text)
        lines         = [l.strip() for l in raw_text.split("\n") if l.strip()]
        results:   dict = {}
        mismatched: list[str] = []
        all_matched = True

        # Name
        official_name = _extract_name_from_official(official_text)
        if official_name:
            name_words   = official_name.lower().split()
            name_in_ocr  = all(w in ocr_lower for w in name_words)
            results["Name"] = {"official": official_name, "found_in_uploaded": name_in_ocr}
            if not name_in_ocr:
                all_matched = False
                mismatched.append("Name")

        # Score
        score_match = re.search(r"(\d+\.?\d*/\d+)", official_text)
        if score_match:
            official_score = score_match.group(1)
            score_in_ocr   = (
                official_score in ocr_lower
                or official_score.replace("/", " ") in ocr_lower
            )
            results["Score"] = {"official": official_score, "found_in_uploaded": score_in_ocr}
            if not score_in_ocr:
                all_matched = False
                mismatched.append("Score")

        # Course (line before the ALL-CAPS name in NPTEL layout)
        official_course = None
        if official_name and lines:
            for i, line in enumerate(lines):
                if line == official_name and i > 0:
                    official_course = lines[i - 1]
                    break
        if not official_course:
            for i, line in enumerate(lines):
                if re.search(r"\d+\s+week\s+course", line, re.I) and i + 1 < len(lines):
                    candidate_line = lines[i + 1]
                    if re.match(r"^[A-Z]", candidate_line):
                        official_course = candidate_line
                    break

        if official_course:
            course_in_ocr = official_course.lower() in ocr_lower
            results["Course"] = {"official": official_course, "found_in_uploaded": course_in_ocr}
            if not course_in_ocr:
                all_matched = False
                mismatched.append("Course")

        # Institute
        institute = scraped_data.get("institute")
        if institute:
            inst_in_ocr = institute.lower() in ocr_lower
            results["Institute"] = {"official": institute, "found_in_uploaded": inst_in_ocr}
            if not inst_in_ocr:
                all_matched = False
                mismatched.append("Institute")

        # Word overlap
        official_words = [w for w in official_text.lower().split() if len(w) > 2]
        matched_words  = [w for w in official_words if w in ocr_lower]
        overlap_pct    = (
            len(matched_words) / len(official_words) * 100 if official_words else 0
        )

        return {
            "verified":            all_matched,
            "details":             results,
            "mismatched_fields":   mismatched,
            "overall_word_overlap": f"{overlap_pct:.2f}%",
            "note": "LLM unavailable. Used regex field extraction as fallback.",
        }

    # ── Legacy fallback (no official_text available) ──────────────────────
    all_matched = True
    results     = {}

    for key, value in scraped_data.items():
        if key in ("url", "official_pdf_url", "official_text", "official_text_raw"):
            continue
        if value:
            val_lower = str(value).lower()
            if val_lower in ocr_lower:
                results[key] = {"matched": True, "value": value}
            else:
                words        = val_lower.split()
                matched_w    = [w for w in words if w in ocr_lower]
                is_partial   = len(matched_w) >= len(words) * 0.7 if words else False
                results[key] = {
                    "matched": is_partial,
                    "value":   value,
                    **({"note": "partial match"} if is_partial else {}),
                }
                if not is_partial:
                    all_matched = False

    return {"verified": all_matched, "details": results}
