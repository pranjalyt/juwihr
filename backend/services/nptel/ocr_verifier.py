import pytesseract
import cv2
import numpy as np

def extract_text_from_image(image_bytes: bytes) -> str:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return ""
        
    # Preprocessing to enhance mathematical character extraction
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    
    # Extract text using Tesseract
    text = pytesseract.image_to_string(gray)
    return text.lower()

import httpx
import json
import re
import logging

logger = logging.getLogger("uvicorn.error")

async def llm_field_comparison(official_text: str, uploaded_text: str) -> dict:
    prompt = f"""You are an expert document verifier analyzing for forgery. I will provide you with two completely distinct texts: [OFFICIAL TEXT] and [UPLOADED TEXT].

Your critical task is to independently extract 3 fields (Candidate Name, Course Name, Score/Marks) from each text.
CRITICAL RULE: Do NOT mix the information. Extract the official values ONLY from the [OFFICIAL TEXT]. Extract the uploaded values ONLY from the [UPLOADED TEXT]. 

Set "matches" to true only if ALL fields match exactly. Set to false if there is any manipulation.
List any manipulated field names in "mismatched_fields".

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
      "Name": {{"official": "...", "uploaded": "..."}},
      "Course": {{"official": "...", "uploaded": "..."}},
      "Score": {{"official": "...", "uploaded": "..."}}
  }}
}}"""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "http://localhost:1234/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": "You are a JSON-only bot. Output only valid JSON, no markdown fences, no explanation."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.0,
                    "max_tokens": 300,
                },
                timeout=60.0
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                logger.info(f"LLM raw response: {content[:500]}")
                content = content.replace("```json", "").replace("```", "").strip()
                # Try to extract JSON from response
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
                return json.loads(content)
            else:
                logger.error(f"LLM returned status {resp.status_code}: {resp.text[:200]}")
    except json.JSONDecodeError as e:
        logger.error(f"LLM returned invalid JSON: {e}")
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
    return None


def extract_name_from_official(official_text: str) -> str:
    """Extract candidate name from NPTEL official text using known patterns."""
    # NPTEL PDFs typically have: "... Programming In Java HEMISH JAIN 24.94/25 ..."
    # Best pattern: ALL-CAPS words right before the score (digits/digits)
    match = re.search(r'([A-Z][A-Z]+(?:\s+[A-Z][A-Z]+)+)\s+\d+\.?\d*/\d+', official_text)
    if match:
        return match.group(1).strip()
    
    # Fallback: find sequences of ALL-CAPS words (likely names)
    caps_sequences = re.findall(r'\b([A-Z]{2,}(?:\s+[A-Z]{2,})+)\b', official_text)
    ignore = {"NPTEL", "IIT", "NOC", "SEM", "ONLINE", "CERTIFICATION", "COURSE", "ROLL NO", "TO VERIFY"}
    for seq in caps_sequences:
        words = seq.split()
        if all(w not in ignore for w in words) and len(seq) > 4:
            return seq
    
    return None


async def verify_extracted_data(scraped_data: dict, ocr_text: str) -> dict:
    ocr_text_lower = ocr_text.lower().replace('\n', ' ')
    
    # Attempt to use local LM Studio LLM first if official text is available
    if "official_text" in scraped_data:
        llm_result = await llm_field_comparison(scraped_data["official_text"], ocr_text)
        if llm_result:
            return {
                "verified": llm_result.get("matches", False),
                "details": llm_result.get("extracted_data", {}),
                "mismatched_fields": llm_result.get("mismatched_fields", []),
                "note": "Verified explicitly by Local LLM (LM Studio)"
            }
        
        # Smart mathematical fallback: extract and compare specific fields
        official_text = scraped_data["official_text"]
        raw_text = scraped_data.get("official_text_raw", official_text)
        lines = [l.strip() for l in raw_text.split('\n') if l.strip()]
        results = {}
        mismatched = []
        all_matched = True
        
        # 1. Extract and verify NAME
        official_name = extract_name_from_official(official_text)
        if official_name:
            name_lower = official_name.lower()
            name_words = name_lower.split()
            name_in_ocr = all(w in ocr_text_lower for w in name_words)
            results["Name"] = {
                "official": official_name,
                "found_in_uploaded": name_in_ocr
            }
            if not name_in_ocr:
                all_matched = False
                mismatched.append("Name")
        
        # 2. Extract and verify SCORE
        score_match = re.search(r'(\d+\.?\d*/\d+)', official_text)
        if score_match:
            official_score = score_match.group(1)
            score_in_ocr = official_score in ocr_text_lower or official_score.replace('/', ' ') in ocr_text_lower
            results["Score"] = {
                "official": official_score,
                "found_in_uploaded": score_in_ocr
            }
            if not score_in_ocr:
                all_matched = False
                mismatched.append("Score")
        
        # 3. Extract FULL COURSE NAME using line-based parsing
        # In NPTEL PDFs, the course name is the line right before the ALL-CAPS name
        official_course = None
        if official_name and lines:
            for i, line in enumerate(lines):
                if line == official_name and i > 0:
                    official_course = lines[i - 1]
                    break
        if not official_course:
            # Fallback: find the line after "(XX week course)"
            for i, line in enumerate(lines):
                if re.search(r'\d+\s+week\s+course', line, re.IGNORECASE) and i + 1 < len(lines):
                    official_course = lines[i + 1] if not lines[i].endswith(')') else None
                    # If "(12 week course)" is its own line, course is the next line
                    if official_course and re.match(r'^[A-Z]', official_course):
                        break
                    # If it ends with the course on same line: "(12 week course) Programming In Java"
                    m = re.search(r'course\)\s*(.+)', lines[i])
                    if m:
                        official_course = m.group(1).strip()
                        break
        
        if official_course:
            course_in_ocr = official_course.lower() in ocr_text_lower
            results["Course"] = {
                "official": official_course,
                "found_in_uploaded": course_in_ocr
            }
            if not course_in_ocr:
                all_matched = False
                mismatched.append("Course")
        
        # 4. Extract and verify ISSUING INSTITUTE
        institute = scraped_data.get("institute")
        if institute:
            inst_in_ocr = institute.lower() in ocr_text_lower
            results["Institute"] = {
                "official": institute,
                "found_in_uploaded": inst_in_ocr
            }
            if not inst_in_ocr:
                all_matched = False
                mismatched.append("Institute")
        
        # Overall word overlap for reference
        official_words = [w for w in official_text.lower().split() if len(w) > 2]
        matched_words = [w for w in official_words if w in ocr_text_lower]
        match_pct = len(matched_words) / len(official_words) * 100 if official_words else 0
        
        return {
            "verified": all_matched,
            "details": results,
            "mismatched_fields": mismatched,
            "overall_word_overlap": f"{match_pct:.2f}%",
            "note": "LLM unavailable. Used mathematical field extraction and targeted comparison."
        }
        
    # Legacy fallback logic for old NPTEL versions
    all_matched = True
    results = {}
    
    for key, value in scraped_data.items():
        if key in ["url", "official_pdf_url", "official_text"]:
            continue
            
        if value:
            val_lower = str(value).lower()
            if val_lower in ocr_text_lower:
                results[key] = {"matched": True, "value": value}
            else:
                words = val_lower.split()
                if not words:
                    continue
                matched_words = [w for w in words if w in ocr_text_lower]
                if len(matched_words) >= len(words) * 0.7:
                    results[key] = {"matched": True, "value": value, "note": "partial match"}
                else:
                    results[key] = {"matched": False, "value": value}
                    all_matched = False
                    
    return {
        "verified": all_matched,
        "details": results
    }
