"""
main/backend/services/nptel/nptel_service.py
─────────────────────────────────────────────────────────────────────────────
NPTEL Certificate Verification Orchestrator.

4-step pipeline:
  1. PDF → PNG (PyMuPDF / fitz)        — CPU bound → threadpool
  2. QR code scan                       — CPU bound → threadpool
  3. NPTEL portal scrape                — async (httpx)
  4. OCR text extraction                — CPU bound → threadpool
  5. Field-level verification           — async (LLM or regex fallback)

Called by backend/api/nptel.py router.
"""

import fitz  # PyMuPDF
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool

from backend.services.nptel.qr_scanner import scan_qr_mathematical
from backend.services.nptel.nptel_scraper import fetch_nptel_data
from backend.services.nptel.ocr_verifier import extract_text_from_image, verify_extracted_data


async def verify_nptel_certificate(
    file_filename: str,
    file_content_type: str,
    image_bytes: bytes,
) -> dict:
    """
    Orchestrates the full NPTEL verification pipeline.

    Args:
        file_filename:    Original filename of the upload.
        file_content_type: MIME type of the upload.
        image_bytes:      Raw file content as bytes.

    Returns:
        dict with keys: status, qrUrl, nptelData, verification, rawOcrContext
    """
    try:
        # ── Pre-processing: PDF → PNG ──────────────────────────────────────
        is_pdf = (
            file_filename.lower().endswith(".pdf")
            or file_content_type == "application/pdf"
            or image_bytes.startswith(b"%PDF")
        )

        if is_pdf:
            def parse_pdf(b: bytes) -> bytes:
                doc = fitz.open(stream=b, filetype="pdf")
                if len(doc) == 0:
                    raise ValueError("Uploaded PDF is empty.")
                page = doc.load_page(0)
                pix  = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                return pix.tobytes("png")

            try:
                image_bytes = await run_in_threadpool(parse_pdf, image_bytes)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {e}")

        # ── Step 1: QR scan ────────────────────────────────────────────────
        qr_data = await run_in_threadpool(scan_qr_mathematical, image_bytes)

        if not qr_data:
            raise HTTPException(
                status_code=400,
                detail="No QR code found. Please upload a clearer scan.",
            )
        if "nptel.ac.in" not in qr_data:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid certificate: QR does not point to NPTEL. Found: {qr_data}",
            )

        # ── Step 2: Scrape NPTEL portal ────────────────────────────────────
        scraped_data = await fetch_nptel_data(qr_data)
        if "error" in scraped_data:
            raise HTTPException(status_code=502, detail=scraped_data["error"])

        # ── Step 3: OCR extraction ─────────────────────────────────────────
        ocr_text = await run_in_threadpool(extract_text_from_image, image_bytes)

        # ── Step 4: Field-level verification ──────────────────────────────
        verification = await verify_extracted_data(scraped_data, ocr_text)

        return {
            "status":         "success",
            "qrUrl":          qr_data,
            "nptelData":      scraped_data,
            "verification":   verification,
            "rawOcrContext":  "Extracted using Tesseract OCR with OpenCV pre-processing.",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal error during NPTEL verification: {e}",
        )
