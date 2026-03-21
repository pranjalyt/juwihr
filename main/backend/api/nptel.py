"""
main/backend/api/nptel.py
─────────────────────────────────────────────────────────────────────────────
Router: NPTEL Certificate Verification

This router is kept fully isolated because NPTEL verification is
a complex, self-contained pipeline involving:
  1. PDF → PNG conversion (PyMuPDF)
  2. QR code scanning (pyzbar / OpenCV)
  3. NPTEL portal scraping (httpx + BeautifulSoup)
  4. OCR extraction (Tesseract/cv2)
  5. LLM-assisted field comparison

Endpoint:
  POST /api/verify/nptel
    - Accepts a multipart file upload (PDF or image)
    - Returns verification status and extracted field matches
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from backend.services.nptel.nptel_service import verify_nptel_certificate

router = APIRouter()


@router.post(
    "/verify/nptel",
    summary="Verify an NPTEL certificate via QR + OCR pipeline",
    response_description=(
        "Returns qrUrl, nptelData (from NPTEL portal), and field-level "
        "verification result."
    ),
)
async def verify_nptel(file: UploadFile = File(...)):
    """
    4-step NPTEL verification pipeline:
    1. QR scan → extract official NPTEL URL
    2. Scrape NPTEL portal for the ground-truth certificate data
    3. OCR the uploaded file to extract candidate-visible text
    4. Field-level comparison (LLM-first, regex fallback)
    """
    try:
        image_bytes = await file.read()
        result = await verify_nptel_certificate(
            file_filename=file.filename,
            file_content_type=file.content_type,
            image_bytes=image_bytes,
        )
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"NPTEL verification error: {str(e)}",
        )
