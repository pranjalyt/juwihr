import fitz
import asyncio
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool

# Import the local modules you just provided
from backend.services.nptel.qr_scanner import scan_qr_mathematical
from backend.services.nptel.nptel_scraper import fetch_nptel_data
from backend.services.nptel.ocr_verifier import extract_text_from_image, verify_extracted_data

async def verify_nptel_certificate(file_filename: str, file_content_type: str, image_bytes: bytes) -> dict:
    """
    Orchestrates the 4-step NPTEL verification process.
    Handles heavy OpenCV/Tesseract tasks via threadpool.
    """
    try:
        # --- PRE-PROCESSING (PDF to PNG) ---
        is_pdf = file_filename.lower().endswith(".pdf") or file_content_type == "application/pdf"
        if not is_pdf and image_bytes.startswith(b"%PDF"):
            is_pdf = True
            
        if is_pdf:
            # fitz (PyMuPDF) is synchronous and CPU-bound, wrap in threadpool
            def parse_pdf(b: bytes):
                doc = fitz.open(stream=b, filetype="pdf")
                if len(doc) == 0:
                    raise ValueError("Uploaded PDF is empty")
                page = doc.load_page(0)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                return pix.tobytes("png")
                
            try:
                image_bytes = await run_in_threadpool(parse_pdf, image_bytes)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {str(e)}")

        # --- STEP 1: QR Scanning (CPU Bound -> Threadpool) ---
        qr_data = await run_in_threadpool(scan_qr_mathematical, image_bytes)
        
        if not qr_data:
            raise HTTPException(status_code=400, detail="No QR code found in the image. Please upload a clearer scan.")
            
        if "nptel.ac.in" not in qr_data:
            raise HTTPException(status_code=400, detail=f"Invalid Certificate: QR code does not point to NPTEL. Found: {qr_data}")

        # --- STEP 2: Scrape NPTEL Server (Natively Async) ---
        scraped_data = await fetch_nptel_data(qr_data)
        
        if "error" in scraped_data:
            raise HTTPException(status_code=502, detail=scraped_data["error"])

        # --- STEP 3: OCR Extraction (CPU Bound -> Threadpool) ---
        ocr_text = await run_in_threadpool(extract_text_from_image, image_bytes)

        # --- STEP 4: Mathematical Verification (Natively Async) ---
        verification_result = await verify_extracted_data(scraped_data, ocr_text)

        return {
            "status": "success",
            "qrUrl": qr_data,
            "nptelData": scraped_data,
            "verification": verification_result,
            "rawOcrContext": "Extracted properly using image_to_string mapping"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error during verification: {str(e)}")