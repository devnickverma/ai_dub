"""Lazy per-page PDF validation and text extraction via PyMuPDF."""

from pathlib import Path
from typing import Optional

import pymupdf
from fastapi import HTTPException

from app.core.config import settings

SCANNED_PAGE_FALLBACK = (
    "[No selectable text found on this page. It may be a scanned image or diagram. "
    "You can write or paste narration text here manually.]"
)


def validate_and_inspect_pdf(data: bytes) -> tuple[int, Optional[str]]:
    """Verify PDF magic header, size limit, and extract page_count + optional title."""
    max_bytes = settings.MAX_PDF_UPLOAD_MB * 1024 * 1024
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"PDF exceeds maximum allowed size of {settings.MAX_PDF_UPLOAD_MB} MB.",
        )
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid file: expected a valid %PDF- document.")

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            page_count = doc.page_count
            if page_count < 1:
                raise HTTPException(status_code=400, detail="PDF has zero pages.")
            meta_title = (doc.metadata or {}).get("title") or None
            if meta_title:
                meta_title = meta_title.strip() or None
            return page_count, meta_title
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse PDF document: {exc}") from exc


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return total page count of a stored PDF."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            return doc.page_count
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read stored PDF: {exc}") from exc


def extract_page_text(pdf_path: Path, page_number: int) -> tuple[str, int, bool]:
    """Extract text for a single 1-indexed page. Returns (text, page_count, is_scanned_empty)."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            page_count = doc.page_count
            if page_number < 1 or page_number > page_count:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_number} out of range (1..{page_count}).",
                )
            page = doc[page_number - 1]
            text = (page.get_text("text") or "").strip()
            if not text:
                return SCANNED_PAGE_FALLBACK, page_count, True
            return text, page_count, False
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF page extraction failed: {exc}") from exc
