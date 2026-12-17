"""Lazy per-page PDF validation, text extraction, and PNG rendering via PyMuPDF."""

from pathlib import Path
from typing import Optional

import pymupdf
from fastapi import HTTPException

from app.core.config import settings

IMAGE_BASED_TEXT_THRESHOLD = 25


def is_page_image_based(raw_text: Optional[str]) -> bool:
    """Return True when extracted text is too short (< 25 chars), indicating a scan/manga/image page."""
    return len((raw_text or "").strip()) < IMAGE_BASED_TEXT_THRESHOLD


def validate_and_inspect_pdf(data: bytes) -> tuple[int, Optional[str]]:
    """Verify PDF magic header, size limit, and extract page_count + optional title."""
    max_bytes = settings.MAX_PDF_UPLOAD_MB * 1024 * 1024
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"PDF exceeds MAX_PDF_UPLOAD_MB limit ({settings.MAX_PDF_UPLOAD_MB} MB).",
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
    """Extract text for a single 1-indexed page. Returns (text, page_count, is_image_based)."""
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
            return text, page_count, is_page_image_based(text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF page extraction failed: {exc}") from exc


def _is_effectively_grayscale(pix: pymupdf.Pixmap) -> bool:
    """Sample pixels to detect B&W / grayscale pages (like manga) without Pillow."""
    if pix.n < 3:
        return True
    samples = pix.samples
    stride = pix.n
    step = max(1, (len(samples) // stride) // 400) * stride
    for idx in range(0, len(samples) - 2, step):
        r, g, b = samples[idx], samples[idx + 1], samples[idx + 2]
        if max(abs(r - g), abs(g - b), abs(r - b)) > 14:
            return False
    return True


def render_page_jpeg(
    pdf_path: Path,
    page_number: int,
    max_long_side: int = 1024,
    quality: int = 78,
    auto_grayscale: bool = True,
) -> bytes:
    """Render a single 1-indexed PDF page to compressed JPEG (<=1024px long side, grayscale for B&W)."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            page_count = doc.page_count
            if page_number < 1 or page_number > page_count:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_number} out of range (1..{page_count}).",
                )
            page = doc[page_number - 1]
            rect = page.rect
            long_side = max(rect.width, rect.height, 1.0)
            scale = min(2.0, float(max_long_side) / long_side)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            if auto_grayscale and _is_effectively_grayscale(pix):
                pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
            return pix.tobytes("jpeg", jpg_quality=quality)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF page JPEG rendering failed: {exc}") from exc


def render_page_png(pdf_path: Path, page_number: int, dpi: int = 150) -> bytes:
    """Backwards-compatible PNG renderer."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            page_count = doc.page_count
            if page_number < 1 or page_number > page_count:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_number} out of range (1..{page_count}).",
                )
            page = doc[page_number - 1]
            pix = page.get_pixmap(dpi=dpi)
            return pix.tobytes("png")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF page PNG rendering failed: {exc}") from exc
