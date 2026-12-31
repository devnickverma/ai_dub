"""Lazy per-page PDF validation, text extraction, and PNG rendering via PyMuPDF."""

import gc
from pathlib import Path
from typing import Any, Optional

import pymupdf
from fastapi import HTTPException

from app.core.config import settings
from app.core.database import sanitize_db_text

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
                meta_title = sanitize_db_text(meta_title).strip() or None
            return page_count, meta_title
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse PDF document: {exc}") from exc


def validate_and_inspect_pdf_file(pdf_path: Path) -> tuple[int, Optional[str]]:
    """Verify PDF magic header and extract page_count + optional title from disk."""
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    with pdf_path.open("rb") as fh:
        head = fh.read(1024)
    if not head.lstrip().startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid file: expected a valid %PDF- document.")

    try:
        with pymupdf.open(str(pdf_path)) as doc:
            page_count = doc.page_count
            if page_count < 1:
                raise HTTPException(status_code=400, detail="PDF has zero pages.")
            meta_title = (doc.metadata or {}).get("title") or None
            if meta_title:
                meta_title = sanitize_db_text(meta_title).strip() or None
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
            text = sanitize_db_text(page.get_text("text") or "").strip()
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
    max_long_side: int = 1152,
    quality: int = 80,
    auto_grayscale: bool = True,
) -> bytes:
    """Render a single 1-indexed PDF page to compressed JPEG (<=1152px long side, grayscale for B&W)."""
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
                gray_pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
                pix = None
                pix = gray_pix
            data = pix.tobytes("jpeg", jpg_quality=quality)
            pix = None
            page = None
            gc.collect()
            return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF page JPEG rendering failed: {exc}") from exc


def get_page_layout_info(pdf_path: Path, page_number: int) -> tuple[float, float, bool]:
    """Return (width, height, is_double_spread) respecting PDF rotation."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            if page_number < 1 or page_number > doc.page_count:
                return 0.0, 0.0, False
            rect = doc[page_number - 1].rect
            w, h = float(rect.width), float(rect.height)
            return w, h, (w > h * 1.25)
    except Exception:
        return 0.0, 0.0, False


def sample_pdf_pages_for_profile(
    pdf_path: Path,
    start_page: int,
    end_page: int,
    max_samples: int = 5,
) -> list[dict[str, Any]]:
    """Sample up to 4-5 representative pages across [start_page..end_page] (plus page 1 if needed)."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            total = doc.page_count
            s = max(1, min(total, start_page))
            e = max(s, min(total, end_page))
            span = e - s + 1
            if span <= max_samples:
                chosen = list(range(s, e + 1))
            else:
                idxs = [
                    s,
                    s + max(1, span // 4),
                    s + max(2, span // 2),
                    e - max(1, span // 5),
                    e,
                ]
                chosen = sorted(set(min(e, max(s, p)) for p in idxs))[:max_samples]
            if s > 1 and 1 not in chosen and len(chosen) < max_samples:
                chosen = [1] + chosen

            samples: list[dict[str, Any]] = []
            for pno in chosen:
                page = doc[pno - 1]
                raw = sanitize_db_text(page.get_text("text") or "").strip()
                rect = page.rect
                long_side = max(rect.width, rect.height, 1.0)
                scale = min(1.5, 640.0 / long_side)
                thumb_jpeg: Optional[bytes] = None
                if len(raw) < 200 or pno in (chosen[0], chosen[len(chosen) // 2]):
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                    if _is_effectively_grayscale(pix):
                        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
                    thumb_jpeg = pix.tobytes("jpeg", jpg_quality=72)
                samples.append(
                    {
                        "page_number": pno,
                        "raw_text": raw[:800],
                        "raw_len": len(raw),
                        "thumb_jpeg": thumb_jpeg,
                        "width": float(rect.width),
                        "height": float(rect.height),
                    }
                )
            return samples
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF sampling failed: {exc}") from exc


def render_page_png(pdf_path: Path, page_number: int, dpi: int = 150, max_long_side: int = 1920) -> bytes:
    """Lossless single-page PNG renderer capped at max_long_side for crisp FFmpeg text encoding."""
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
            scale = min(max(1.0, float(dpi) / 72.0), float(max_long_side) / long_side)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            data = pix.tobytes("png")
            pix = None
            page = None
            gc.collect()
            return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF page PNG rendering failed: {exc}") from exc
