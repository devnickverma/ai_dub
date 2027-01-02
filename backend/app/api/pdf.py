"""Split-Screen PDF Narration & Video Pipeline API endpoints."""

import asyncio
import hashlib
import inspect
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import func
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.api.projects import unique_project_title
from app.core.config import settings
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal, get_db, sanitize_db_text, sanitize_db_value
from app.core.security import get_current_user
from app.models.entities import PdfPage, Project, ScriptSegment, UsageLog, User, UserIntegration
from app.schemas.pdf import (
    DocProfileSummaryOut,
    GenerateVideoRequest,
    NarratePageRequest,
    PdfJobStatusOut,
    PdfPageOut,
    PdfPageStatusOut,
    PdfPageSummaryOut,
    PdfProjectDetailOut,
    PdfProjectRenameOut,
    PdfProjectSummaryOut,
    PdfVoicesOut,
    PrepareScriptRequest,
    RegeneratePageRequest,
    RenamePdfProjectRequest,
    ToggleSkipPageRequest,
    UpdateScriptRequest,
    VoiceOptionOut,
)
from app.services import colab_worker_service, deepgram_service, gemini_service, pdf_service, storage_service, subtitle_service, video_service
from app.services.job_queue import JobCancelledError, QueuedJobEntry, estimate_initial_eta, job_queue

router = APIRouter(prefix="/api/pdf", tags=["pdf"])

# In-memory background job state registry keyed by project_id
_PROJECT_JOBS: dict[str, dict[str, Any]] = {}
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _open_bg_session(app_overrides: dict[Any, Any]) -> tuple[Session, Optional[Any]]:
    """Open a SQLAlchemy session for background tasks, honoring FastAPI dependency overrides in tests."""
    override = app_overrides.get(get_db)
    if override is not None:
        gen = override()
        db = next(gen)
        return db, gen
    return SessionLocal(), None


def _close_bg_session(db: Session, gen: Optional[Any]) -> None:
    if gen is not None:
        try:
            next(gen)
        except StopIteration:
            pass
    else:
        db.close()


def _to_profile_summary(profile: Optional[dict[str, Any]]) -> Optional[DocProfileSummaryOut]:
    if not profile:
        return None
    lang = str(profile.get("language_hint", "en")).strip().lower() or "en"
    lang_note = (
        "Non-English detected — narrated in English for Deepgram Flux"
        if lang and not lang.startswith("en")
        else None
    )
    return DocProfileSummaryOut(
        doc_type=str(profile.get("doc_type", "mixed_other")),
        tone=str(profile.get("tone", "warm_clear")),
        reading_order=str(profile.get("reading_order", "ltr")),
        suggested_expressivity=int(profile.get("suggested_expressivity", 0)),
        language_hint=lang,
        source=str(profile.get("source", "auto_ai")),
        language_note=lang_note,
    )


def _get_job_state(project_id: str, page_count: int, user_id: str) -> dict[str, Any]:
    state = _PROJECT_JOBS.get(project_id)
    if state is None:
        final_path = storage_service.get_final_video_path(user_id, project_id, must_exist=False)
        video_ready = final_path.is_file()
        cached_prof = storage_service.load_doc_profile(user_id, project_id)
        state = {
            "state": "completed" if video_ready else "idle",
            "stage": "ready" if video_ready else "idle",
            "current_page": 0,
            "total_pages": page_count,
            "scripts_done": 0,
            "audio_done": 0,
            "clips_done": 0,
            "start_page": 1,
            "end_page": page_count,
            "percent": 100 if video_ready else 0,
            "model_used": None,
            "video_stale": False,
            "video_duration_sec": video_service.probe_media_duration(final_path) if video_ready else None,
            "video_updated_at": datetime.fromtimestamp(final_path.stat().st_mtime, tz=timezone.utc)
            if video_ready
            else None,
            "doc_profile": cached_prof,
            "error": None,
        }
        _PROJECT_JOBS[project_id] = state
    return state


def _encode_page_meta(
    model_used: Optional[str],
    expressivity: int,
    speed: float,
    skipped: bool = False,
    skip_reason: Optional[str] = None,
    dg_breaks_applied: Optional[int] = None,
) -> str:
    return json.dumps(
        {
            "model_used": model_used,
            "expressivity": expressivity,
            "speed": speed,
            "skipped": skipped,
            "skip_reason": skip_reason,
            "dg_breaks_applied": dg_breaks_applied,
        },
        separators=(",", ":"),
    )


def _decode_page_meta(seg: Optional[ScriptSegment]) -> dict[str, Any]:
    default: dict[str, Any] = {
        "model_used": None,
        "expressivity": 0,
        "speed": deepgram_service.DEFAULT_FLUX_SPEED,
        "skipped": False,
        "skip_reason": None,
        "dg_breaks_applied": None,
    }
    if seg is None or not seg.emotion_style:
        return default
    raw = seg.emotion_style.strip()
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            default["model_used"] = data.get("model_used")
            default["expressivity"] = int(data.get("expressivity", 0))
            default["speed"] = float(data.get("speed", deepgram_service.DEFAULT_FLUX_SPEED))
            default["skipped"] = bool(data.get("skipped", False))
            default["skip_reason"] = data.get("skip_reason")
            default["dg_breaks_applied"] = data.get("dg_breaks_applied")
            return default
        except Exception:
            pass
    return default


def parse_skip_pages(skip_pages: Optional[str], start_page: int, end_page: int) -> set[int]:
    """Parse '3, 5, 12-14' into a set of 1-indexed page numbers within [start_page, end_page]."""
    raw = (skip_pages or "").strip()
    if not raw:
        return set()
    selected: set[int] = set()
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not pieces[0].strip().isdigit() or not pieces[1].strip().isdigit():
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid skip_pages token '{part}'. Use comma-separated pages or ranges like '3, 5, 12-14'.",
                )
            lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            if lo < 1 or hi < lo:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid skip_pages range '{part}'.",
                )
            for p in range(lo, hi + 1):
                if start_page <= p <= end_page:
                    selected.add(p)
        else:
            if not part.isdigit():
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid skip_pages token '{part}'. Use comma-separated pages or ranges like '3, 5, 12-14'.",
                )
            p = int(part)
            if p < 1:
                raise HTTPException(status_code=400, detail=f"Invalid page number '{part}' in skip_pages.")
            if start_page <= p <= end_page:
                selected.add(p)
    if len(selected) >= (end_page - start_page + 1):
        raise HTTPException(status_code=400, detail="Cannot skip every page in the selected range.")
    return selected


def _get_user_pdf_project(db: Session, user: User, project_id: str) -> Project:
    proj = (
        db.query(Project)
        .filter(Project.id == project_id, Project.user_id == user.id, Project.type == "pdf_narration")
        .first()
    )
    if proj is None:
        raise HTTPException(status_code=404, detail="PDF project not found.")
    return proj


def _get_user_integration(db: Session, user: User) -> Optional[UserIntegration]:
    return db.query(UserIntegration).filter(UserIntegration.user_id == user.id).first()


def _get_page_meta_segment(db: Session, project_id: str, page_number: int) -> Optional[ScriptSegment]:
    return (
        db.query(ScriptSegment)
        .filter(
            ScriptSegment.project_id == project_id,
            ScriptSegment.page_or_chunk == page_number,
            ScriptSegment.speaker_label == "narrator",
        )
        .first()
    )


def _upsert_page_meta_segment(
    db: Session,
    project_id: str,
    page_number: int,
    emotion_style: Optional[str] = None,
    voice_id: Optional[str] = None,
    last_prompt: Optional[str] = None,
) -> ScriptSegment:
    """Persist per-page metadata in script_segments without altering Neon's 6-table schema."""
    seg = _get_page_meta_segment(db, project_id, page_number)
    if seg is None:
        seg = ScriptSegment(
            project_id=project_id,
            page_or_chunk=page_number,
            speaker_label="narrator",
        )
        db.add(seg)
    if emotion_style is not None:
        seg.emotion_style = sanitize_db_text(emotion_style)
    if voice_id is not None:
        seg.voice_id = sanitize_db_text(voice_id)
    if last_prompt is not None:
        seg.source_text = sanitize_db_text(last_prompt)
    return seg


def _audio_endpoint_url(project_id: str, page_number: int) -> str:
    return f"/api/pdf/projects/{project_id}/pages/{page_number}/audio"


def _to_page_out(
    project_id: str,
    page_count: int,
    page: PdfPage,
    meta: Optional[ScriptSegment],
    cached: bool = False,
    model_used: Optional[str] = None,
    fallback_attempts: Optional[list[dict[str, str]]] = None,
) -> PdfPageOut:
    raw = page.raw_text or ""
    image_based = pdf_service.is_page_image_based(raw)
    meta_info = _decode_page_meta(meta)
    return PdfPageOut(
        project_id=project_id,
        page_number=page.page_number,
        page_count=page_count,
        raw_text=raw,
        has_text=bool(raw.strip()),
        is_image_based=image_based,
        narration_script=page.narration_script,
        emotion_style=meta.emotion_style if meta else None,
        voice_id=meta.voice_id if meta else None,
        audio_url=_audio_endpoint_url(project_id, page.page_number) if page.audio_url else None,
        duration_sec=page.duration_sec,
        status=page.status,
        cached=cached,
        model_used=model_used or meta_info["model_used"],
        fallback_attempts=fallback_attempts or [],
    )


def _get_or_extract_page(
    db: Session,
    user_id: str,
    project_id: str,
    page_number: int,
    commit: bool = True,
) -> tuple[PdfPage, int]:
    pdf_path = storage_service.get_pdf_path(user_id, project_id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)
    if page_number < 1 or page_number > page_count:
        raise HTTPException(status_code=404, detail=f"Page {page_number} out of range (1..{page_count}).")

    page = (
        db.query(PdfPage)
        .filter(PdfPage.project_id == project_id, PdfPage.page_number == page_number)
        .first()
    )
    if page is None or page.raw_text is None:
        raw_text, page_count, _ = pdf_service.extract_page_text(pdf_path, page_number)
        raw_text = sanitize_db_text(raw_text)
        if page is None:
            page = PdfPage(
                project_id=project_id,
                page_number=page_number,
                raw_text=raw_text,
                status="extracted",
            )
            db.add(page)
        else:
            page.raw_text = raw_text
            if page.status == "pending":
                page.status = "extracted"
        if commit:
            db.commit()
            db.refresh(page)
    return page, page_count


def _add_usage_log(db: Session, user_id: str, provider: str, operation: str, units: float, status: str) -> None:
    db.add(
        UsageLog(
            user_id=user_id,
            provider=provider,
            operation=operation,
            chars_or_seconds=float(units),
            status=status,
        )
    )


def _build_status_out(db: Session, user: User, project: Project, page_count: int) -> PdfJobStatusOut:
    state = _get_job_state(project.id, page_count, user.id)
    final_path = storage_service.get_final_video_path(user.id, project.id, must_exist=False)
    video_ready = final_path.is_file()

    pages_db = (
        db.query(PdfPage)
        .filter(PdfPage.project_id == project.id)
        .order_by(PdfPage.page_number.asc())
        .all()
    )
    segs_db = (
        db.query(ScriptSegment)
        .filter(ScriptSegment.project_id == project.id, ScriptSegment.speaker_label == "narrator")
        .all()
    )
    seg_by_page = {s.page_or_chunk: s for s in segs_db}
    page_by_num = {p.page_number: p for p in pages_db}

    start_p = int(state.get("start_page", 1))
    end_p = int(state.get("end_page", page_count))
    range_nums = sorted(set(list(range(start_p, end_p + 1)) + list(page_by_num.keys())))

    page_items: list[PdfPageStatusOut] = []
    for num in range_nums:
        pg = page_by_num.get(num)
        seg = seg_by_page.get(num)
        m = _decode_page_meta(seg)
        script_txt = (pg.narration_script or "") if pg else ""
        page_items.append(
            PdfPageStatusOut(
                page_number=num,
                status=pg.status if pg else "pending",
                duration_sec=pg.duration_sec if pg else None,
                has_audio=bool(pg and pg.audio_url),
                skipped=m["skipped"] or (pg is not None and pg.status == "skipped"),
                skip_reason=m["skip_reason"],
                last_prompt=seg.source_text if seg else None,
                voice_id=seg.voice_id if seg else None,
                expressivity=m["expressivity"],
                speed=m["speed"],
                model_used=m["model_used"],
                dg_breaks_applied=m["dg_breaks_applied"],
                script_chars=len(script_txt) if script_txt else 0,
            )
        )

    qinfo = job_queue.get_status(project.id)
    q_status = qinfo["status"] if qinfo else ("completed" if video_ready else state["state"])
    q_pos = qinfo["queue_position"] if qinfo else None
    eta_sec = qinfo["eta_seconds"] if qinfo else None
    pct = qinfo["progress_pct"] if (qinfo and qinfo["status"] == "processing") else state["percent"]
    stage_lbl = qinfo["stage_label"] if (qinfo and qinfo["status"] in ("pending", "processing", "cancelled")) else state["stage"]
    eff_state = "running" if q_status in ("pending", "processing") else ("cancelled" if q_status == "cancelled" else state["state"])
    db_scripts = sum(1 for pg in pages_db if (pg.narration_script or "").strip() or pg.status == "skipped")
    db_audio = sum(1 for pg in pages_db if pg.audio_url or pg.status == "skipped")
    db_clips = sum(
        1
        for num in range_nums
        if storage_service.get_page_clip_path(user.id, project.id, num, must_exist=False).is_file()
    )
    scripts_done = max(int(state.get("scripts_done", 0)), db_scripts) if eff_state == "running" else db_scripts
    audio_done = max(int(state.get("audio_done", 0)), db_audio) if eff_state == "running" else db_audio
    clips_done = max(int(state.get("clips_done", 0)), db_clips) if eff_state == "running" else db_clips
    failed_pages = [
        p.page_number for p in pages_db if p.status in ("skipped_reader_failed", "failed_tts", "failed_video")
    ]

    return PdfJobStatusOut(
        project_id=project.id,
        state=eff_state,
        queue_status=q_status,
        queue_position=q_pos,
        stage=stage_lbl,
        eta_seconds=eta_sec,
        current_page=state["current_page"],
        total_pages=state["total_pages"],
        scripts_done=scripts_done,
        audio_done=audio_done,
        clips_done=clips_done,
        start_page=start_p,
        end_page=end_p,
        percent=state["percent"],
        model_used=state.get("model_used"),
        video_ready=video_ready,
        video_stale=bool(state.get("video_stale", False)),
        video_duration_sec=state.get("video_duration_sec"),
        video_updated_at=state.get("video_updated_at"),
        error=state.get("error"),
        failed_pages=failed_pages,
        doc_profile=_to_profile_summary(
            state.get("doc_profile") or storage_service.load_doc_profile(user.id, project.id)
        ),
        pages=page_items,
    )


def _friendly_pdf_error(exc: Exception) -> str:
    if isinstance(exc, JobCancelledError):
        return "Generation stopped by user."
    if isinstance(exc, HTTPException):
        if exc.status_code in (401, 403):
            return "API key was rejected. Please verify your keys in Settings."
        if exc.status_code == 429:
            return "Service rate limit reached. Please wait a moment and retry."
        if isinstance(exc.detail, str) and "BREAK_SYNTAX_INVALID" in exc.detail:
            return "Voice synthesis formatting error on a page. Please retry."
    msg = str(exc)
    if isinstance(exc, OperationalError) or any(k in msg.lower() for k in ("ssl connection", "eof detected", "server closed the connection")):
        return "Database connection was interrupted temporarily. Please retry."
    if "Timeout" in type(exc).__name__ or "timed out" in msg.lower():
        return "The operation timed out. Please retry."
    return "PDF narration could not be completed. Please retry."


async def _run_generate_video_job(
    app_overrides: dict[Any, Any],
    user_id: str,
    project_id: str,
    start_page: int,
    end_page: int,
    total_pdf_pages: int,
    doc_title: str,
    voice_id: str,
    requested_expressivity: Optional[int],
    speed: float,
    mode: str,
    doc_type: str,
    detail_level: str,
    skip_page_set: set[int],
    custom_brief: Optional[str],
    force_regenerate: bool,
    gemini_key: str,
    deepgram_key: str,
    tts_engine: str = "cloud_deepgram",
    worker_url: Optional[str] = None,
    worker_token: Optional[str] = None,
    allow_auto_skip: bool = False,
    include_subtitles: bool = True,
    quality: str = "crisp",
    framing: str = "auto",
    retry_failed_only: bool = False,
    queue_entry: Optional[QueuedJobEntry] = None,
) -> None:
    db, gen = _open_bg_session(app_overrides)
    state = _PROJECT_JOBS[project_id]
    try:
        pdf_path = storage_service.get_pdf_path(user_id, project_id)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)
        page_nums = list(range(start_page, end_page + 1))
        total = max(1, len(page_nums))

        # ── STAGE 0: Lightweight Document Profiling ──
        state["stage"] = "Profiling document..."
        state["percent"] = 3
        cached_prof = storage_service.load_doc_profile(user_id, project_id)
        cache_valid = (
            not force_regenerate
            and cached_prof is not None
            and cached_prof.get("requested_doc_type") == doc_type
            and (cached_prof.get("custom_brief") or "") == (custom_brief or "")
        )
        if cache_valid and cached_prof is not None:
            doc_profile = cached_prof
        else:
            samples = await asyncio.to_thread(
                pdf_service.sample_pdf_pages_for_profile, pdf_path, start_page, end_page
            )
            doc_profile = await gemini_service.profile_document(
                api_key=gemini_key,
                samples=samples,
                doc_title=doc_title,
                requested_doc_type=doc_type,
                custom_brief=custom_brief,
            )
            doc_profile["requested_doc_type"] = doc_type
            doc_profile["custom_brief"] = custom_brief or ""
            storage_service.save_doc_profile(user_id, project_id, doc_profile)

        state["doc_profile"] = doc_profile
        expressivity = (
            requested_expressivity
            if requested_expressivity is not None
            else int(doc_profile.get("suggested_expressivity", 0))
        )

        # ── Prepare page metadata & JPEGs ──
        def _prepare_initial_page_ctx() -> dict[int, dict[str, Any]]:
            ctx_map: dict[int, dict[str, Any]] = {}
            for page_num in page_nums:
                page, _ = _get_or_extract_page(db, user_id, project_id, page_num, commit=False)
                meta = _get_page_meta_segment(db, project_id, page_num)
                m = _decode_page_meta(meta)
                user_skipped = page_num in skip_page_set
                raw_status = page.status
                retrying_failed_script = retry_failed_only and raw_status == "skipped_reader_failed"
                retrying_failed_tts = retry_failed_only and raw_status == "failed_tts"
                _, _, is_spread = pdf_service.get_page_layout_info(pdf_path, page_num)
                ctx_map[page_num] = {
                    "raw_text": (page.raw_text or "").strip(),
                    "is_double_spread": is_spread,
                    "script": "" if (user_skipped or retrying_failed_script) else (page.narration_script or "").strip(),
                    "duration_sec": float(page.duration_sec or 0.0),
                    "model_used": m["model_used"],
                    "status": "skipped" if user_skipped else ("pending" if (retrying_failed_script or retrying_failed_tts) else raw_status),
                    "skipped": True if user_skipped else (False if (retrying_failed_script or retrying_failed_tts) else (m["skipped"] or raw_status == "skipped")),
                    "skip_reason": "user_skip" if user_skipped else (None if (retrying_failed_script or retrying_failed_tts) else m["skip_reason"]),
                    "user_skipped": user_skipped,
                    "dg_breaks_applied": m["dg_breaks_applied"],
                    "audio_rebuilt": False,
                }
            db.commit()
            return ctx_map

        page_ctx: dict[int, dict[str, Any]] = await asyncio.to_thread(_prepare_initial_page_ctx)
        _close_bg_session(db, gen)
        db, gen = None, None

        # ── LOW-MEMORY PIPELINED EXECUTION (Render 512MB safe): Stage 1 -> Stage 2 -> Stage 3 ──
        tts_queue: asyncio.Queue[Optional[int]] = asyncio.Queue()
        clip_queue: asyncio.Queue[Optional[int]] = asyncio.Queue()
        clip_paths_by_page: dict[int, Path] = {}
        clip_failures: list[int] = []

        stage1_done = 0
        stage2_done = 0
        stage3_done = 0
        script_ms_total = 0
        tts_ms_total = 0
        ffmpeg_ms_total = 0
        gemini_fallbacks = 0
        gemini_retry_429_503_504 = 0
        q_cfg = video_service.get_quality_preset(quality)
        pdf_sha256 = await asyncio.to_thread(storage_service.compute_file_sha256, pdf_path)
        profile_hash = hashlib.sha256(
            json.dumps(
                {
                    "doc_type": doc_profile.get("doc_type"),
                    "detail_level": detail_level,
                    "mode": mode,
                    "custom_brief": custom_brief or "",
                    "allow_auto_skip": allow_auto_skip,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        ref_pno = next((p for p in page_nums if not page_ctx[p].get("user_skipped")), page_nums[0])
        ref_w, ref_h, _ = pdf_service.get_page_layout_info(pdf_path, ref_pno)
        canvas_w, canvas_h = video_service.resolve_canvas_dimensions(ref_w, ref_h, framing)
        state["total_pages"] = total
        state["scripts_done"] = 0
        state["audio_done"] = 0
        state["clips_done"] = 0
        sem_stage1 = asyncio.Semaphore(2)
        tts_worker_count = 1 if tts_engine == "colab_indextts" else settings.effective_deepgram_tts_concurrency
        clip_worker_count = settings.effective_ffmpeg_workers

        def _report_pipeline_progress(label: str, pno: int) -> None:
            pct = 5 + int(((stage1_done + stage2_done + stage3_done) / max(1, 3 * total)) * 90)
            pct = max(5, min(95, pct))
            state["current_page"] = pno
            state["stage"] = label
            state["percent"] = pct
            state["scripts_done"] = stage1_done
            state["audio_done"] = stage2_done
            state["clips_done"] = stage3_done
            avg_s1 = (script_ms_total / 1000.0 / stage1_done) if stage1_done > 0 else 2.0
            avg_s2 = (tts_ms_total / 1000.0 / stage2_done) if stage2_done > 0 else 1.5
            avg_s3 = (ffmpeg_ms_total / 1000.0 / stage3_done) if stage3_done > 0 else 1.0
            rem_s1 = (max(0, total - stage1_done) * avg_s1) / 2.0
            rem_s2 = (max(0, total - stage2_done) * avg_s2) / max(1, tts_worker_count)
            rem_s3 = (max(0, total - stage3_done) * avg_s3) / max(1, clip_worker_count)
            est_eta = max(2, int(round(max(rem_s1, rem_s2, rem_s3) + 2.0)))
            if queue_entry:
                job_queue.update_progress(project_id, pct, label, eta_seconds=est_eta)

        def _persist_page_progress(pno: int, ctx: dict[str, Any]) -> None:
            for attempt in range(2):
                p_db, p_gen = _open_bg_session(app_overrides)
                try:
                    pg = (
                        p_db.query(PdfPage)
                        .filter(PdfPage.project_id == project_id, PdfPage.page_number == pno)
                        .first()
                    )
                    if pg is None:
                        pg, _ = _get_or_extract_page(p_db, user_id, project_id, pno, commit=False)
                    pg.narration_script = sanitize_db_text(ctx["script"])
                    pg.status = sanitize_db_text(ctx["status"])
                    if ctx.get("audio_rebuilt"):
                        pg.audio_url = ctx.get("audio_key")
                        pg.duration_sec = ctx.get("duration_sec")
                        if ctx.get("status") not in ("failed_video", "failed_tts", "skipped_reader_failed"):
                            pg.status = "audio_ready"
                    p_db.commit()
                    break
                except OperationalError:
                    p_db.rollback()
                    if attempt == 1:
                        break
                finally:
                    _close_bg_session(p_db, p_gen)

        _report_pipeline_progress(f"Pipelining {total} pages (script + voice + video)...", start_page)

        async def _stage1_one(pno: int) -> None:
            nonlocal stage1_done, script_ms_total, gemini_fallbacks, gemini_retry_429_503_504
            t_s1 = time.perf_counter()
            if queue_entry:
                queue_entry.check_cancelled()
            ctx = page_ctx[pno]
            if not (ctx["user_skipped"] or (not force_regenerate and (ctx["script"] or ctx["skipped"]))):
                script_cache_key = f"{pdf_sha256[:16]}:{profile_hash}"
                cached_script = (
                    None
                    if force_regenerate
                    else storage_service.get_cached_script_by_hash(user_id, project_id, pno, script_cache_key)
                )
                if cached_script is not None:
                    ctx["script"] = sanitize_db_text(str(cached_script.get("script") or ""))
                    ctx["status"] = sanitize_db_text(str(cached_script.get("status") or "script_ready"))
                    ctx["model_used"] = cached_script.get("model_used")
                    ctx["skipped"] = bool(cached_script.get("skipped", False))
                    ctx["skip_reason"] = cached_script.get("skip_reason")
                    ctx["usage_ok"] = True
                else:
                    async with sem_stage1:
                        if queue_entry:
                            queue_entry.check_cancelled()
                        raw_text = ctx["raw_text"]
                        image_based = pdf_service.is_page_image_based(raw_text)
                        eff_doc_type = str(doc_profile.get("doc_type", "mixed_other"))
                        need_img = (
                            eff_doc_type in ("manga_comic", "business_slides", "other_custom", "educational_textbook", "research_report", "notes_study")
                            or mode == "manga"
                            or image_based
                        )
                        send_img = (
                            await asyncio.to_thread(
                                pdf_service.render_page_jpeg,
                                pdf_path,
                                pno,
                                int(q_cfg["max_long_side"]),
                                int(q_cfg["jpeg_quality"]),
                            )
                            if need_img
                            else None
                        )
                        try:
                            script, _, res_status, model_used, attempts = await gemini_service.prepare_page_narration(
                                api_key=gemini_key,
                                raw_text=raw_text,
                                mode=mode,  # type: ignore[arg-type]
                                emotional_cues=False,
                                page_image_bytes=send_img,
                                page_number=pno,
                                total_pages=total_pdf_pages,
                                doc_title=doc_title,
                                content_type=mode,
                                doc_profile=doc_profile,
                                custom_brief=custom_brief,
                                is_double_spread=bool(ctx["is_double_spread"]),
                                detail_level=detail_level,  # type: ignore[arg-type]
                                allow_auto_skip=allow_auto_skip,
                            )
                            for att in attempts or []:
                                if att.get("status") == "fallback":
                                    gemini_fallbacks += 1
                                reason_l = str(att.get("reason") or "").lower()
                                if any(code in reason_l for code in ("429", "503", "504", "timeout", "unavailable", "quota")):
                                    gemini_retry_429_503_504 += 1
                            ctx["script"] = script
                            ctx["status"] = res_status
                            ctx["model_used"] = model_used
                            if res_status == "skipped" and (allow_auto_skip or ctx["user_skipped"]):
                                ctx["skipped"] = True
                                ctx["skip_reason"] = (
                                    "User skipped" if ctx["user_skipped"] else "Auto-skipped boilerplate"
                                )
                            else:
                                ctx["skipped"] = False
                                ctx["skip_reason"] = None
                            ctx["usage_ok"] = True
                            storage_service.save_cached_script_by_hash(
                                user_id,
                                project_id,
                                pno,
                                script_cache_key,
                                {
                                    "script": ctx["script"],
                                    "status": ctx["status"],
                                    "model_used": ctx["model_used"],
                                    "skipped": ctx["skipped"],
                                    "skip_reason": ctx["skip_reason"],
                                },
                            )
                        except Exception as exc:
                            err_txt = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc!r}"
                            print(f"[STAGE1] page={pno} reader failed: {err_txt[:180]}", flush=True)
                            if len(raw_text) >= 25:
                                ctx["script"] = raw_text
                                ctx["status"] = "script_ready"
                                ctx["model_used"] = "raw_text_fallback"
                                ctx["skipped"] = False
                                ctx["skip_reason"] = None
                            else:
                                ctx["script"] = ""
                                ctx["status"] = "skipped_reader_failed"
                                ctx["model_used"] = None
                                ctx["reader_error"] = err_txt[:200]
                            ctx["usage_ok"] = False

            await asyncio.to_thread(_persist_page_progress, pno, ctx)
            script_ms_total += int((time.perf_counter() - t_s1) * 1000)
            stage1_done += 1
            _report_pipeline_progress(f"Pipelining pages (script {stage1_done}/{total}, voice {stage2_done}/{total})...", pno)
            await tts_queue.put(pno)

        async def _tts_worker() -> None:
            nonlocal stage2_done, tts_ms_total
            while True:
                pno = await tts_queue.get()
                try:
                    if pno is None:
                        return
                    if queue_entry:
                        queue_entry.check_cancelled()
                    t_s2 = time.perf_counter()
                    ctx = page_ctx[pno]
                    script = (ctx["script"] or "").strip()
                    if ctx.get("skipped") or not script or ctx["status"] in ("skipped", "no_content", "skipped_reader_failed", "failed_tts"):
                        ctx["wav_path"] = None
                    else:
                        tts_hash = (
                            deepgram_service.compute_tts_cache_key(script, voice_id, speed, expressivity)
                            if tts_engine != "colab_indextts"
                            else ""
                        )
                        cached_by_hash = (
                            storage_service.get_cached_page_audio_by_hash(user_id, project_id, pno, tts_hash)
                            if tts_hash
                            else None
                        )
                        try:
                            existing_wav: Optional[Path] = storage_service.get_audio_path(user_id, project_id, pno)
                        except HTTPException:
                            existing_wav = None

                        if cached_by_hash is not None:
                            ctx["wav_path"] = cached_by_hash
                        elif not force_regenerate and existing_wav is not None:
                            ctx["wav_path"] = existing_wav
                        else:
                            try:
                                if tts_engine == "colab_indextts":
                                    wav_bytes, dur_sec = await colab_worker_service.synthesize_indextts(
                                        worker_url=worker_url or "",
                                        worker_token=worker_token or "",
                                        text=script,
                                        lang="EN",
                                    )
                                    dg_meta = {"dg-breaks-applied": "0"}
                                else:
                                    wav_bytes, dur_sec, dg_meta = await deepgram_service.synthesize_deepgram_flux_detailed(
                                        api_key=deepgram_key,
                                        script=script,
                                        voice_id=voice_id,
                                        speed=speed,
                                        expressivity=expressivity,
                                        page_number=pno,
                                    )
                                storage_key = storage_service.save_page_audio(
                                    user_id,
                                    project_id,
                                    pno,
                                    wav_bytes,
                                    content_hash=tts_hash or None,
                                )
                                ctx["audio_key"] = storage_key
                                ctx["duration_sec"] = dur_sec
                                ctx["wav_path"] = storage_service.get_audio_path(user_id, project_id, pno)
                                ctx["audio_rebuilt"] = True
                                ctx["status"] = "audio_ready"
                                try:
                                    ctx["dg_breaks_applied"] = int(dg_meta.get("dg-breaks-applied") or 0)
                                except ValueError:
                                    ctx["dg_breaks_applied"] = 0
                            except JobCancelledError:
                                raise
                            except Exception as exc:
                                err_txt = str(getattr(exc, "detail", None) or exc)
                                print(f"[TTS_PAGE_FAIL] project={project_id} page={pno} err={err_txt[:200]}", flush=True)
                                ctx["wav_path"] = None
                                ctx["status"] = "failed_tts"
                                ctx["skipped"] = True
                                ctx["skip_reason"] = "tts_failed"
                                ctx["reader_error"] = err_txt[:200]

                    tts_ms_total += int((time.perf_counter() - t_s2) * 1000)
                    await asyncio.to_thread(_persist_page_progress, pno, ctx)
                    stage2_done += 1
                    _report_pipeline_progress(f"Pipelining pages (voice {stage2_done}/{total}, clips {stage3_done}/{total})...", pno)
                    await clip_queue.put(pno)
                finally:
                    tts_queue.task_done()

        async def _clip_worker() -> None:
            nonlocal stage3_done, ffmpeg_ms_total
            while True:
                pno = await clip_queue.get()
                try:
                    if pno is None:
                        return
                    if queue_entry:
                        queue_entry.check_cancelled()
                    t_s3 = time.perf_counter()
                    ctx = page_ctx[pno]
                    if not ctx.get("skipped"):
                        clip_path = storage_service.get_page_clip_path(user_id, project_id, pno, must_exist=False)
                        clip_hash = hashlib.sha256(
                            f"{pdf_sha256[:16]}|{ctx.get('script','')}|{canvas_w}x{canvas_h}|{quality}|{voice_id}|{speed:.2f}|{framing}|{include_subtitles}".encode(
                                "utf-8"
                            )
                        ).hexdigest()
                        cached_clip = (
                            None
                            if force_regenerate
                            else storage_service.get_cached_clip_by_hash(user_id, project_id, pno, clip_hash)
                        )
                        if cached_clip is not None:
                            clip_path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(str(cached_clip), str(clip_path))
                            clip_paths_by_page[pno] = clip_path
                        elif force_regenerate or ctx.get("audio_rebuilt") or include_subtitles or not clip_path.is_file():
                            sub_txt = ctx["script"] if include_subtitles else None
                            try:
                                png_dpi = 200 if (settings.is_local_demo_mode or quality == "master") else 150
                                png_max_side = (
                                    2560
                                    if (settings.is_local_demo_mode and quality == "crisp")
                                    else int(q_cfg["max_long_side"])
                                )
                                page_img = await asyncio.to_thread(
                                    pdf_service.render_page_png,
                                    pdf_path,
                                    pno,
                                    png_dpi,
                                    png_max_side,
                                )
                                build_kwargs: dict[str, Any] = {"subtitle_text": sub_txt}
                                sig_params = inspect.signature(video_service.build_page_clip).parameters
                                if "quality" in sig_params:
                                    build_kwargs["quality"] = quality
                                if "canvas_width" in sig_params:
                                    build_kwargs["canvas_width"] = canvas_w
                                if "canvas_height" in sig_params:
                                    build_kwargs["canvas_height"] = canvas_h
                                clip_dur = await video_service.build_page_clip(
                                    page_img,
                                    ctx.get("wav_path"),
                                    clip_path,
                                    work_dir,
                                    **build_kwargs,
                                )
                                del page_img
                                if not ctx.get("duration_sec"):
                                    ctx["duration_sec"] = clip_dur
                                clip_paths_by_page[pno] = clip_path
                                storage_service.save_cached_clip_by_hash(user_id, project_id, pno, clip_hash, clip_path)
                            except (JobCancelledError, asyncio.CancelledError):
                                raise
                            except Exception as exc:
                                err_txt = sanitize_db_text(str(getattr(exc, "detail", None) or exc))[:200]
                                print(f"[CLIP_PAGE_FAIL] project={project_id} page={pno} err={err_txt}", flush=True)
                                ctx["status"] = "failed_video"
                                ctx["skipped"] = True
                                ctx["skip_reason"] = "video_failed"
                                ctx["reader_error"] = err_txt
                                clip_failures.append(pno)
                                await asyncio.to_thread(_persist_page_progress, pno, ctx)
                        else:
                            clip_paths_by_page[pno] = clip_path
                    ffmpeg_ms_total += int((time.perf_counter() - t_s3) * 1000)
                    stage3_done += 1
                    _report_pipeline_progress(f"Rendering video ({stage3_done}/{total})...", pno)
                finally:
                    clip_queue.task_done()

        tts_workers = [asyncio.create_task(_tts_worker()) for _ in range(tts_worker_count)]
        clip_workers = [asyncio.create_task(_clip_worker()) for _ in range(clip_worker_count)]
        try:
            await asyncio.gather(*(_stage1_one(pno) for pno in page_nums))
            for _ in range(tts_worker_count):
                await tts_queue.put(None)
            await asyncio.gather(*tts_workers)
            for _ in range(clip_worker_count):
                await clip_queue.put(None)
            await asyncio.gather(*clip_workers)
        except BaseException:
            for w in (*tts_workers, *clip_workers):
                if not w.done():
                    w.cancel()
            await asyncio.gather(*tts_workers, *clip_workers, return_exceptions=True)
            raise

        # Persist Stage 1 & Stage 2 results cleanly
        for pno in page_nums:
            ctx = page_ctx[pno]
        def _persist_pdf_results(sess: Session) -> None:
            for pno, ctx in page_ctx.items():
                pg = (
                    sess.query(PdfPage)
                    .filter(PdfPage.project_id == project_id, PdfPage.page_number == pno)
                    .first()
                )
                if pg is None:
                    pg, _ = _get_or_extract_page(sess, user_id, project_id, pno, commit=False)
                pg.narration_script = sanitize_db_text(ctx["script"])
                pg.status = sanitize_db_text(ctx["status"])
                if ctx.get("model_used"):
                    state["model_used"] = ctx["model_used"]
                if "usage_ok" in ctx:
                    _add_usage_log(
                        sess,
                        user_id,
                        "gemini",
                        f"pdf_script:{ctx.get('model_used') or 'failed'}",
                        len(ctx["raw_text"]),
                        "success" if ctx["usage_ok"] else "failed",
                    )
                if ctx.get("audio_rebuilt"):
                    pg.audio_url = ctx["audio_key"]
                    pg.duration_sec = ctx["duration_sec"]
                    if ctx.get("status") not in ("failed_video", "failed_tts", "skipped_reader_failed"):
                        pg.status = "audio_ready"
                    _add_usage_log(
                        sess,
                        user_id,
                        "indextts" if tts_engine == "colab_indextts" else "deepgram",
                        "pdf_narrate_indextts" if tts_engine == "colab_indextts" else "pdf_narrate_deepgram_flux",
                        len(ctx["script"]),
                        "success",
                    )
                _upsert_page_meta_segment(
                    sess,
                    project_id,
                    pno,
                    emotion_style=_encode_page_meta(
                        ctx.get("model_used"),
                        expressivity,
                        speed,
                        skipped=bool(ctx.get("skipped")),
                        skip_reason=ctx.get("skip_reason"),
                        dg_breaks_applied=ctx.get("dg_breaks_applied"),
                    ),
                    voice_id=voice_id,
                    last_prompt=ctx.get("reader_error"),
                )
            sess.commit()

        for attempt in range(2):
            w_db, w_gen = _open_bg_session(app_overrides)
            try:
                _persist_pdf_results(w_db)
                break
            except OperationalError:
                w_db.rollback()
                if attempt == 1:
                    raise
                await asyncio.sleep(0.5)
            finally:
                _close_bg_session(w_db, w_gen)

        active_pages = [pno for pno in page_nums if pno in clip_paths_by_page]
        if not active_pages:
            if clip_failures:
                raise RuntimeError(f"Video rendering failed for page(s) {clip_failures}.")
            first_pno = page_nums[0]
            first_ctx = page_ctx[first_pno]
            clip_path = storage_service.get_page_clip_path(user_id, project_id, first_pno, must_exist=False)
            first_jpeg = await asyncio.to_thread(pdf_service.render_page_jpeg, pdf_path, first_pno, 1152, 80)
            await video_service.build_page_clip(first_jpeg, first_ctx.get("wav_path"), clip_path, work_dir)
            clip_paths_by_page[first_pno] = clip_path
            active_pages = [first_pno]

        if queue_entry:
            job_queue.update_progress(project_id, 96, "Finalizing video...")
            queue_entry.check_cancelled()
        ordered_clips = [clip_paths_by_page[pno] for pno in active_pages]
        final_path = storage_service.get_final_video_path(user_id, project_id, must_exist=False)
        t_concat = time.perf_counter()
        total_dur = await video_service.concat_page_clips(ordered_clips, final_path, work_dir)
        ffmpeg_ms_total += int((time.perf_counter() - t_concat) * 1000)
        peak_temp_bytes = (
            storage_service.dir_size_bytes(work_dir)
            + storage_service.dir_size_bytes(final_path.parent / "clips")
        )
        print(
            f"[PDF_PERF] project={project_id} quality={quality} framing={framing} canvas={canvas_w}x{canvas_h} pages={total} "
            f"script_ms={script_ms_total} tts_ms={tts_ms_total} ffmpeg_ms={ffmpeg_ms_total} "
            f"gemini_fallbacks={gemini_fallbacks} gemini_retries={gemini_retry_429_503_504} "
            f"peak_temp_bytes={peak_temp_bytes}",
            flush=True,
        )
        storage_service.cleanup_pdf_clips(user_id, project_id)

        vtt_path = final_path.parent / "subtitles.vtt"
        if include_subtitles:
            vtt_items = []
            cursor_t = 0.0
            for pno in active_pages:
                p_dur = float(page_ctx[pno].get("duration_sec") or 2.0)
                vtt_items.append({"start_sec": cursor_t, "end_sec": cursor_t + p_dur, "text": page_ctx[pno]["script"]})
                cursor_t += p_dur
            vtt_cues = subtitle_service.build_proportional_cues(vtt_items, max_chars_per_line=42)
            subtitle_service.write_vtt_file(vtt_cues, vtt_path)
        else:
            vtt_path.unlink(missing_ok=True)

        def _mark_project_terminal(next_status: str, completed_ts: Optional[datetime]) -> None:
            t_db, t_gen = _open_bg_session(app_overrides)
            try:
                proj = t_db.query(Project).filter(Project.id == project_id).first()
                if proj is not None:
                    proj.status = next_status
                    if completed_ts is not None:
                        proj.completed_at = completed_ts
                    t_db.commit()
            finally:
                _close_bg_session(t_db, t_gen)

        done_at = datetime.now(timezone.utc)
        await asyncio.to_thread(_mark_project_terminal, "completed", done_at)

        state["state"] = "completed"
        state["stage"] = "Ready"
        state["percent"] = 100
        state["video_stale"] = False
        state["video_duration_sec"] = total_dur
        state["video_updated_at"] = done_at
        state["error"] = None
        for fp in work_dir.glob("concat*"):
            fp.unlink(missing_ok=True)
    except JobCancelledError:
        try:
            t_db, t_gen = _open_bg_session(app_overrides)
            try:
                proj = t_db.query(Project).filter(Project.id == project_id).first()
                if proj is not None:
                    proj.status = "stopped"
                    t_db.commit()
            finally:
                _close_bg_session(t_db, t_gen)
        except Exception:
            pass
        state["state"] = "cancelled"
        state["stage"] = "Stopped"
        state["error"] = None
        raise
    except Exception as exc:
        try:
            t_db, t_gen = _open_bg_session(app_overrides)
            try:
                proj = t_db.query(Project).filter(Project.id == project_id).first()
                if proj is not None:
                    proj.status = "failed"
                    t_db.commit()
            finally:
                _close_bg_session(t_db, t_gen)
        except Exception:
            pass
        safe_err = sanitize_db_text(f"{type(exc).__name__}: {exc!r}")
        print(f"[VIDEO_JOB] project={project_id} failed: {safe_err}", flush=True)
        state["state"] = "failed"
        state["stage"] = "Failed"
        state["error"] = sanitize_db_text(_friendly_pdf_error(exc))
        raise RuntimeError(state["error"]) from exc
    finally:
        if db is not None:
            _close_bg_session(db, gen)
        storage_service.cleanup_pdf_scratch(user_id, project_id)


async def _run_rebuild_video_job(
    app_overrides: dict[Any, Any],
    user_id: str,
    project_id: str,
    start_page: int,
    end_page: int,
) -> None:
    db, gen = _open_bg_session(app_overrides)
    state = _PROJECT_JOBS[project_id]
    try:
        state["stage"] = "Stitching updated video clips..."
        state["percent"] = 60
        pdf_path = storage_service.get_pdf_path(user_id, project_id)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)

        segs_db = (
            db.query(ScriptSegment)
            .filter(ScriptSegment.project_id == project_id, ScriptSegment.speaker_label == "narrator")
            .all()
        )
        pages_db = db.query(PdfPage).filter(PdfPage.project_id == project_id).all()
        seg_by_page = {s.page_or_chunk: s for s in segs_db}
        page_by_num = {p.page_number: p for p in pages_db}

        clip_paths: list[Path] = []
        for page_num in range(start_page, end_page + 1):
            m = _decode_page_meta(seg_by_page.get(page_num))
            pg = page_by_num.get(page_num)
            if m["skipped"] or (pg is not None and pg.status == "skipped"):
                continue
            clip_path = storage_service.get_page_clip_path(user_id, project_id, page_num, must_exist=False)
            if not clip_path.is_file():
                page_jpeg = pdf_service.render_page_jpeg(pdf_path, page_num, max_long_side=1024, quality=78)
                try:
                    wav_path: Optional[Path] = storage_service.get_audio_path(user_id, project_id, page_num)
                except HTTPException:
                    wav_path = None
                await video_service.build_page_clip(page_jpeg, wav_path, clip_path, work_dir)
            clip_paths.append(clip_path)

        if not clip_paths:
            raise HTTPException(
                status_code=400,
                detail="All pages are skipped. Include at least one page to rebuild the video.",
            )

        final_path = storage_service.get_final_video_path(user_id, project_id, must_exist=False)
        total_dur = await video_service.concat_page_clips(clip_paths, final_path, work_dir)
        state["state"] = "completed"
        state["stage"] = "Video ready"
        state["percent"] = 100
        state["video_stale"] = False
        state["video_duration_sec"] = total_dur
        state["video_updated_at"] = datetime.now(timezone.utc)
        state["error"] = None
    except Exception as exc:
        err_msg = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        state["state"] = "failed"
        state["stage"] = "Rebuild failed"
        state["error"] = str(err_msg)
    finally:
        if db is not None:
            _close_bg_session(db, gen)
        storage_service.cleanup_pdf_scratch(user_id, project_id)


@router.get("/voices", response_model=PdfVoicesOut)
def get_pdf_voices(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfVoicesOut:
    integ = _get_user_integration(db, current_user)
    preferred = integ.preferred_tts_provider if integ else "deepgram_flux"
    return PdfVoicesOut(
        preferred_tts_provider=preferred,
        gemini_models=list(gemini_service.ALLOWED_TTS_MODELS),
        fallback_text_models=list(gemini_service.FALLBACK_MODEL_NAMES),
        gemini_voices=[VoiceOptionOut(**v) for v in gemini_service.GEMINI_VOICES],
        deepgram_voices=[VoiceOptionOut(**v) for v in deepgram_service.DEEPGRAM_FLUX_VOICES],
    )


@router.post("/projects", response_model=PdfProjectSummaryOut)
async def create_pdf_project(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfProjectSummaryOut:
    from app.core.config import settings
    import shutil
    import tempfile

    max_bytes = settings.MAX_PDF_UPLOAD_MB * 1024 * 1024
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp_path = Path(tmp.name)

    try:
        await asyncio.to_thread(
            storage_service.stream_upload_to_file,
            file,
            tmp_path,
            max_bytes,
            f"PDF exceeds MAX_PDF_UPLOAD_MB limit ({settings.MAX_PDF_UPLOAD_MB} MB).",
            "Uploaded file is empty.",
        )
        page_count, meta_title = pdf_service.validate_and_inspect_pdf_file(tmp_path)

        clean_title = (title or "").strip()
        if not clean_title:
            clean_title = meta_title or (file.filename or "Untitled PDF").rsplit(".", 1)[0]
        clean_title = unique_project_title(db, current_user.id, "pdf_narration", clean_title)

        project = Project(
            user_id=current_user.id,
            type="pdf_narration",
            title=clean_title,
            status="ready",
        )
        db.add(project)
        db.commit()
        db.refresh(project)

        dest = storage_service._safe_join(
            storage_service._project_dir(current_user.id, project.id),
            "source.pdf",
        )
        shutil.move(str(tmp_path), str(dest))
        project.source_file_url = dest.relative_to(storage_service._storage_root()).as_posix()
        db.commit()
        db.refresh(project)
    finally:
        tmp_path.unlink(missing_ok=True)

    return PdfProjectSummaryOut(
        id=project.id,
        title=project.title,
        status=project.status,
        page_count=page_count,
        generated_pages_count=0,
        created_at=project.created_at,
    )


@router.get("/projects", response_model=list[PdfProjectSummaryOut])
def list_pdf_projects(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[PdfProjectSummaryOut]:
    projects = (
        db.query(Project)
        .filter(Project.user_id == current_user.id, Project.type == "pdf_narration")
        .order_by(Project.created_at.desc())
        .all()
    )
    out: list[PdfProjectSummaryOut] = []
    dirty = False
    for p in projects:
        gen_count = (
            db.query(PdfPage)
            .filter(PdfPage.project_id == p.id, PdfPage.audio_url.is_not(None))
            .count()
        )
        script_count = (
            db.query(PdfPage)
            .filter(PdfPage.project_id == p.id, PdfPage.narration_script.is_not(None))
            .count()
        )
        try:
            pdf_path = storage_service.get_pdf_path(current_user.id, p.id)
            page_count = pdf_service.get_pdf_page_count(pdf_path)
            f_size = pdf_path.stat().st_size if pdf_path.is_file() else None
        except HTTPException:
            max_page = db.query(func.max(PdfPage.page_number)).filter(PdfPage.project_id == p.id).scalar() or 0
            pages_row_count = db.query(PdfPage).filter(PdfPage.project_id == p.id).count()
            page_count = max(int(max_page), pages_row_count, gen_count, script_count)
            f_size = None
        jstate = _PROJECT_JOBS.get(p.id) or {}
        final_ready = storage_service.get_final_video_path(current_user.id, p.id, must_exist=False).is_file()
        qinfo = job_queue.get_status(p.id)
        if qinfo is None and p.status in ("pending", "queued", "processing", "generating"):
            if final_ready:
                p.status = "completed"
                p.completed_at = p.completed_at or datetime.now(timezone.utc)
                q_status = "completed"
                stage_lbl: Optional[str] = "Ready"
            else:
                p.status = "stopped"
                q_status = "cancelled"
                stage_lbl = "Interrupted (server restarted)"
            dirty = True
        else:
            q_status = qinfo["status"] if qinfo else ("completed" if final_ready else ("cancelled" if p.status == "stopped" else "idle"))
            stage_lbl = qinfo["stage_label"] if qinfo else ("Ready" if final_ready else ("Interrupted" if p.status == "stopped" else None))
        is_active = bool(q_status in ("pending", "processing"))
        total_p = int(jstate.get("total_pages") or page_count)
        scripts_done = max(int(jstate.get("scripts_done", 0)), script_count) if is_active else script_count
        audio_done = max(int(jstate.get("audio_done", 0)), gen_count) if is_active else gen_count
        clips_done = int(jstate.get("clips_done", 0)) if is_active else (total_p if final_ready else 0)
        desc = (
            f"{page_count}-page document narrated ({gen_count}/{page_count} pages ready)"
            if page_count
            else "Uploaded PDF document"
        )
        out.append(
            PdfProjectSummaryOut(
                id=p.id,
                title=p.title,
                status=p.status,
                description=desc,
                file_size_bytes=f_size,
                page_count=page_count,
                generated_pages_count=gen_count,
                scripts_done=scripts_done,
                audio_done=audio_done,
                clips_done=clips_done,
                total_pages=total_p,
                queue_status=q_status,
                queue_position=qinfo["queue_position"] if qinfo else None,
                progress_pct=qinfo["progress_pct"] if qinfo else (100 if final_ready else 0),
                stage_label=stage_lbl,
                eta_seconds=qinfo["eta_seconds"] if qinfo else None,
                error=qinfo["error"] if qinfo else None,
                created_at=p.created_at,
                completed_at=p.completed_at,
            )
        )
    if dirty:
        db.commit()
    return out


@router.get("/projects/{project_id}", response_model=PdfProjectDetailOut)
def get_pdf_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfProjectDetailOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)
    pages = (
        db.query(PdfPage)
        .filter(PdfPage.project_id == project.id)
        .order_by(PdfPage.page_number.asc())
        .all()
    )
    gen_count = sum(1 for pg in pages if pg.audio_url)
    return PdfProjectDetailOut(
        id=project.id,
        title=project.title,
        status=project.status,
        page_count=page_count,
        generated_pages_count=gen_count,
        created_at=project.created_at,
        pages=[
            PdfPageSummaryOut(
                page_number=pg.page_number,
                status=pg.status,
                duration_sec=pg.duration_sec,
                has_audio=bool(pg.audio_url),
                has_script=bool(pg.narration_script),
            )
            for pg in pages
        ],
    )


@router.patch("/projects/{project_id}", response_model=PdfProjectRenameOut)
def rename_pdf_project(
    project_id: str,
    req: RenamePdfProjectRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfProjectRenameOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    project.title = req.title
    db.commit()
    db.refresh(project)
    return PdfProjectRenameOut(id=project.id, title=project.title)


@router.delete("/projects/{project_id}")
def delete_pdf_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, bool]:
    project = _get_user_pdf_project(db, current_user, project_id)
    _PROJECT_JOBS.pop(project.id, None)
    storage_service.delete_project_files(current_user.id, project.id)
    db.delete(project)
    db.commit()
    return {"deleted": True}


@router.post("/projects/{project_id}/generate", response_model=PdfJobStatusOut, status_code=202)
async def generate_project_video(
    project_id: str,
    req: GenerateVideoRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfJobStatusOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)

    state = _get_job_state(project.id, page_count, current_user.id)
    if state["state"] == "running":
        raise HTTPException(status_code=409, detail="Video generation is already running for this project.")

    integ = _get_user_integration(db, current_user)
    if integ is None or not integ.gemini_key_encrypted or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Both Gemini and Deepgram API keys are required in Settings.")
    gemini_key = decrypt_secret(integ.gemini_key_encrypted)
    deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not gemini_key or not deepgram_key:
        raise HTTPException(status_code=400, detail="API keys could not be decrypted.")

    worker_url: Optional[str] = None
    worker_token: Optional[str] = None
    if req.tts_engine == "colab_indextts":
        if not integ.indextts_url or not integ.indextts_token_encrypted:
            raise HTTPException(status_code=400, detail="Connect your Colab IndexTTS-2.5 worker in Settings first.")
        worker_url = integ.indextts_url
        worker_token = decrypt_secret(integ.indextts_token_encrypted)
        if not worker_token:
            raise HTTPException(status_code=400, detail="Colab worker token could not be decrypted.")

    start_p = req.start_page or 1
    end_p = min(page_count, req.end_page or page_count)
    if start_p > end_p or start_p < 1 or end_p > page_count:
        raise HTTPException(status_code=400, detail=f"Invalid page range ({start_p}..{end_p}) for {page_count}-page PDF.")

    clean_brief = (req.custom_brief or "").strip() or None
    skip_page_set = parse_skip_pages(req.skip_pages, start_p, end_p)
    effective_doc_type = req.doc_type
    if effective_doc_type == "auto" and req.mode != "auto":
        mode_map = {"manga": "manga_comic", "exact": "exact_verbatim", "clean": "mixed_other"}
        effective_doc_type = mode_map.get(req.mode, "auto")  # type: ignore[assignment]

    if effective_doc_type == "other_custom" and not clean_brief:
        raise HTTPException(
            status_code=400,
            detail="Please describe the document in the Custom Description field, or choose Auto.",
        )

    state.update(
        {
            "state": "running",
            "stage": "Waiting in queue...",
            "current_page": start_p,
            "total_pages": end_p - start_p + 1,
            "start_page": start_p,
            "end_page": end_p,
            "percent": 0,
            "error": None,
        }
    )

    project.status = "processing"
    project.completed_at = None
    db.commit()

    init_eta = estimate_initial_eta("pdf", end_p - start_p + 1)

    def _on_cancel() -> None:
        state["state"] = "cancelled"
        state["stage"] = "Stopped"
        state["error"] = None

    job_queue.enqueue(
        project_id=project.id,
        job_type="pdf",
        initial_eta_seconds=init_eta,
        coro_factory=lambda qentry: _run_generate_video_job(
            app_overrides=request.app.dependency_overrides,
            user_id=current_user.id,
            project_id=project.id,
            start_page=start_p,
            end_page=end_p,
            total_pdf_pages=page_count,
            doc_title=project.title,
            voice_id=req.voice_id,
            requested_expressivity=req.expressivity,
            speed=req.speed,
            mode=req.mode,
            doc_type=effective_doc_type,
            detail_level=req.detail_level,
            skip_page_set=skip_page_set,
            custom_brief=clean_brief,
            force_regenerate=req.force_regenerate,
            gemini_key=gemini_key,
            deepgram_key=deepgram_key,
            tts_engine=req.tts_engine,
            worker_url=worker_url,
            worker_token=worker_token,
            allow_auto_skip=req.auto_skip_boilerplate,
            include_subtitles=req.include_subtitles,
            quality=req.quality,
            framing=req.framing,
            retry_failed_only=req.retry_failed_only,
            queue_entry=qentry,
        ),
        on_cancel_cb=_on_cancel,
    )
    return _build_status_out(db, current_user, project, page_count)


@router.post("/projects/{project_id}/retry-failed", response_model=PdfJobStatusOut, status_code=202)
async def retry_failed_pdf_pages(
    project_id: str,
    request: Request,
    req: Optional[GenerateVideoRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfJobStatusOut:
    """Retry only failed pages (skipped_reader_failed / failed_tts) while reusing cached completed pages."""
    payload = req or GenerateVideoRequest()
    payload.force_regenerate = False
    payload.retry_failed_only = True
    return await generate_project_video(
        project_id=project_id,
        req=payload,
        request=request,
        db=db,
        current_user=current_user,
    )


@router.post("/projects/{project_id}/cancel", response_model=PdfJobStatusOut)
def cancel_pdf_job(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfJobStatusOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)
    res = job_queue.cancel(project.id)
    state = _get_job_state(project.id, page_count, current_user.id)
    if res in ("cancelled", "cancelling"):
        state["state"] = "cancelled"
        state["stage"] = "Stopped"
        state["error"] = None
    return _build_status_out(db, current_user, project, page_count)


@router.get("/projects/{project_id}/subtitles.vtt", response_model=None)
def get_pdf_subtitles_vtt(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    project = _get_user_pdf_project(db, current_user, project_id)
    final_path = storage_service.get_final_video_path(current_user.id, project.id, must_exist=False)
    vtt_path = final_path.parent / "subtitles.vtt"
    if not vtt_path.is_file():
        return Response(content="WEBVTT\n\n", media_type="text/vtt")
    return FileResponse(path=str(vtt_path), media_type="text/vtt")


@router.get("/projects/{project_id}/status", response_model=PdfJobStatusOut)
def get_project_status(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfJobStatusOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)
    return _build_status_out(db, current_user, project, page_count)


@router.get("/projects/{project_id}/video", response_model=None)
def stream_project_video(
    project_id: str,
    download: int = Query(default=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    project = _get_user_pdf_project(db, current_user, project_id)
    final_path = storage_service.get_final_video_path(current_user.id, project.id, must_exist=True)
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in project.title)[:60] or "narrated_pdf"
    disposition = f'attachment; filename="{safe_name}.mp4"' if download else f'inline; filename="{safe_name}.mp4"'
    return FileResponse(
        path=str(final_path),
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Content-Disposition": disposition, "Cache-Control": "no-store"},
    )


@router.get("/projects/{project_id}/pages/{page_number}/image", response_model=None)
def get_page_preview_image(
    project_id: str,
    page_number: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    project = _get_user_pdf_project(db, current_user, project_id)
    cache_path = storage_service.get_page_preview_image_path(current_user.id, project.id, page_number)
    if cache_path.is_file():
        return Response(content=cache_path.read_bytes(), media_type="image/jpeg")
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    jpeg = pdf_service.render_page_jpeg(pdf_path, page_number, max_long_side=640, quality=78)
    cache_path.write_bytes(jpeg)
    return Response(content=jpeg, media_type="image/jpeg")


@router.post("/projects/{project_id}/pages/{page_number}/regenerate", response_model=PdfPageStatusOut)
async def regenerate_page_from_prompt(
    project_id: str,
    page_number: int,
    req: RegeneratePageRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageStatusOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    integ = _get_user_integration(db, current_user)
    if integ is None or not integ.gemini_key_encrypted or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Both Gemini and Deepgram API keys are required.")
    gemini_key = decrypt_secret(integ.gemini_key_encrypted)
    deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not gemini_key or not deepgram_key:
        raise HTTPException(status_code=400, detail="API keys could not be decrypted.")

    worker_url: Optional[str] = None
    worker_token: Optional[str] = None
    if req.tts_engine == "colab_indextts":
        if not integ.indextts_url or not integ.indextts_token_encrypted:
            raise HTTPException(status_code=400, detail="Connect your Colab IndexTTS-2.5 worker in Settings first.")
        worker_url = integ.indextts_url
        worker_token = decrypt_secret(integ.indextts_token_encrypted)
        if not worker_token:
            raise HTTPException(status_code=400, detail="Colab worker token could not be decrypted.")

    page, page_count = _get_or_extract_page(db, current_user.id, project.id, page_number, commit=False)
    meta = _get_page_meta_segment(db, project.id, page_number)
    m = _decode_page_meta(meta)
    prev_model, prev_expr, prev_speed = m["model_used"], m["expressivity"], m["speed"]
    prev_duration_sec = page.duration_sec

    voice_id = req.voice_id or (meta.voice_id if meta else None) or deepgram_service.DEFAULT_FLUX_VOICE
    expressivity = req.expressivity if req.expressivity is not None else prev_expr
    speed = req.speed if req.speed is not None else prev_speed

    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    _, _, is_spread = pdf_service.get_page_layout_info(pdf_path, page_number)
    page_jpeg = pdf_service.render_page_jpeg(pdf_path, page_number, max_long_side=1152, quality=80)
    work_dir = storage_service.get_project_work_dir(current_user.id, project.id)
    doc_profile = storage_service.load_doc_profile(current_user.id, project.id)
    custom_brief = (doc_profile or {}).get("custom_brief") or None

    script, _, result_status, model_used, _ = await gemini_service.prepare_page_narration(
        api_key=gemini_key,
        raw_text=page.raw_text or "",
        mode="auto",
        emotional_cues=False,
        page_image_bytes=page_jpeg,
        user_instruction=req.instruction,
        previous_script=page.narration_script,
        page_number=page_number,
        total_pages=page_count,
        doc_title=project.title,
        content_type="auto",
        doc_profile=doc_profile,
        custom_brief=custom_brief,
        is_double_spread=is_spread,
        detail_level=req.detail_level or "moderate",
    )
    page.narration_script = script
    page.status = result_status
    _add_usage_log(db, current_user.id, "gemini", f"pdf_script:{model_used}", len(req.instruction), "success")

    wav_path: Optional[Path] = None
    dg_breaks: Optional[int] = None
    skipped = result_status == "skipped"
    skip_reason = "Marked skipped by prompt" if skipped else None

    if skipped:
        page.audio_url = None
        page.duration_sec = None
        msg = "Marked skipped — will be omitted on rebuild"
    elif script:
        wav_bytes, dur_sec, dg_meta = await deepgram_service.synthesize_deepgram_flux_detailed(
            api_key=deepgram_key,
            script=script,
            voice_id=voice_id,
            speed=speed,
            expressivity=expressivity,
            page_number=page_number,
        )
        storage_key = storage_service.save_page_audio(current_user.id, project.id, page_number, wav_bytes)
        page.audio_url = storage_key
        page.duration_sec = dur_sec
        page.status = "audio_ready"
        try:
            dg_breaks = int(dg_meta.get("dg-breaks-applied") or 0)
        except ValueError:
            dg_breaks = 0
        _add_usage_log(db, current_user.id, "deepgram", "pdf_narrate_deepgram_flux", len(script), "success")
        wav_path = storage_service.get_audio_path(current_user.id, project.id, page_number)
        clip_path = storage_service.get_page_clip_path(current_user.id, project.id, page_number, must_exist=False)
        await video_service.build_page_clip(page_jpeg, wav_path, clip_path, work_dir)
        prev_str = f"{prev_duration_sec:.1f}s" if prev_duration_sec else "0.0s"
        msg = f"Regenerated: {prev_str} → {dur_sec:.1f}s"
    else:
        page.audio_url = None
        clip_path = storage_service.get_page_clip_path(current_user.id, project.id, page_number, must_exist=False)
        clip_dur = await video_service.build_page_clip(page_jpeg, None, clip_path, work_dir)
        page.duration_sec = clip_dur
        msg = "Updated (no spoken content on page)"

    _upsert_page_meta_segment(
        db,
        project.id,
        page_number,
        emotion_style=_encode_page_meta(
            model_used or prev_model,
            expressivity,
            speed,
            skipped=skipped,
            skip_reason=skip_reason,
            dg_breaks_applied=dg_breaks,
        ),
        voice_id=voice_id,
        last_prompt=req.instruction.strip(),
    )
    db.commit()

    state = _get_job_state(project.id, page_count, current_user.id)
    state["video_stale"] = True
    now_utc = datetime.now(timezone.utc)

    return PdfPageStatusOut(
        page_number=page_number,
        status=page.status,
        duration_sec=page.duration_sec,
        prev_duration_sec=prev_duration_sec,
        has_audio=bool(page.audio_url),
        skipped=skipped,
        skip_reason=skip_reason,
        last_prompt=req.instruction.strip(),
        voice_id=voice_id,
        expressivity=expressivity,
        speed=speed,
        model_used=model_used or prev_model,
        dg_breaks_applied=dg_breaks,
        script_chars=len(script) if script else 0,
        updated_at=now_utc,
        message=msg,
    )


@router.post("/projects/{project_id}/pages/{page_number}/skip", response_model=PdfPageStatusOut)
def toggle_skip_page(
    project_id: str,
    page_number: int,
    req: ToggleSkipPageRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageStatusOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    page, page_count = _get_or_extract_page(db, current_user.id, project.id, page_number, commit=False)
    meta = _get_page_meta_segment(db, project.id, page_number)
    m = _decode_page_meta(meta)

    skip_reason = req.skip_reason or ("Excluded by user" if req.skipped else None)
    if req.skipped:
        page.status = "skipped"
    elif page.audio_url:
        page.status = "audio_ready"
    elif page.narration_script:
        page.status = "script_ready"
    else:
        page.status = "extracted"

    _upsert_page_meta_segment(
        db,
        project.id,
        page_number,
        emotion_style=_encode_page_meta(
            m["model_used"],
            m["expressivity"],
            m["speed"],
            skipped=req.skipped,
            skip_reason=skip_reason,
            dg_breaks_applied=m["dg_breaks_applied"],
        ),
        voice_id=meta.voice_id if meta else deepgram_service.DEFAULT_FLUX_VOICE,
    )
    db.commit()

    state = _get_job_state(project.id, page_count, current_user.id)
    state["video_stale"] = True
    script_txt = page.narration_script or ""

    return PdfPageStatusOut(
        page_number=page_number,
        status=page.status,
        duration_sec=page.duration_sec,
        has_audio=bool(page.audio_url),
        skipped=req.skipped,
        skip_reason=skip_reason,
        last_prompt=meta.source_text if meta else None,
        voice_id=(meta.voice_id if meta else None) or deepgram_service.DEFAULT_FLUX_VOICE,
        expressivity=m["expressivity"],
        speed=m["speed"],
        model_used=m["model_used"],
        dg_breaks_applied=m["dg_breaks_applied"],
        script_chars=len(script_txt),
        updated_at=datetime.now(timezone.utc),
        message="Skipped (excluded from video)" if req.skipped else "Included in video",
    )


@router.post("/projects/{project_id}/video/rebuild", response_model=PdfJobStatusOut, status_code=202)
async def rebuild_project_video(
    project_id: str,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfJobStatusOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)

    state = _get_job_state(project.id, page_count, current_user.id)
    if state["state"] == "running":
        raise HTTPException(status_code=409, detail="A video job is already running for this project.")

    start_p = int(state.get("start_page", 1))
    end_p = int(state.get("end_page", page_count))

    # Ensure at least 1 non-skipped page remains before queuing rebuild
    segs_db = (
        db.query(ScriptSegment)
        .filter(ScriptSegment.project_id == project.id, ScriptSegment.speaker_label == "narrator")
        .all()
    )
    pages_db = db.query(PdfPage).filter(PdfPage.project_id == project.id).all()
    seg_by_page = {s.page_or_chunk: s for s in segs_db}
    page_by_num = {p.page_number: p for p in pages_db}
    non_skipped = [
        n
        for n in range(start_p, end_p + 1)
        if not (_decode_page_meta(seg_by_page.get(n))["skipped"] or (page_by_num.get(n) and page_by_num[n].status == "skipped"))
    ]
    if not non_skipped:
        raise HTTPException(
            status_code=400,
            detail="All pages are skipped. Include at least one page before rebuilding the video.",
        )

    state.update(
        {
            "state": "running",
            "stage": "Waiting in queue...",
            "percent": 0,
            "error": None,
        }
    )

    job_queue.enqueue(
        project_id=project.id,
        job_type="pdf",
        initial_eta_seconds=15,
        coro_factory=lambda _qe: _run_rebuild_video_job(
            request.app.dependency_overrides, current_user.id, project.id, start_p, end_p
        ),
    )
    return _build_status_out(db, current_user, project, page_count)


@router.get("/projects/{project_id}/file", response_model=None)
def stream_pdf_file(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    project = _get_user_pdf_project(db, current_user, project_id)
    pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{project.id}.pdf"'},
    )


@router.get("/projects/{project_id}/pages/{page_number}", response_model=PdfPageOut)
def get_pdf_page(
    project_id: str,
    page_number: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    page, page_count = _get_or_extract_page(db, current_user.id, project.id, page_number)
    meta = _get_page_meta_segment(db, project.id, page_number)
    return _to_page_out(project.id, page_count, page, meta, cached=bool(page.audio_url))


@router.post("/projects/{project_id}/pages/{page_number}/script", response_model=PdfPageOut)
async def prepare_page_script(
    project_id: str,
    page_number: int,
    req: PrepareScriptRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    integ = _get_user_integration(db, current_user)
    if integ is None or not integ.gemini_key_encrypted:
        raise HTTPException(status_code=400, detail="Gemini API key is required to prepare narration scripts.")
    gemini_key = decrypt_secret(integ.gemini_key_encrypted)
    if not gemini_key:
        raise HTTPException(status_code=400, detail="Gemini API key could not be decrypted.")

    page, page_count = _get_or_extract_page(db, current_user.id, project.id, page_number, commit=False)
    raw_text = page.raw_text or ""
    image_based = pdf_service.is_page_image_based(raw_text)
    page_jpeg: Optional[bytes] = None
    if req.mode == "manga" or (req.mode in ("auto", "exact", "clean") and image_based):
        pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
        page_jpeg = pdf_service.render_page_jpeg(pdf_path, page_number, max_long_side=1280, quality=80)

    try:
        script, _, result_status, model_used, fallback_attempts = await gemini_service.prepare_page_narration(
            api_key=gemini_key,
            raw_text=raw_text,
            mode=req.mode,
            emotional_cues=req.emotional_cues,
            tone_hint=req.tone_hint,
            page_image_bytes=page_jpeg,
            preferred_text_model=req.preferred_text_model,
        )
    except HTTPException:
        _add_usage_log(db, current_user.id, "gemini", "pdf_script_clean", len(raw_text), "failed")
        db.commit()
        raise

    page.narration_script = script
    page.status = result_status
    meta = _upsert_page_meta_segment(
        db,
        project.id,
        page_number,
        emotion_style=_encode_page_meta(model_used, 0, 1.0),
    )
    _add_usage_log(db, current_user.id, "gemini", f"pdf_script:{model_used}", len(raw_text), "success")
    db.commit()
    db.refresh(page)
    return _to_page_out(
        project.id,
        page_count,
        page,
        meta,
        cached=False,
        model_used=model_used,
        fallback_attempts=fallback_attempts,
    )


@router.put("/projects/{project_id}/pages/{page_number}/script", response_model=PdfPageOut)
def update_page_script(
    project_id: str,
    page_number: int,
    req: UpdateScriptRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    page, page_count = _get_or_extract_page(db, current_user.id, project.id, page_number, commit=False)
    page.narration_script = req.narration_script.strip()
    page.status = "script_ready"
    if req.invalidate_audio:
        page.audio_url = None
        page.duration_sec = None

    meta = _upsert_page_meta_segment(
        db,
        project.id,
        page_number,
        emotion_style=req.emotion_style,
        voice_id=req.voice_id,
    )
    db.commit()
    db.refresh(page)
    return _to_page_out(project.id, page_count, page, meta, cached=bool(page.audio_url))


@router.post("/projects/{project_id}/pages/{page_number}/narrate", response_model=PdfPageOut)
async def narrate_pdf_page(
    project_id: str,
    page_number: int,
    req: NarratePageRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    page, page_count = _get_or_extract_page(db, current_user.id, project.id, page_number, commit=False)
    meta = _get_page_meta_segment(db, project.id, page_number)

    if page.audio_url and not req.force_regenerate:
        try:
            storage_service.get_audio_path(current_user.id, project.id, page_number)
            return _to_page_out(project.id, page_count, page, meta, cached=True)
        except HTTPException:
            pass

    integ = _get_user_integration(db, current_user)
    provider = req.provider or (integ.preferred_tts_provider if integ else "deepgram_flux")
    if provider not in ("gemini_tts", "deepgram_flux"):
        provider = "deepgram_flux"

    gemini_key = decrypt_secret(integ.gemini_key_encrypted) if integ and integ.gemini_key_encrypted else None
    deepgram_key = decrypt_secret(integ.deepgram_key_encrypted) if integ and integ.deepgram_key_encrypted else None

    if provider == "gemini_tts" and not gemini_key:
        raise HTTPException(status_code=400, detail="Gemini API key is required for Gemini TTS.")
    if provider == "deepgram_flux" and not deepgram_key:
        raise HTTPException(status_code=400, detail="Deepgram API key is required for Deepgram Flux TTS.")

    script = (page.narration_script or "").strip()
    emotion_style = req.emotion_style or "warm, clear, engaging audiobook narrator"
    if not script:
        raw_text = (page.raw_text or "").strip()
        image_based = pdf_service.is_page_image_based(raw_text)
        if gemini_key:
            page_jpeg = None
            if image_based:
                pdf_path = storage_service.get_pdf_path(current_user.id, project.id)
                page_jpeg = pdf_service.render_page_jpeg(pdf_path, page_number, max_long_side=1280, quality=80)
            try:
                script, auto_style, _, auto_model, _ = await gemini_service.prepare_page_narration(
                    api_key=gemini_key,
                    raw_text=raw_text,
                    mode="auto",
                    emotional_cues=req.emotional_cues,
                    tone_hint=req.emotion_style,
                    page_image_bytes=page_jpeg,
                )
                if not req.emotion_style:
                    emotion_style = auto_style
                page.narration_script = script
                _add_usage_log(db, current_user.id, "gemini", f"pdf_script:{auto_model}", len(raw_text), "success")
            except HTTPException:
                script = raw_text
        else:
            script = raw_text

    if not script:
        raise HTTPException(status_code=400, detail="Page has no text to narrate.")

    voice_id = req.voice_id or (meta.voice_id if meta else None) or (
        "Kore" if provider == "gemini_tts" else deepgram_service.DEFAULT_FLUX_VOICE
    )
    usage_provider = "gemini" if provider == "gemini_tts" else "deepgram"
    usage_op = "pdf_narrate_gemini_tts" if provider == "gemini_tts" else "pdf_narrate_deepgram_flux"

    try:
        if provider == "gemini_tts":
            wav_bytes, duration_sec = gemini_service.synthesize_gemini_tts(
                api_key=gemini_key or "",
                script=script,
                voice_id=voice_id,
                emotion_style=emotion_style,
                model=req.model or gemini_service.DEFAULT_TTS_MODEL,
            )
        else:
            wav_bytes, duration_sec = await deepgram_service.synthesize_deepgram_flux(
                api_key=deepgram_key or "",
                script=script,
                voice_id=voice_id,
                speed=req.speed,
                expressivity=req.expressivity,
            )
    except HTTPException:
        _add_usage_log(db, current_user.id, usage_provider, usage_op, len(script), "failed")
        db.commit()
        raise

    storage_key = storage_service.save_page_audio(current_user.id, project.id, page_number, wav_bytes)
    page.audio_url = storage_key
    page.duration_sec = duration_sec
    page.status = "audio_ready"
    meta = _upsert_page_meta_segment(
        db,
        project.id,
        page_number,
        emotion_style=emotion_style,
        voice_id=voice_id,
    )
    _add_usage_log(db, current_user.id, usage_provider, usage_op, len(script), "success")
    db.commit()
    db.refresh(page)
    return _to_page_out(project.id, page_count, page, meta, cached=False)


@router.get("/projects/{project_id}/pages/{page_number}/audio", response_model=None)
def stream_page_audio(
    project_id: str,
    page_number: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    project = _get_user_pdf_project(db, current_user, project_id)
    audio_path = storage_service.get_audio_path(current_user.id, project.id, page_number)
    raw = audio_path.read_bytes()
    repaired, _ = gemini_service.ensure_wav_bytes(raw)
    if repaired != raw:
        audio_path.write_bytes(repaired)
    return FileResponse(
        path=str(audio_path),
        media_type="audio/wav",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "no-store"},
    )
