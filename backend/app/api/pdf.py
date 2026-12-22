"""Split-Screen PDF Narration & Video Pipeline API endpoints."""

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal, get_db
from app.core.security import get_verified_user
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
    PdfProjectSummaryOut,
    PdfVoicesOut,
    PrepareScriptRequest,
    RegeneratePageRequest,
    ToggleSkipPageRequest,
    UpdateScriptRequest,
    VoiceOptionOut,
)
from app.services import colab_worker_service, deepgram_service, gemini_service, pdf_service, storage_service, video_service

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
        seg.emotion_style = emotion_style
    if voice_id is not None:
        seg.voice_id = voice_id
    if last_prompt is not None:
        seg.source_text = last_prompt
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

    return PdfJobStatusOut(
        project_id=project.id,
        state=state["state"],
        stage=state["stage"],
        current_page=state["current_page"],
        total_pages=state["total_pages"],
        start_page=start_p,
        end_page=end_p,
        percent=state["percent"],
        model_used=state.get("model_used"),
        video_ready=video_ready,
        video_stale=bool(state.get("video_stale", False)),
        video_duration_sec=state.get("video_duration_sec"),
        video_updated_at=state.get("video_updated_at"),
        error=state.get("error"),
        doc_profile=_to_profile_summary(
            state.get("doc_profile") or storage_service.load_doc_profile(user.id, project.id)
        ),
        pages=page_items,
    )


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
            samples = pdf_service.sample_pdf_pages_for_profile(pdf_path, start_page, end_page)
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
        page_ctx: dict[int, dict[str, Any]] = {}
        for page_num in page_nums:
            page, _ = _get_or_extract_page(db, user_id, project_id, page_num, commit=False)
            meta = _get_page_meta_segment(db, project_id, page_num)
            m = _decode_page_meta(meta)
            user_skipped = page_num in skip_page_set
            _, _, is_spread = pdf_service.get_page_layout_info(pdf_path, page_num)
            page_jpeg = pdf_service.render_page_jpeg(pdf_path, page_num, max_long_side=1152, quality=80)
            page_ctx[page_num] = {
                "page": page,
                "raw_text": (page.raw_text or "").strip(),
                "jpeg": page_jpeg,
                "is_double_spread": is_spread,
                "script": "" if user_skipped else (page.narration_script or "").strip(),
                "model_used": m["model_used"],
                "status": "skipped" if user_skipped else page.status,
                "skipped": True if user_skipped else (m["skipped"] or page.status == "skipped"),
                "skip_reason": "user_skip" if user_skipped else m["skip_reason"],
                "user_skipped": user_skipped,
                "dg_breaks_applied": m["dg_breaks_applied"],
                "audio_rebuilt": False,
            }

        # ── STAGE 1: ALL Scripts Together (Parallel, Semaphore=3) ──
        stage1_done = 0
        state["stage"] = f"Stage 1/3 — Generating all scripts (0/{total} done)"
        state["percent"] = 6
        sem_stage1 = asyncio.Semaphore(3)

        async def _stage1_one(pno: int) -> None:
            nonlocal stage1_done
            ctx = page_ctx[pno]
            if ctx["user_skipped"] or (not force_regenerate and (ctx["script"] or ctx["skipped"])):
                stage1_done += 1
                state["current_page"] = pno
                state["stage"] = f"Stage 1/3 — Generating all scripts ({stage1_done}/{total} done)"
                state["percent"] = 6 + int((stage1_done / total) * 29)
                return

            async with sem_stage1:
                raw_text = ctx["raw_text"]
                image_based = pdf_service.is_page_image_based(raw_text)
                eff_doc_type = str(doc_profile.get("doc_type", "mixed_other"))
                send_img = ctx["jpeg"] if (
                    eff_doc_type in ("manga_comic", "business_slides", "other_custom", "educational_textbook", "research_report", "notes_study")
                    or mode == "manga"
                    or image_based
                ) else None
                try:
                    script, _, res_status, model_used, _ = await gemini_service.prepare_page_narration(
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
                    )
                    ctx["script"] = script
                    ctx["status"] = res_status
                    ctx["model_used"] = model_used
                    if res_status == "skipped":
                        ctx["skipped"] = True
                        ctx["skip_reason"] = "Copyright / pure-credits page skipped automatically"
                    else:
                        ctx["skipped"] = False
                        ctx["skip_reason"] = None
                    ctx["usage_ok"] = True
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
                finally:
                    stage1_done += 1
                    state["current_page"] = pno
                    state["stage"] = f"Stage 1/3 — Generating all scripts ({stage1_done}/{total} done)"
                    state["percent"] = 5 + int((stage1_done / total) * 30)

        await asyncio.gather(*(_stage1_one(pno) for pno in page_nums))

        for pno in page_nums:
            ctx = page_ctx[pno]
            pg: PdfPage = ctx["page"]
            pg.narration_script = ctx["script"]
            pg.status = ctx["status"]
            if ctx.get("model_used"):
                state["model_used"] = ctx["model_used"]
            if "usage_ok" in ctx:
                _add_usage_log(
                    db,
                    user_id,
                    "gemini",
                    f"pdf_script:{ctx.get('model_used') or 'failed'}",
                    len(ctx["raw_text"]),
                    "success" if ctx["usage_ok"] else "failed",
                )
            _upsert_page_meta_segment(
                db,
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
        db.commit()

        # All-pages-skipped guard: ensure at least 1 page produces a brief bridge clip
        if all(page_ctx[pno].get("skipped") or page_ctx[pno]["status"] in ("skipped", "no_content", "skipped_reader_failed") for pno in page_nums):
            first_pno = page_nums[0]
            first_ctx = page_ctx[first_pno]
            bridge_text = "This section only contains credits or front-matter, with no main content to narrate here."
            first_ctx["script"] = bridge_text
            first_ctx["status"] = "script_ready"
            first_ctx["skipped"] = False
            first_ctx["skip_reason"] = None
            first_ctx["page"].narration_script = bridge_text
            first_ctx["page"].status = "script_ready"
            _upsert_page_meta_segment(
                db,
                project_id,
                first_pno,
                emotion_style=_encode_page_meta(first_ctx.get("model_used"), expressivity, speed, skipped=False),
                voice_id=voice_id,
            )
            db.commit()

        # ── STAGE 2: ALL Audio Narrations Together (Parallel, Semaphore=3 for cloud / 1 for GPU) ──
        stage2_done = 0
        state["stage"] = f"Stage 2/3 — Generating all voices (0/{total} done)"
        state["percent"] = 38
        sem_stage2 = asyncio.Semaphore(1 if tts_engine == "colab_indextts" else 3)

        async def _stage2_one(pno: int) -> None:
            nonlocal stage2_done
            ctx = page_ctx[pno]
            script = (ctx["script"] or "").strip()
            if ctx.get("skipped") or not script or ctx["status"] in ("skipped", "no_content", "skipped_reader_failed"):
                ctx["wav_path"] = None
                stage2_done += 1
                state["current_page"] = pno
                state["stage"] = f"Stage 2/3 — Generating all voices ({stage2_done}/{total} done)"
                state["percent"] = 38 + int((stage2_done / total) * 32)
                return

            try:
                existing_wav: Optional[Path] = storage_service.get_audio_path(user_id, project_id, pno)
            except HTTPException:
                existing_wav = None

            if not force_regenerate and existing_wav is not None:
                ctx["wav_path"] = existing_wav
                stage2_done += 1
                state["current_page"] = pno
                state["stage"] = f"Stage 2/3 — Generating all voices ({stage2_done}/{total} done)"
                state["percent"] = 38 + int((stage2_done / total) * 32)
                return

            async with sem_stage2:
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
                storage_key = storage_service.save_page_audio(user_id, project_id, pno, wav_bytes)
                ctx["audio_key"] = storage_key
                ctx["duration_sec"] = dur_sec
                ctx["wav_path"] = storage_service.get_audio_path(user_id, project_id, pno)
                ctx["audio_rebuilt"] = True
                try:
                    ctx["dg_breaks_applied"] = int(dg_meta.get("dg-breaks-applied") or 0)
                except ValueError:
                    ctx["dg_breaks_applied"] = 0
                stage2_done += 1
                state["current_page"] = pno
                state["stage"] = f"Stage 2/3 — Generating all voices ({stage2_done}/{total} done)"
                state["percent"] = 38 + int((stage2_done / total) * 32)

        await asyncio.gather(*(_stage2_one(pno) for pno in page_nums))

        for pno in page_nums:
            ctx = page_ctx[pno]
            if ctx.get("audio_rebuilt"):
                pg = ctx["page"]
                pg.audio_url = ctx["audio_key"]
                pg.duration_sec = ctx["duration_sec"]
                pg.status = "audio_ready"
                _add_usage_log(
                    db,
                    user_id,
                    "indextts" if tts_engine == "colab_indextts" else "deepgram",
                    "pdf_narrate_indextts" if tts_engine == "colab_indextts" else "pdf_narrate_deepgram_flux",
                    len(ctx["script"]),
                    "success",
                )
                _upsert_page_meta_segment(
                    db,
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
                )
        db.commit()

        # ── STAGE 3: Build Non-Skipped Clips (Parallel, Semaphore=2) & Combine ──
        active_pages = [pno for pno in page_nums if not page_ctx[pno].get("skipped")]
        if not active_pages:
            active_pages = [page_nums[0]]

        state["stage"] = "Stage 3/3 — Building clips & combining final video"
        state["percent"] = 72
        sem_stage3 = asyncio.Semaphore(2)
        clip_paths_by_page: dict[int, Path] = {}

        async def _stage3_one(pno: int) -> None:
            ctx = page_ctx[pno]
            clip_path = storage_service.get_page_clip_path(user_id, project_id, pno, must_exist=False)
            if force_regenerate or ctx.get("audio_rebuilt") or not clip_path.is_file():
                async with sem_stage3:
                    clip_dur = await video_service.build_page_clip(
                        ctx["jpeg"], ctx.get("wav_path"), clip_path, work_dir
                    )
                    if not ctx["page"].duration_sec:
                        ctx["page"].duration_sec = clip_dur
            clip_paths_by_page[pno] = clip_path

        await asyncio.gather(*(_stage3_one(pno) for pno in active_pages))
        db.commit()

        ordered_clips = [clip_paths_by_page[pno] for pno in active_pages]
        final_path = storage_service.get_final_video_path(user_id, project_id, must_exist=False)
        total_dur = await video_service.concat_page_clips(ordered_clips, final_path, work_dir)

        state["state"] = "completed"
        state["stage"] = "Video ready"
        state["percent"] = 100
        state["video_stale"] = False
        state["video_duration_sec"] = total_dur
        state["video_updated_at"] = datetime.now(timezone.utc)
        state["error"] = None
    except Exception as exc:
        err_msg = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc!r}"
        print(f"[VIDEO_JOB] project={project_id} failed: {err_msg}", flush=True)
        state["state"] = "failed"
        state["stage"] = "Failed"
        state["error"] = str(err_msg)
    finally:
        _close_bg_session(db, gen)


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
        _close_bg_session(db, gen)


@router.get("/voices", response_model=PdfVoicesOut)
def get_pdf_voices(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
) -> PdfProjectSummaryOut:
    data = await file.read()
    page_count, meta_title = pdf_service.validate_and_inspect_pdf(data)

    clean_title = (title or "").strip()
    if not clean_title:
        clean_title = meta_title or (file.filename or "Untitled PDF").rsplit(".", 1)[0]
    clean_title = clean_title[:255] or "Untitled PDF"

    project = Project(
        user_id=current_user.id,
        type="pdf_narration",
        title=clean_title,
        status="ready",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    storage_key = storage_service.save_pdf(current_user.id, project.id, data)
    project.source_file_url = storage_key
    db.commit()
    db.refresh(project)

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
    current_user: User = Depends(get_verified_user),
) -> list[PdfProjectSummaryOut]:
    projects = (
        db.query(Project)
        .filter(Project.user_id == current_user.id, Project.type == "pdf_narration")
        .order_by(Project.created_at.desc())
        .all()
    )
    out: list[PdfProjectSummaryOut] = []
    for p in projects:
        try:
            pdf_path = storage_service.get_pdf_path(current_user.id, p.id)
            page_count = pdf_service.get_pdf_page_count(pdf_path)
        except HTTPException:
            page_count = 0
        gen_count = (
            db.query(PdfPage)
            .filter(PdfPage.project_id == p.id, PdfPage.audio_url.is_not(None))
            .count()
        )
        out.append(
            PdfProjectSummaryOut(
                id=p.id,
                title=p.title,
                status=p.status,
                page_count=page_count,
                generated_pages_count=gen_count,
                created_at=p.created_at,
            )
        )
    return out


@router.get("/projects/{project_id}", response_model=PdfProjectDetailOut)
def get_pdf_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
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


@router.delete("/projects/{project_id}")
def delete_pdf_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
            "stage": "Profiling document...",
            "current_page": start_p,
            "total_pages": end_p - start_p + 1,
            "start_page": start_p,
            "end_page": end_p,
            "percent": 1,
            "error": None,
        }
    )

    task = asyncio.create_task(
        _run_generate_video_job(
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
        )
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return _build_status_out(db, current_user, project, page_count)


@router.get("/projects/{project_id}/status", response_model=PdfJobStatusOut)
def get_project_status(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
            "stage": "Rebuilding final MP4 from clips...",
            "percent": 25,
            "error": None,
        }
    )

    task = asyncio.create_task(
        _run_rebuild_video_job(request.app.dependency_overrides, current_user.id, project.id, start_p, end_p)
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return _build_status_out(db, current_user, project, page_count)


@router.get("/projects/{project_id}/file", response_model=None)
def stream_pdf_file(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
    current_user: User = Depends(get_verified_user),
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
