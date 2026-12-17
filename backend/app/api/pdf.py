"""Split-Screen PDF Narration Reader API endpoints."""

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.crypto import decrypt_secret
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.entities import PdfPage, Project, ScriptSegment, UsageLog, User, UserIntegration
from app.schemas.pdf import (
    NarratePageRequest,
    PdfPageOut,
    PdfPageSummaryOut,
    PdfProjectDetailOut,
    PdfProjectSummaryOut,
    PdfVoicesOut,
    PrepareScriptRequest,
    UpdateScriptRequest,
    VoiceOptionOut,
)
from app.services import deepgram_service, gemini_service, pdf_service, storage_service

router = APIRouter(prefix="/api/pdf", tags=["pdf"])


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
) -> ScriptSegment:
    """Persist per-page emotion_style and voice_id in script_segments without altering Neon's 6-table schema."""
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
    return seg


def _audio_endpoint_url(project_id: str, page_number: int) -> str:
    return f"/api/pdf/projects/{project_id}/pages/{page_number}/audio"


def _to_page_out(
    project_id: str,
    page_count: int,
    page: PdfPage,
    meta: Optional[ScriptSegment],
    cached: bool = False,
) -> PdfPageOut:
    return PdfPageOut(
        project_id=project_id,
        page_number=page.page_number,
        page_count=page_count,
        raw_text=page.raw_text or "",
        narration_script=page.narration_script,
        emotion_style=meta.emotion_style if meta else None,
        voice_id=meta.voice_id if meta else None,
        audio_url=_audio_endpoint_url(project_id, page.page_number) if page.audio_url else None,
        duration_sec=page.duration_sec,
        status=page.status,
        cached=cached,
    )


def _get_or_extract_page(db: Session, user: User, project: Project, page_number: int) -> tuple[PdfPage, int]:
    pdf_path = storage_service.get_pdf_path(user.id, project.id)
    page_count = pdf_service.get_pdf_page_count(pdf_path)
    if page_number < 1 or page_number > page_count:
        raise HTTPException(status_code=404, detail=f"Page {page_number} out of range (1..{page_count}).")

    page = (
        db.query(PdfPage)
        .filter(PdfPage.project_id == project.id, PdfPage.page_number == page_number)
        .first()
    )
    if page is None or page.raw_text is None:
        raw_text, page_count, _ = pdf_service.extract_page_text(pdf_path, page_number)
        if page is None:
            page = PdfPage(
                project_id=project.id,
                page_number=page_number,
                raw_text=raw_text,
                status="extracted",
            )
            db.add(page)
        else:
            page.raw_text = raw_text
            if page.status == "pending":
                page.status = "extracted"
        db.commit()
        db.refresh(page)
    return page, page_count


def _log_usage(db: Session, user_id: str, provider: str, operation: str, units: float, status: str) -> None:
    db.add(
        UsageLog(
            user_id=user_id,
            provider=provider,
            operation=operation,
            chars_or_seconds=float(units),
            status=status,
        )
    )
    db.commit()


@router.get("/voices", response_model=PdfVoicesOut)
def get_pdf_voices(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfVoicesOut:
    integ = _get_user_integration(db, current_user)
    preferred = integ.preferred_tts_provider if integ else "gemini_tts"
    return PdfVoicesOut(
        preferred_tts_provider=preferred,
        gemini_models=list(gemini_service.ALLOWED_TTS_MODELS),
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
    current_user: User = Depends(get_current_user),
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


@router.delete("/projects/{project_id}")
def delete_pdf_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, bool]:
    project = _get_user_pdf_project(db, current_user, project_id)
    storage_service.delete_project_files(current_user.id, project.id)
    db.delete(project)
    db.commit()
    return {"deleted": True}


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
    page, page_count = _get_or_extract_page(db, current_user, project, page_number)
    meta = _get_page_meta_segment(db, project.id, page_number)
    return _to_page_out(project.id, page_count, page, meta, cached=bool(page.audio_url))


@router.post("/projects/{project_id}/pages/{page_number}/script", response_model=PdfPageOut)
def prepare_page_script(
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

    page, page_count = _get_or_extract_page(db, current_user, project, page_number)
    raw_text = page.raw_text or ""

    try:
        script, emotion_style = gemini_service.clean_page_for_narration(
            api_key=gemini_key,
            raw_text=raw_text,
            emotional_cues=req.emotional_cues,
            tone_hint=req.tone_hint,
        )
    except HTTPException:
        _log_usage(db, current_user.id, "gemini", "pdf_script_clean", len(raw_text), "failed")
        raise

    page.narration_script = script
    page.status = "script_ready"
    meta = _upsert_page_meta_segment(db, project.id, page_number, emotion_style=emotion_style)
    db.commit()
    db.refresh(page)
    _log_usage(db, current_user.id, "gemini", "pdf_script_clean", len(raw_text), "success")
    return _to_page_out(project.id, page_count, page, meta, cached=False)


@router.put("/projects/{project_id}/pages/{page_number}/script", response_model=PdfPageOut)
def update_page_script(
    project_id: str,
    page_number: int,
    req: UpdateScriptRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PdfPageOut:
    project = _get_user_pdf_project(db, current_user, project_id)
    page, page_count = _get_or_extract_page(db, current_user, project, page_number)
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
    page, page_count = _get_or_extract_page(db, current_user, project, page_number)
    meta = _get_page_meta_segment(db, project.id, page_number)

    # Return cached audio immediately if available and regeneration is not requested
    if page.audio_url and not req.force_regenerate:
        try:
            storage_service.get_audio_path(current_user.id, project.id, page_number)
            return _to_page_out(project.id, page_count, page, meta, cached=True)
        except HTTPException:
            pass

    integ = _get_user_integration(db, current_user)
    provider = req.provider or (integ.preferred_tts_provider if integ else "gemini_tts")
    if provider not in ("gemini_tts", "deepgram_flux"):
        provider = "gemini_tts"

    gemini_key = decrypt_secret(integ.gemini_key_encrypted) if integ and integ.gemini_key_encrypted else None
    deepgram_key = decrypt_secret(integ.deepgram_key_encrypted) if integ and integ.deepgram_key_encrypted else None

    if provider == "gemini_tts" and not gemini_key:
        raise HTTPException(status_code=400, detail="Gemini API key is required for Gemini TTS.")
    if provider == "deepgram_flux" and not deepgram_key:
        raise HTTPException(status_code=400, detail="Deepgram API key is required for Deepgram Flux TTS.")

    # Auto-prepare narration script if empty and Gemini key is present; else use raw text
    script = (page.narration_script or "").strip()
    emotion_style = req.emotion_style or (meta.emotion_style if meta else None) or "warm, clear, engaging audiobook narrator"
    if not script:
        raw_text = (page.raw_text or "").strip()
        if gemini_key and raw_text:
            try:
                script, auto_style = gemini_service.clean_page_for_narration(
                    api_key=gemini_key,
                    raw_text=raw_text,
                    emotional_cues=req.emotional_cues,
                    tone_hint=req.emotion_style,
                )
                if not req.emotion_style:
                    emotion_style = auto_style
                page.narration_script = script
                _log_usage(db, current_user.id, "gemini", "pdf_script_clean", len(raw_text), "success")
            except HTTPException:
                script = raw_text
        else:
            script = raw_text

    if not script:
        raise HTTPException(status_code=400, detail="Page has no text to narrate.")

    voice_id = req.voice_id or (meta.voice_id if meta else None) or (
        "Kore" if provider == "gemini_tts" else "flux-haley-en"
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
        _log_usage(db, current_user.id, usage_provider, usage_op, len(script), "failed")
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
    db.commit()
    db.refresh(page)

    _log_usage(db, current_user.id, usage_provider, usage_op, len(script), "success")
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
    return FileResponse(path=str(audio_path), media_type="audio/wav")
