"""Phase 5 Video Dubbing Studio API routes (4-stage parallel pipeline + Range streaming)."""

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal, get_db
from app.core.security import get_verified_user
from app.models.entities import Project, ScriptSegment, UsageLog, User, UserIntegration
from app.schemas.video import (
    GenerateDubRequest,
    RegenerateSegmentRequest,
    SpeakerProfileOut,
    VideoJobStatusOut,
    VideoProjectSummaryOut,
    VideoSegmentOut,
)
from app.services import colab_worker_service, deepgram_service, dubbing_service, pocket_tts_service, separation_service, storage_service, video_service

router = APIRouter(prefix="/api/video", tags=["video"])

MAX_VIDEO_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
_VIDEO_JOBS: dict[str, dict[str, Any]] = {}
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _open_bg_session(app_overrides: dict[Any, Any]) -> tuple[Session, Optional[Any]]:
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


def _get_user_video_project(db: Session, user: User, project_id: str) -> Project:
    proj = (
        db.query(Project)
        .filter(Project.id == project_id, Project.user_id == user.id, Project.type == "video_dub")
        .first()
    )
    if proj is None:
        raise HTTPException(status_code=404, detail="Video dubbing project not found.")
    return proj


def _get_job_state(project_id: str, user_id: str) -> dict[str, Any]:
    state = _VIDEO_JOBS.get(project_id)
    if state is None:
        final_path = storage_service.get_final_dubbed_video_path(user_id, project_id, must_exist=False)
        ready = final_path.is_file()
        meta = storage_service.load_video_meta(user_id, project_id) or {}
        state = {
            "state": "completed" if ready else "idle",
            "stage": "ready" if ready else "idle",
            "percent": 100 if ready else 0,
            "current_step": 0,
            "total_steps": 0,
            "target_language": meta.get("target_language", "EN"),
            "tts_engine": meta.get("tts_engine", "cloud_deepgram"),
            "bg_volume": float(meta.get("bg_volume", 0.12)),
            "video_stale": False,
            "video_duration_sec": video_service.probe_media_duration(final_path) if ready else None,
            "speaker_map": meta.get("speaker_map", {}),
            "speaker_profiles": meta.get("speaker_profiles", {}),
            "warning": meta.get("warning"),
            "error": None,
        }
        _VIDEO_JOBS[project_id] = state
    return state


def _add_usage(db: Session, user_id: str, provider: str, op: str, amount: float, status: str = "success") -> None:
    db.add(UsageLog(user_id=user_id, provider=provider, operation=op, chars_or_seconds=float(amount), status=status))


def _build_status_out(db: Session, user: User, project: Project) -> VideoJobStatusOut:
    state = _get_job_state(project.id, user.id)
    final_path = storage_service.get_final_dubbed_video_path(user.id, project.id, must_exist=False)
    video_ready = final_path.is_file()
    segs = (
        db.query(ScriptSegment)
        .filter(ScriptSegment.project_id == project.id)
        .order_by(ScriptSegment.page_or_chunk.asc())
        .all()
    )
    meta = storage_service.load_video_meta(user.id, project.id) or {}
    seg_telem = meta.get("seg_telemetry") or {}
    seg_items = []
    for s in segs:
        det_lang = None
        det_langs: list[str] = []
        if s.emotion_style and s.emotion_style.startswith("{"):
            try:
                es = json.loads(s.emotion_style)
                det_lang = es.get("detected_language")
                det_langs = es.get("detected_languages") or ([det_lang] if det_lang else [])
            except Exception:
                pass
        tm = seg_telem.get(str(s.page_or_chunk)) or {}
        seg_items.append(
            VideoSegmentOut(
                id=s.id,
                index=s.page_or_chunk,
                speaker_label=s.speaker_label,
                voice_id=s.voice_id,
                start_sec=float(s.start_sec or 0.0),
                end_sec=float(s.end_sec or 0.0),
                source_text=s.source_text or "",
                adapted_text=s.adapted_text or "",
                detected_language=det_lang,
                detected_languages=tm.get("detected_languages") or det_langs,
                orig_rms_db=tm.get("orig_rms_db"),
                dub_rms_db_after=tm.get("dub_rms_db_after"),
                gain_db=tm.get("gain_db"),
                distance_eq=bool(tm.get("distance_eq", False)),
                atempo=tm.get("atempo"),
                has_audio=bool(s.audio_url),
            )
        )
    raw_profiles = state.get("speaker_profiles") or {}
    profiles_out = {
        k: SpeakerProfileOut(**v) for k, v in raw_profiles.items() if isinstance(v, dict)
    }
    return VideoJobStatusOut(
        project_id=project.id,
        state=state["state"],
        stage=state["stage"],
        percent=state["percent"],
        current_step=state["current_step"],
        total_steps=state["total_steps"],
        target_language=state["target_language"],
        tts_engine=state["tts_engine"],
        bg_volume=float(state["bg_volume"]),
        video_ready=video_ready,
        video_stale=bool(state.get("video_stale", False)),
        video_duration_sec=state.get("video_duration_sec"),
        speaker_map=state.get("speaker_map") or {},
        speaker_profiles=profiles_out,
        warning=state.get("warning"),
        error=state.get("error"),
        segments=seg_items,
    )


async def _run_video_dub_job(
    app_overrides: dict[Any, Any],
    user_id: str,
    project_id: str,
    target_language: str,
    tts_engine: str,
    bg_volume: float,
    tone_brief: Optional[str],
    force_regenerate: bool,
    gemini_key: str,
    deepgram_key: str,
    worker_url: Optional[str],
    worker_token: Optional[str],
) -> None:
    db, gen = _open_bg_session(app_overrides)
    state = _VIDEO_JOBS[project_id]
    try:
        source_video = storage_service.get_source_video_path(user_id, project_id)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)
        meta = storage_service.load_video_meta(user_id, project_id) or {}
        has_source_audio = bool(meta.get("has_audio", True))

        # ── STAGE 0/1: Zero-Bleed Local Stem Separation + Multilingual Nova-3 STT ──
        state["stage"] = "Stage 1/4 — Separating vocals/BGM & diarizing speakers..."
        state["percent"] = 8
        source_44k_wav = storage_service.get_source_44k_path(user_id, project_id)
        vocals_44k_wav = storage_service.get_vocals_stem_path(user_id, project_id)
        no_vocals_44k_wav = storage_service.get_no_vocals_stem_path(user_id, project_id)
        stt_wav = storage_service.get_stt_audio_path(user_id, project_id)
        if not vocals_44k_wav.is_file() or not no_vocals_44k_wav.is_file() or not stt_wav.is_file() or force_regenerate:
            await asyncio.to_thread(separation_service.extract_44k_stereo_audio, source_video, source_44k_wav)
            await asyncio.to_thread(
                separation_service.separate_vocals_and_bgm,
                source_44k_wav,
                vocals_44k_wav,
                no_vocals_44k_wav,
            )
            await asyncio.to_thread(separation_service.prepare_stt_vocals_16k, vocals_44k_wav, stt_wav)

        existing_segs = (
            db.query(ScriptSegment)
            .filter(ScriptSegment.project_id == project_id)
            .order_by(ScriptSegment.page_or_chunk.asc())
            .all()
        )
        if existing_segs and not force_regenerate:
            utterances = []
            for s in existing_segs:
                det_l = "en"
                det_ls = ["en"]
                if s.emotion_style and s.emotion_style.startswith("{"):
                    try:
                        es = json.loads(s.emotion_style)
                        det_l = es.get("detected_language") or "en"
                        det_ls = es.get("detected_languages") or [det_l]
                    except Exception:
                        pass
                utterances.append(
                    {
                        "index": s.page_or_chunk,
                        "start": float(s.start_sec or 0.0),
                        "end": float(s.end_sec or 1.0),
                        "speaker": int(s.speaker_label.split()[-1]) if s.speaker_label.split()[-1].isdigit() else 0,
                        "speaker_label": s.speaker_label,
                        "source_text": s.source_text or "",
                        "detected_language": det_l,
                        "detected_languages": det_ls,
                    }
                )
        else:
            wav_bytes = stt_wav.read_bytes()
            utterances = await dubbing_service.transcribe_deepgram_nova3(deepgram_key, wav_bytes)
            if not utterances:
                raise HTTPException(status_code=400, detail="No spoken dialogue detected in uploaded video.")
            dur_s = float(meta.get("duration_sec") or 10.0)
            _add_usage(db, user_id, "deepgram", "video_stt_nova3", dur_s, "success")
            db.query(ScriptSegment).filter(ScriptSegment.project_id == project_id).delete()
            db.commit()

        # Snap segment starts gently (+-150ms) to local RMS vocal onset on isolated vocals
        utterances = await asyncio.to_thread(
            dubbing_service.snap_segments_to_vocal_onset,
            stt_wav,
            utterances,
        )

        # Estimate per-speaker F0 pitch from isolated 16k vocals & measure exact per-segment dB
        speaker_profiles = await asyncio.to_thread(
            dubbing_service.estimate_speaker_f0_and_assign_voices,
            stt_wav,
            utterances,
        )
        orig_rms_dbs, clip_ref_db = await asyncio.to_thread(
            dubbing_service.compute_segment_orig_rms_db,
            stt_wav,
            utterances,
        )

        # Slice 4-10s speaker reference clips from 44.1kHz isolated vocals for optional IndexTTS-2.5
        speaker_refs = await asyncio.to_thread(
            dubbing_service.extract_speaker_reference_clips,
            vocals_44k_wav,
            utterances,
            lambda spk_idx: storage_service.get_speaker_ref_path(user_id, project_id, spk_idx),
        )
        speaker_map: dict[str, str] = {}
        for lbl, prof in speaker_profiles.items():
            if tts_engine == "colab_indextts":
                speaker_map[lbl] = "indextts-cloned"
                prof["voice_id"] = "indextts-cloned"
            else:
                speaker_map[lbl] = prof["voice_id"]
        state["speaker_map"] = speaker_map
        state["speaker_profiles"] = speaker_profiles

        # ── STAGE 2: Linguistic Gender Confirmation + Context-Aware Translation (Batched, 20 lines/call) ──
        total = len(utterances)
        state["total_steps"] = total
        state["current_step"] = 0
        state["stage"] = f"Stage 2/4 — Confirming voices & adapting {total} lines to {target_language}..."
        state["percent"] = 25

        if tts_engine == "cloud_deepgram":
            speaker_profiles = await dubbing_service.confirm_speaker_genders_with_gemini(
                api_key=gemini_key,
                profiles=speaker_profiles,
                segments=utterances,
            )
            for lbl, prof in speaker_profiles.items():
                speaker_map[lbl] = prof["voice_id"]
            state["speaker_map"] = speaker_map
            state["speaker_profiles"] = speaker_profiles

        BATCH_SIZE = 20
        adapted_lines: list[str] = [""] * total
        for b_start in range(0, total, BATCH_SIZE):
            b_end = min(total, b_start + BATCH_SIZE)
            batch_res = await dubbing_service.adapt_dubbing_batch(
                api_key=gemini_key,
                items=utterances[b_start:b_end],
                target_language=target_language,
                tone_brief=tone_brief,
            )
            for offset, val in enumerate(batch_res):
                adapted_lines[b_start + offset] = val
            state["current_step"] = b_end
            state["percent"] = 25 + int((b_end / max(1, total)) * 25)
        _add_usage(db, user_id, "gemini", "video_dub_adapt", sum(len(x) for x in adapted_lines), "success")

        # ── STAGE 3: Dubbed Voice Generation ──
        state["current_step"] = 0
        effective_tts_engine = tts_engine
        if tts_engine == "local_pocket_tts":
            pt_status = await asyncio.to_thread(pocket_tts_service.check_pocket_tts_availability)
            if not pt_status["available"]:
                warn_msg = f"Local Pocket TTS unavailable ({pt_status['reason']}); falling back to Deepgram Flux. {pt_status['setup_hint']}"
                print(f"[POCKET_TTS] {warn_msg}", flush=True)
                state["warning"] = warn_msg
                effective_tts_engine = "cloud_deepgram"

        state["stage"] = (
            f"Stage 3/4 — Synthesizing {total} lines via "
            f"{'Colab IndexTTS-2.5' if effective_tts_engine == 'colab_indextts' else ('Local Pocket TTS' if effective_tts_engine == 'local_pocket_tts' else 'Deepgram Flux')}..."
        )
        state["percent"] = 52
        sem_s3 = asyncio.Semaphore(1 if effective_tts_engine in ("colab_indextts", "local_pocket_tts") else 3)
        done_s3 = 0
        seg_wav_paths: list[Path] = [storage_service.get_dub_segment_audio_path(user_id, project_id, i) for i in range(total)]

        if effective_tts_engine == "local_pocket_tts":
            pt_items = [
                {
                    "text": adapted_lines[i],
                    "ref_wav": speaker_refs.get(int(utterances[i]["speaker"])),
                    "out_wav": seg_wav_paths[i],
                }
                for i in range(total)
            ]
            await asyncio.to_thread(pocket_tts_service.synthesize_segments_pocket_tts, pt_items)
            state["current_step"] = total
            state["percent"] = 82
        else:
            async def _synth_one(i: int, utt: dict[str, Any]) -> None:
                nonlocal done_s3
                async with sem_s3:
                    line = adapted_lines[i]
                    voice_id = speaker_map[utt["speaker_label"]]
                    if effective_tts_engine == "colab_indextts":
                        ref_path = speaker_refs.get(int(utt["speaker"]))
                        ref_bytes = ref_path.read_bytes() if ref_path and ref_path.is_file() else None
                        wav_bytes, _ = await colab_worker_service.synthesize_indextts(
                            worker_url=worker_url or "",
                            worker_token=worker_token or "",
                            text=line,
                            lang=target_language,
                            speaker_wav_bytes=ref_bytes,
                        )
                    else:
                        wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
                            api_key=deepgram_key,
                            script=line,
                            voice_id=voice_id,
                            speed=1.0,
                            expressivity=0,
                            page_number=i + 1,
                        )
                    seg_wav_paths[i].write_bytes(wav_bytes)
                    done_s3 += 1
                    state["current_step"] = done_s3
                    state["percent"] = 52 + int((done_s3 / max(1, total)) * 30)

            await asyncio.gather(*(_synth_one(i, u) for i, u in enumerate(utterances)))
        _add_usage(
            db,
            user_id,
            "indextts" if tts_engine == "colab_indextts" else "deepgram",
            "video_dub_indextts" if tts_engine == "colab_indextts" else "video_dub_deepgram_flux",
            sum(len(x) for x in adapted_lines),
            "success",
        )

        # Save segments to SQLite/Postgres
        if existing_segs and not force_regenerate:
            for i, s in enumerate(existing_segs):
                s.voice_id = speaker_map[utterances[i]["speaker_label"]]
                s.adapted_text = adapted_lines[i]
                s.audio_url = str(seg_wav_paths[i])
        else:
            for i, utt in enumerate(utterances):
                db.add(
                    ScriptSegment(
                        project_id=project_id,
                        page_or_chunk=i,
                        speaker_label=utt["speaker_label"],
                        voice_id=speaker_map[utt["speaker_label"]],
                        emotion_style=json.dumps({
                            "detected_language": utt.get("detected_language", "en"),
                            "detected_languages": utt.get("detected_languages", [utt.get("detected_language", "en")]),
                        }),
                        start_sec=utt["start"],
                        end_sec=utt["end"],
                        source_text=utt["source_text"],
                        adapted_text=adapted_lines[i],
                        audio_url=str(seg_wav_paths[i]),
                    )
                )
        proj = db.query(Project).filter(Project.id == project_id).first()
        if proj:
            proj.status = "dubbed"
        db.commit()

        # ── STAGE 4: FFmpeg Timing Alignment & Final Video Mux ──
        state["stage"] = "Stage 4/4 — Aligning timing & muxing final dubbed MP4..."
        state["percent"] = 86
        final_out = storage_service.get_final_dubbed_video_path(user_id, project_id, must_exist=False)
        seg_items = [
            {
                "wav_path": str(seg_wav_paths[i]),
                "start_sec": utterances[i]["start"],
                "end_sec": utterances[i]["end"],
                "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
            }
            for i in range(total)
        ]
        final_dur = await asyncio.to_thread(
            dubbing_service.build_final_dubbed_video,
            source_video,
            seg_items,
            final_out,
            work_dir,
            bg_volume,
            has_source_audio,
            clip_ref_db,
            no_vocals_44k_wav,
        )

        seg_telemetry = {
            str(i): {
                "detected_languages": utterances[i].get("detected_languages", []),
                "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
                "dub_rms_db_after": seg_items[i].get("dub_rms_db_after"),
                "gain_db": seg_items[i].get("gain_db"),
                "distance_eq": bool(seg_items[i].get("distance_eq", False)),
                "atempo": seg_items[i].get("atempo", 1.0),
            }
            for i in range(total)
        }
        meta.update(
            {
                "target_language": target_language,
                "tts_engine": tts_engine,
                "bg_volume": bg_volume,
                "speaker_map": speaker_map,
                "speaker_profiles": speaker_profiles,
                "clip_ref_db": clip_ref_db,
                "seg_telemetry": seg_telemetry,
                "atempo_map": {str(i): seg_items[i].get("atempo", 1.0) for i in range(total)},
                "warning": state.get("warning"),
            }
        )
        storage_service.save_video_meta(user_id, project_id, meta)

        state["state"] = "completed"
        state["stage"] = "Dubbing complete"
        state["percent"] = 100
        state["video_stale"] = False
        state["video_duration_sec"] = final_dur
        state["error"] = None
    except Exception as exc:
        err_msg = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc!r}"
        print(f"[VIDEO_DUB] project={project_id} failed: {err_msg}", flush=True)
        state["state"] = "failed"
        state["stage"] = "Failed"
        state["error"] = str(err_msg)
    finally:
        _close_bg_session(db, gen)


async def _run_rebuild_dub_job(
    app_overrides: dict[Any, Any],
    user_id: str,
    project_id: str,
) -> None:
    db, gen = _open_bg_session(app_overrides)
    state = _VIDEO_JOBS[project_id]
    try:
        state["stage"] = "Re-muxing updated dubbed segments..."
        state["percent"] = 60
        source_video = storage_service.get_source_video_path(user_id, project_id)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)
        meta = storage_service.load_video_meta(user_id, project_id) or {}
        segs = (
            db.query(ScriptSegment)
            .filter(ScriptSegment.project_id == project_id)
            .order_by(ScriptSegment.page_or_chunk.asc())
            .all()
        )
        seg_telem = meta.get("seg_telemetry") or {}
        seg_items = [
            {
                "wav_path": str(storage_service.get_dub_segment_audio_path(user_id, project_id, s.page_or_chunk)),
                "start_sec": float(s.start_sec or 0.0),
                "end_sec": float(s.end_sec or 1.0),
                "orig_rms_db": (seg_telem.get(str(s.page_or_chunk)) or {}).get("orig_rms_db"),
            }
            for s in segs
        ]
        final_out = storage_service.get_final_dubbed_video_path(user_id, project_id, must_exist=False)
        final_dur = await asyncio.to_thread(
            dubbing_service.build_final_dubbed_video,
            source_video,
            seg_items,
            final_out,
            work_dir,
            float(state.get("bg_volume", 0.12)),
            bool(meta.get("has_audio", True)),
            meta.get("clip_ref_db"),
            storage_service.get_no_vocals_stem_path(user_id, project_id),
        )
        state["state"] = "completed"
        state["stage"] = "Dubbing complete"
        state["percent"] = 100
        state["video_stale"] = False
        state["video_duration_sec"] = final_dur
        state["error"] = None
    except Exception as exc:
        err_msg = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc!r}"
        state["state"] = "failed"
        state["stage"] = "Rebuild failed"
        state["error"] = str(err_msg)
    finally:
        _close_bg_session(db, gen)


@router.get("/projects", response_model=list[VideoProjectSummaryOut])
def list_video_projects(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> list[VideoProjectSummaryOut]:
    projects = (
        db.query(Project)
        .filter(Project.user_id == current_user.id, Project.type == "video_dub")
        .order_by(Project.created_at.desc())
        .all()
    )
    out: list[VideoProjectSummaryOut] = []
    for p in projects:
        meta = storage_service.load_video_meta(current_user.id, p.id) or {}
        final_ready = storage_service.get_final_dubbed_video_path(current_user.id, p.id, must_exist=False).is_file()
        seg_count = db.query(ScriptSegment).filter(ScriptSegment.project_id == p.id).count()
        out.append(
            VideoProjectSummaryOut(
                id=p.id,
                title=p.title,
                status=p.status,
                duration_sec=meta.get("duration_sec"),
                width=meta.get("width"),
                height=meta.get("height"),
                fps=meta.get("fps"),
                has_audio=bool(meta.get("has_audio", True)),
                video_ready=final_ready,
                segment_count=seg_count,
                created_at=p.created_at,
            )
        )
    return out


@router.post("/projects", response_model=VideoProjectSummaryOut)
async def upload_video_project(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> VideoProjectSummaryOut:
    filename = file.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Supported video formats: .mp4, .mov, .mkv, .webm.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(data) > MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Video file exceeds 100 MB limit.")

    clean_title = (title or Path(filename).stem).strip()[:255] or "Untitled Video"
    project = Project(user_id=current_user.id, type="video_dub", title=clean_title, status="uploaded")
    db.add(project)
    db.commit()
    db.refresh(project)

    storage_key = storage_service.save_source_video(current_user.id, project.id, ext, data)
    project.source_file_url = storage_key
    db.commit()

    video_path = storage_service.get_source_video_path(current_user.id, project.id)
    meta = await asyncio.to_thread(dubbing_service.probe_video_metadata, video_path)
    poster_path = storage_service.get_video_poster_path(current_user.id, project.id)
    await asyncio.to_thread(dubbing_service.generate_poster_jpeg, video_path, poster_path)
    storage_service.save_video_meta(current_user.id, project.id, meta)

    return VideoProjectSummaryOut(
        id=project.id,
        title=project.title,
        status=project.status,
        duration_sec=meta.get("duration_sec"),
        width=meta.get("width"),
        height=meta.get("height"),
        fps=meta.get("fps"),
        has_audio=bool(meta.get("has_audio", True)),
        video_ready=False,
        segment_count=0,
        created_at=project.created_at,
    )


@router.get("/projects/{project_id}", response_model=VideoJobStatusOut)
def get_video_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    return _build_status_out(db, current_user, project)


@router.get("/projects/{project_id}/poster", response_model=None)
def get_video_poster(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> FileResponse:
    project = _get_user_video_project(db, current_user, project_id)
    poster_path = storage_service.get_video_poster_path(current_user.id, project.id)
    if not poster_path.is_file():
        raise HTTPException(status_code=404, detail="Poster image not found.")
    return FileResponse(path=str(poster_path), media_type="image/jpeg")


@router.delete("/projects/{project_id}")
def delete_video_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> dict[str, bool]:
    project = _get_user_video_project(db, current_user, project_id)
    _VIDEO_JOBS.pop(project.id, None)
    storage_service.delete_project_files(current_user.id, project.id)
    db.delete(project)
    db.commit()
    return {"deleted": True}


@router.post("/projects/{project_id}/generate", response_model=VideoJobStatusOut, status_code=202)
async def generate_dubbed_video(
    project_id: str,
    req: GenerateDubRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    state = _get_job_state(project.id, current_user.id)
    if state["state"] == "running":
        raise HTTPException(status_code=409, detail="Video dubbing is already running for this project.")

    integ = db.query(UserIntegration).filter(UserIntegration.user_id == current_user.id).first()
    if integ is None or not integ.gemini_key_encrypted or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Both Gemini and Deepgram API keys are required in Settings.")
    gemini_key = decrypt_secret(integ.gemini_key_encrypted)
    deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not gemini_key or not deepgram_key:
        raise HTTPException(status_code=400, detail="API keys could not be decrypted.")

    worker_url: Optional[str] = None
    worker_token: Optional[str] = None
    warning: Optional[str] = None
    if req.tts_engine == "colab_indextts":
        if not integ.indextts_url or not integ.indextts_token_encrypted:
            raise HTTPException(status_code=400, detail="Connect your Colab IndexTTS-2.5 worker in Settings first.")
        worker_url = integ.indextts_url
        worker_token = decrypt_secret(integ.indextts_token_encrypted)
        if not worker_token:
            raise HTTPException(status_code=400, detail="Colab worker token could not be decrypted.")
    elif req.target_language != "EN":
        warning = (
            f"Cloud Deepgram Flux TTS is English-only (selected {req.target_language}). "
            "Connect the free Colab IndexTTS-2.5 worker in Settings for native ZH/JA/ES/AR dubbing & voice cloning."
        )

    state.update(
        {
            "state": "running",
            "stage": "Stage 1/4 — Starting video dubbing...",
            "percent": 3,
            "current_step": 0,
            "total_steps": 0,
            "target_language": req.target_language,
            "tts_engine": req.tts_engine,
            "bg_volume": req.bg_volume,
            "warning": warning,
            "error": None,
        }
    )

    task = asyncio.create_task(
        _run_video_dub_job(
            app_overrides=request.app.dependency_overrides,
            user_id=current_user.id,
            project_id=project.id,
            target_language=req.target_language,
            tts_engine=req.tts_engine,
            bg_volume=req.bg_volume,
            tone_brief=req.tone_brief,
            force_regenerate=req.force_regenerate,
            gemini_key=gemini_key,
            deepgram_key=deepgram_key,
            worker_url=worker_url,
            worker_token=worker_token,
        )
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return _build_status_out(db, current_user, project)


@router.get("/projects/{project_id}/status", response_model=VideoJobStatusOut)
def get_dub_status(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    return _build_status_out(db, current_user, project)


def _stream_mp4(path: Path, request: Request, download_name: Optional[str] = None) -> Response:
    size = path.stat().st_size
    headers: dict[str, str] = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
    if download_name:
        headers["Content-Disposition"] = f'attachment; filename="{download_name}"'

    range_header = request.headers.get("range")
    if range_header and range_header.startswith("bytes="):
        try:
            spec = range_header.removeprefix("bytes=").split(",")[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else size - 1
            start = max(0, min(start, size - 1))
            end = max(start, min(end, size - 1))
            chunk_len = end - start + 1
            with path.open("rb") as fh:
                fh.seek(start)
                chunk = fh.read(chunk_len)
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            headers["Content-Length"] = str(chunk_len)
            return Response(content=chunk, status_code=206, media_type="video/mp4", headers=headers)
        except Exception:
            pass
    return FileResponse(path=str(path), media_type="video/mp4", headers=headers)


@router.get("/projects/{project_id}/video", response_model=None)
def stream_dubbed_video(
    project_id: str,
    request: Request,
    download: int = Query(default=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> Response:
    project = _get_user_video_project(db, current_user, project_id)
    final_path = storage_service.get_final_dubbed_video_path(current_user.id, project.id, must_exist=True)
    dl_name = f"{project.title.replace(' ', '_')}_dubbed.mp4" if download else None
    return _stream_mp4(final_path, request, download_name=dl_name)


@router.get("/projects/{project_id}/source", response_model=None)
def stream_source_video(
    project_id: str,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> Response:
    project = _get_user_video_project(db, current_user, project_id)
    src_path = storage_service.get_source_video_path(current_user.id, project.id)
    return _stream_mp4(src_path, request)


@router.post("/projects/{project_id}/segments/{seg_id}/regenerate", response_model=VideoSegmentOut)
async def regenerate_dub_segment(
    project_id: str,
    seg_id: str,
    req: RegenerateSegmentRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> VideoSegmentOut:
    project = _get_user_video_project(db, current_user, project_id)
    seg = (
        db.query(ScriptSegment)
        .filter(ScriptSegment.id == seg_id, ScriptSegment.project_id == project.id)
        .first()
    )
    if seg is None:
        raise HTTPException(status_code=404, detail="Dubbing segment not found.")

    integ = db.query(UserIntegration).filter(UserIntegration.user_id == current_user.id).first()
    if integ is None or not integ.gemini_key_encrypted or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Gemini and Deepgram API keys are required.")
    gemini_key = decrypt_secret(integ.gemini_key_encrypted)
    deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not gemini_key or not deepgram_key:
        raise HTTPException(status_code=400, detail="API keys could not be decrypted.")

    state = _get_job_state(project.id, current_user.id)
    target_lang = state.get("target_language", "EN")
    tts_engine = req.tts_engine or state.get("tts_engine", "cloud_deepgram")
    slot_sec = max(0.5, float(seg.end_sec or 1.0) - float(seg.start_sec or 0.0))

    adapted, _ = await dubbing_service.adapt_dubbing_line(
        api_key=gemini_key,
        source_text=seg.source_text or "",
        target_language=target_lang,
        slot_duration_sec=slot_sec,
        speaker_label=seg.speaker_label,
        user_instruction=req.instruction,
        previous_text=seg.adapted_text,
        page_number=seg.page_or_chunk + 1,
    )

    voice_id = req.voice_id or seg.voice_id or deepgram_service.DEFAULT_FLUX_VOICE
    if tts_engine == "colab_indextts":
        if not integ.indextts_url or not integ.indextts_token_encrypted:
            raise HTTPException(status_code=400, detail="Colab IndexTTS-2.5 worker is not configured.")
        token = decrypt_secret(integ.indextts_token_encrypted)
        spk_num = int(seg.speaker_label.split()[-1]) if seg.speaker_label.split()[-1].isdigit() else 0
        ref_path = storage_service.get_speaker_ref_path(current_user.id, project.id, spk_num)
        ref_bytes = ref_path.read_bytes() if ref_path.is_file() else None
        wav_bytes, _ = await colab_worker_service.synthesize_indextts(
            worker_url=integ.indextts_url,
            worker_token=token or "",
            text=adapted,
            lang=target_lang,
            speaker_wav_bytes=ref_bytes,
        )
        voice_id = "indextts-cloned"
    else:
        wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
            api_key=deepgram_key,
            script=adapted,
            voice_id=voice_id,
            speed=1.0,
            expressivity=0,
            page_number=seg.page_or_chunk + 1,
        )

    seg_path = storage_service.get_dub_segment_audio_path(current_user.id, project.id, seg.page_or_chunk)
    seg_path.write_bytes(wav_bytes)
    seg.adapted_text = adapted
    seg.voice_id = voice_id
    seg.audio_url = str(seg_path)
    _add_usage(db, current_user.id, "gemini", "video_seg_regen", len(req.instruction), "success")
    _add_usage(
        db,
        current_user.id,
        "indextts" if tts_engine == "colab_indextts" else "deepgram",
        "video_seg_tts",
        len(adapted),
        "success",
    )
    db.commit()

    state["video_stale"] = True
    return VideoSegmentOut(
        id=seg.id,
        index=seg.page_or_chunk,
        speaker_label=seg.speaker_label,
        voice_id=seg.voice_id,
        start_sec=float(seg.start_sec or 0.0),
        end_sec=float(seg.end_sec or 0.0),
        source_text=seg.source_text or "",
        adapted_text=seg.adapted_text or "",
        has_audio=True,
    )


@router.post("/projects/{project_id}/video/rebuild", response_model=VideoJobStatusOut, status_code=202)
async def rebuild_dubbed_video(
    project_id: str,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    state = _get_job_state(project.id, current_user.id)
    if state["state"] == "running":
        raise HTTPException(status_code=409, detail="A dubbing job is already running.")

    state["state"] = "running"
    state["stage"] = "Re-muxing updated dubbed segments..."
    state["percent"] = 50
    state["error"] = None

    task = asyncio.create_task(_run_rebuild_dub_job(request.app.dependency_overrides, current_user.id, project.id))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return _build_status_out(db, current_user, project)
