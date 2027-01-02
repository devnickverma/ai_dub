"""Phase 5 Video Dubbing Studio API routes (4-stage parallel pipeline + Range streaming)."""

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.api.projects import unique_project_title
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal, get_db
from app.core.security import get_current_user
from app.models.entities import Project, ScriptSegment, UsageLog, User, UserIntegration
from app.schemas.video import (
    GenerateDubRequest,
    RegenerateSegmentRequest,
    RenameVideoProjectRequest,
    SpeakerProfileOut,
    VideoJobStatusOut,
    VideoProjectRenameOut,
    VideoProjectSummaryOut,
    VideoSegmentOut,
)
from app.services import colab_worker_service, deepgram_service, dubbing_service, separation_service, storage_service, subtitle_service, video_service
from app.services.job_queue import JobCancelledError, QueuedJobEntry, estimate_initial_eta, job_queue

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


async def _run_db_op(app_overrides: dict[Any, Any], fn):
    """Execute a short-lived DB operation with 1 retry on transient OperationalError / SSL EOF."""
    for attempt in range(2):
        db, gen = _open_bg_session(app_overrides)
        try:
            return fn(db)
        except OperationalError:
            db.rollback()
            if attempt == 1:
                raise
            await asyncio.sleep(0.5)
        finally:
            _close_bg_session(db, gen)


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


def _friendly_video_error(exc: Exception) -> str:
    if isinstance(exc, JobCancelledError):
        return "Generation stopped by user."
    msg = str(getattr(exc, "detail", None) or exc)
    low = msg.lower()
    if "colab gpu worker synthesis failed" in low or "colab worker synthesis error" in low:
        return msg
    if "colab gpu tunnel" in low or "disconnected or unreachable" in low:
        return "Colab GPU tunnel is unreachable or disconnected. Reconnect in Settings or switch to Deepgram."
    if "408" in msg or "slow_upload" in low or "timeout" in type(exc).__name__.lower() or "timed out" in low:
        return "Audio upload timed out while transcribing. Please retry — your prepared audio is saved."
    if "RemoteProtocolError" in msg or "Server disconnected" in msg or "connection was interrupted" in low:
        return "A cloud service connection was interrupted. Please retry — your prepared audio is saved."
    if "429" in msg or "rate limit" in low:
        return "Service rate limit reached. Please wait a moment and retry."
    if isinstance(exc, HTTPException):
        if exc.status_code in (401, 403):
            return "API key or Colab token was rejected. Please verify your credentials in Settings."
        if isinstance(exc.detail, str):
            detail = exc.detail
            unsafe_tokens = ("{", "err_code", "request_id", "traceback")
            if not any(tok in detail.lower() for tok in unsafe_tokens):
                return detail
    return "Video dubbing could not be completed. Please retry."


def _cleanup_video_scratch(user_id: str, project_id: str) -> None:
    """Delete heavy temporary WAV/work scratch files while preserving source, final MP4, BGM stem, and editable segments."""
    try:
        storage_service.get_source_44k_path(user_id, project_id).unlink(missing_ok=True)
        storage_service.get_vocals_stem_path(user_id, project_id).unlink(missing_ok=True)
        storage_service.get_stt_audio_path(user_id, project_id).unlink(missing_ok=True)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)
        if work_dir.is_dir():
            for pat in ("fitted_*.wav", "concat*", "seg_*.wav", "tmp_*"):
                for fp in work_dir.glob(pat):
                    fp.unlink(missing_ok=True)
    except Exception:
        pass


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
    qinfo = job_queue.get_status(project.id)
    q_status = qinfo["status"] if qinfo else ("completed" if video_ready else state["state"])
    q_pos = qinfo["queue_position"] if qinfo else None
    eta_sec = qinfo["eta_seconds"] if qinfo else None
    pct = qinfo["progress_pct"] if (qinfo and qinfo["status"] == "processing") else state["percent"]
    stage_lbl = qinfo["stage_label"] if (qinfo and qinfo["status"] in ("pending", "processing", "cancelled")) else state["stage"]
    eff_state = "running" if q_status in ("pending", "processing") else ("cancelled" if q_status == "cancelled" else state["state"])
    return VideoJobStatusOut(
        project_id=project.id,
        state=eff_state,
        queue_status=q_status,
        queue_position=q_pos,
        stage=stage_lbl,
        percent=pct,
        eta_seconds=eta_sec,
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


def _sha256_file_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _stem_cache_dir(video_sha256: str, sep_model: str) -> Path:
    safe_model = sep_model.replace("/", "_").replace(".", "_")
    return Path(storage_service.settings.STORAGE_DIR).resolve() / "_stem_cache" / f"{video_sha256}_{safe_model}"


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
    include_subtitles: bool = True,
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
    fast_separation: Optional[bool] = None,
    queue_entry: Optional[QueuedJobEntry] = None,
) -> None:
    state = _VIDEO_JOBS[project_id]
    try:
        if queue_entry:
            queue_entry.check_cancelled()
        orig_source_video = storage_service.get_source_video_path(user_id, project_id)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)
        meta = storage_service.load_video_meta(user_id, project_id) or {}
        has_source_audio = bool(meta.get("has_audio", True))

        source_video = orig_source_video
        trimmed_mode = clip_start_sec is not None and clip_end_sec is not None
        if trimmed_mode:
            if queue_entry:
                job_queue.update_progress(project_id, 3, "Trimming selected clip...")
            trimmed_path = work_dir / "trimmed_source.mp4"
            await asyncio.to_thread(
                dubbing_service.trim_video_clip,
                orig_source_video,
                trimmed_path,
                float(clip_start_sec),
                float(clip_end_sec),
            )
            source_video = trimmed_path

        # ── STAGE 0/1: Zero-Bleed Local Stem Separation + Multilingual STT ──
        state["stage"] = "Preparing audio..."
        state["percent"] = 5
        if queue_entry:
            job_queue.update_progress(project_id, 5, "Preparing audio...")
            queue_entry.check_cancelled()
        source_44k_wav = storage_service.get_source_44k_path(user_id, project_id)
        vocals_44k_wav = storage_service.get_vocals_stem_path(user_id, project_id)
        no_vocals_44k_wav = storage_service.get_no_vocals_stem_path(user_id, project_id)
        stt_wav = storage_service.get_stt_audio_path(user_id, project_id)
        stems_ready = (
            vocals_44k_wav.is_file()
            and vocals_44k_wav.stat().st_size > 1024
            and no_vocals_44k_wav.is_file()
            and no_vocals_44k_wav.stat().st_size > 1024
        )
        use_fast_sep = fast_separation if fast_separation is not None else (tts_engine == "cloud_deepgram")
        sep_model_key = "fast_duck" if use_fast_sep else "UVR-MDX-NET-Inst_HQ_3"
        t_sep_start = time.perf_counter()
        if not stems_ready or force_regenerate or trimmed_mode:
            vid_hash = await asyncio.to_thread(_sha256_file_short, source_video)
            cache_dir = _stem_cache_dir(vid_hash, sep_model_key)
            cached_voc = cache_dir / "vocals.wav"
            cached_bg = cache_dir / "no_vocals.wav"
            if (
                not force_regenerate
                and cached_voc.is_file()
                and cached_voc.stat().st_size > 1024
                and cached_bg.is_file()
                and cached_bg.stat().st_size > 1024
            ):
                vocals_44k_wav.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_voc, vocals_44k_wav)
                shutil.copy2(cached_bg, no_vocals_44k_wav)
                print(f"[DUB_TIMING] stem_cache=HIT model={sep_model_key} sha={vid_hash}", flush=True)
            else:
                await asyncio.to_thread(separation_service.extract_44k_stereo_audio, source_video, source_44k_wav)
                if queue_entry:
                    queue_entry.check_cancelled()
                    job_queue.update_progress(project_id, 10, "Separating vocals & background...")

                if use_fast_sep:
                    await asyncio.to_thread(
                        separation_service.fast_extract_vocal_and_ducked_bgm,
                        source_44k_wav,
                        vocals_44k_wav,
                        no_vocals_44k_wav,
                    )
                else:
                    sep_stop = asyncio.Event()
                    est_sep_sec = max(15.0, float(meta.get("duration_sec") or 60.0) * 1.4)

                    async def _sep_ticker() -> None:
                        import time as _t
                        t0 = _t.time()
                        while not sep_stop.is_set():
                            if queue_entry and queue_entry.cancel_event.is_set():
                                break
                            frac = min(0.95, (_t.time() - t0) / est_sep_sec)
                            pct = 10 + int(frac * 24)
                            state["percent"] = pct
                            if queue_entry:
                                job_queue.update_progress(project_id, pct, "Separating vocals & background...")
                            await asyncio.sleep(2.0)

                    ticker_task = asyncio.create_task(_sep_ticker())
                    try:
                        await asyncio.to_thread(
                            separation_service.separate_vocals_and_bgm,
                            source_44k_wav,
                            vocals_44k_wav,
                            no_vocals_44k_wav,
                        )
                    finally:
                        sep_stop.set()
                        ticker_task.cancel()
                        await asyncio.gather(ticker_task, return_exceptions=True)

                if vocals_44k_wav.is_file() and no_vocals_44k_wav.is_file():
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(vocals_44k_wav, cached_voc)
                    shutil.copy2(no_vocals_44k_wav, cached_bg)
                print(
                    f"[DUB_TIMING] stem_sep={time.perf_counter() - t_sep_start:.2f}s model={sep_model_key} sha={vid_hash}",
                    flush=True,
                )

        if queue_entry:
            queue_entry.check_cancelled()
            job_queue.update_progress(project_id, 35, "Preparing vocal track...")
        if not stt_wav.is_file() or stt_wav.stat().st_size <= 1024 or force_regenerate:
            await asyncio.to_thread(separation_service.prepare_stt_vocals_16k, vocals_44k_wav, stt_wav)

        def _load_existing(sess: Session) -> list[dict[str, Any]]:
            rows = (
                sess.query(ScriptSegment)
                .filter(ScriptSegment.project_id == project_id)
                .order_by(ScriptSegment.page_or_chunk.asc())
                .all()
            )
            return [
                {
                    "id": s.id,
                    "page_or_chunk": s.page_or_chunk,
                    "start_sec": float(s.start_sec or 0.0),
                    "end_sec": float(s.end_sec or 1.0),
                    "speaker_label": s.speaker_label or "Speaker 0",
                    "source_text": s.source_text or "",
                    "emotion_style": s.emotion_style or "",
                }
                for s in rows
            ]

        existing_segs = await _run_db_op(app_overrides, _load_existing)
        if existing_segs and not force_regenerate:
            utterances = []
            for s in existing_segs:
                det_l = "en"
                det_ls = ["en"]
                if s["emotion_style"] and s["emotion_style"].startswith("{"):
                    try:
                        es = json.loads(s["emotion_style"])
                        det_l = es.get("detected_language") or "en"
                        det_ls = es.get("detected_languages") or [det_l]
                    except Exception:
                        pass
                lbl = s["speaker_label"]
                utterances.append(
                    {
                        "index": s["page_or_chunk"],
                        "start": s["start_sec"],
                        "end": s["end_sec"],
                        "speaker": int(lbl.split()[-1]) if lbl.split()[-1].isdigit() else 0,
                        "speaker_label": lbl,
                        "source_text": s["source_text"],
                        "detected_language": det_l,
                        "detected_languages": det_ls,
                    }
                )
        else:
            if queue_entry:
                job_queue.update_progress(project_id, 36, "Transcribing speech...")
            wav_bytes = stt_wav.read_bytes()
            utterances = await dubbing_service.transcribe_deepgram_nova3(deepgram_key, wav_bytes)
            if queue_entry:
                job_queue.update_progress(project_id, 45, "Speech transcribed")
            if not utterances:
                raise HTTPException(status_code=400, detail="No spoken dialogue detected in uploaded video.")
            dur_s = float(meta.get("duration_sec") or 10.0)

            def _save_stt(sess: Session) -> None:
                _add_usage(sess, user_id, "deepgram", "video_stt_nova3", dur_s, "success")
                sess.query(ScriptSegment).filter(ScriptSegment.project_id == project_id).delete()
                sess.commit()

            await _run_db_op(app_overrides, _save_stt)

        # Snap segment starts gently (+-150ms) to local RMS vocal onset on isolated vocals
        utterances = await asyncio.to_thread(
            dubbing_service.snap_segments_to_vocal_onset,
            stt_wav,
            utterances,
        )
        utterances = await asyncio.to_thread(
            dubbing_service.refine_and_split_speakers,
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
            prof["seed_voice_id"] = prof.get("voice_id") or "aura-2-apollo-en"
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
        state["stage"] = f"Adapting {total} lines to {target_language}..."
        state["percent"] = 46
        if queue_entry:
            job_queue.update_progress(project_id, 46, state["stage"])
            queue_entry.check_cancelled()

        if gemini_key:
            speaker_profiles = await dubbing_service.confirm_speaker_genders_with_gemini(
                api_key=gemini_key,
                profiles=speaker_profiles,
                segments=utterances,
            )
        cast_voice_bank = dubbing_service.build_locked_cast_voice_bank(
            speaker_profiles,
            utterances,
            speaker_refs=speaker_refs,
        )
        for lbl, prof in speaker_profiles.items():
            if tts_engine == "colab_indextts":
                speaker_map[lbl] = "indextts-cloned"
                prof["voice_id"] = "indextts-cloned"
            else:
                speaker_map[lbl] = prof["seed_voice_id"]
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
            pct_s2 = 46 + int((b_end / max(1, total)) * 14)
            state["current_step"] = b_end
            state["percent"] = pct_s2
            state["stage"] = f"Adapting script ({b_end}/{total})..."
            if queue_entry:
                job_queue.update_progress(project_id, pct_s2, state["stage"])
                queue_entry.check_cancelled()
        await _run_db_op(
            app_overrides,
            lambda sess: (
                _add_usage(sess, user_id, "gemini", "video_dub_adapt", sum(len(x) for x in adapted_lines), "success"),
                sess.commit(),
            ),
        )

        # ── STAGE 3: Dubbed Voice Generation ──
        state["current_step"] = 0
        effective_tts_engine = tts_engine
        state["stage"] = "Generating voices..."
        state["percent"] = 60
        if queue_entry:
            job_queue.update_progress(project_id, 60, "Generating voices...")
            queue_entry.check_cancelled()

        speaker_ref_hashes: dict[int, Optional[str]] = {}
        speaker_ref_sources: dict[int, str] = {}
        char_assignments: dict[int, dict[str, Any]] = {}
        char_ref_hashes: dict[str, Optional[str]] = {}
        char_ref_paths: dict[str, Path] = {}
        use_voice_registry = bool(getattr(storage_service.settings, "USE_VOICE_REGISTRY", True))
        use_dg_seed_audio = bool(getattr(storage_service.settings, "USE_DEEPGRAM_SEED_AUDIO", False))
        registry = None

        if effective_tts_engine == "colab_indextts" and use_voice_registry:
            from app.services.voice_registry_service import VoiceRegistryService

            registry_db_path = Path(storage_service.settings.STORAGE_DIR).resolve() / "voice_registry.db"
            registry = VoiceRegistryService(registry_db_path)
            dg_ref_cache_dir = Path(storage_service.settings.STORAGE_DIR).resolve() / "_dg_ref_cache"
            try:
                voc_samples, voc_sr = await asyncio.to_thread(dubbing_service._read_wav_mono_float, vocals_44k_wav)
            except Exception:
                voc_samples, voc_sr = None, 44100

            prev_char_id: Optional[str] = None
            for i, utt in enumerate(utterances):
                st_s = float(utt["start"])
                en_s = float(utt["end"])
                dur_s = max(0.05, en_s - st_s)
                prof = speaker_profiles.get(utt["speaker_label"], {})
                f0 = float(prof.get("median_f0_hz") or 145.0)
                g_hint = str(prof.get("inferred_gender") or "male")
                ag_hint = str(prof.get("age_group") or "adult")
                if ag_hint == "child":
                    demo_bucket = "kid"
                elif ag_hint == "elder":
                    demo_bucket = "old_lady" if g_hint == "female" else "old_man"
                else:
                    demo_bucket = "female" if g_hint == "female" else "male"

                emb = None
                cue_rms = float(orig_rms_dbs[i]) if i < len(orig_rms_dbs) else -24.0
                cue_snr = 12.0
                if voc_samples is not None and voc_samples.size > 0:
                    i0 = max(0, int(st_s * voc_sr))
                    i1 = min(len(voc_samples), int(en_s * voc_sr))
                    sl = voc_samples[i0:i1]
                    if sl.size > 256:
                        emb = registry.engine.extract_embedding_from_samples(sl, voc_sr)
                        cue_snr = dubbing_service._estimate_wav_snr_db(sl, voc_sr)

                gemini_hint: Optional[dict[str, Any]] = None
                cast_role = str(prof.get("cast_role") or "subordinate")
                if gemini_key and dur_s >= 0.8 and i in (0, len(utterances) // 2):
                    demo_res = await dubbing_service.inspect_cue_demographics_with_frames(
                        api_key=gemini_key,
                        source_video=source_video,
                        start_sec=st_s,
                        end_sec=en_s,
                        source_text=utt.get("source_text", ""),
                        fallback_gender=g_hint,
                    )
                    demo_bucket = demo_res.get("demographic_bucket", demo_bucket)
                    cast_role = demo_res.get("cast_role", cast_role)
                    gemini_hint = demo_res

                emo_dir = dubbing_service.classify_cue_emotion(
                    utt.get("source_text", ""),
                    adapted_lines[i],
                    rms_db=cue_rms,
                    clip_ref_db=clip_ref_db,
                    f0_hz=float(prof.get("median_f0_hz") or 160.0),
                    duration_sec=dur_s,
                    gemini_hint=gemini_hint,
                )
                emo_label = emo_dir["emotion_label"]
                emo_intensity = emo_dir["emo_alpha"]

                assigned = registry.match_or_enroll_cue(
                    project_id=project_id,
                    segment_index=i,
                    start_sec=st_s,
                    end_sec=en_s,
                    source_text=utt.get("source_text", ""),
                    adapted_text=adapted_lines[i],
                    embedding=emb,
                    demographic_bucket=demo_bucket,
                    cast_role=cast_role,
                    emotion_label=emo_label,
                    rms_db=cue_rms,
                    snr_db=cue_snr,
                    adjacent_character_id=prev_char_id,
                    default_emo_alpha=emo_intensity,
                )
                assigned["emotion_label"] = emo_label
                assigned["emotion_intensity"] = emo_dir["emotion_intensity"]
                assigned["emo_text"] = emo_dir["emo_text"]
                assigned["emo_alpha"] = emo_intensity
                assigned["emo_source"] = "neutral_fallback" if emo_label == "neutral" else "text_only"
                char_assignments[i] = assigned
                prev_char_id = assigned["character_id"]

                cid = assigned["character_id"]
                seed_vid = assigned["deepgram_seed_voice_id"]
                spk_idx = int(utt["speaker"])
                g_str = "female" if assigned["demographic_bucket"] in ("female", "old_lady", "kid") else "male"
                if cid not in char_ref_hashes:
                    src_ref_path = speaker_refs.get(spk_idx)
                    if use_dg_seed_audio and deepgram_key:
                        dg_ref = await dubbing_service.get_or_create_deepgram_seed_ref(
                            api_key=deepgram_key,
                            voice_id=seed_vid,
                            cache_dir=dg_ref_cache_dir,
                        )
                        if dg_ref and dg_ref.is_file():
                            char_ref_paths[cid] = dg_ref
                            rhash = await colab_worker_service.upload_reference_wav(
                                worker_url=worker_url or "",
                                worker_token=worker_token or "",
                                speaker_wav_bytes=dg_ref.read_bytes(),
                            )
                            char_ref_hashes[cid] = rhash
                            if rhash:
                                registry.update_character_ref_hash(project_id, cid, rhash)
                            speaker_ref_sources[spk_idx] = f"deepgram_seed:{seed_vid}"
                        else:
                            char_ref_hashes[cid] = None
                    elif src_ref_path and src_ref_path.is_file():
                        char_ref_paths[cid] = src_ref_path
                        rhash = await colab_worker_service.upload_reference_wav(
                            worker_url=worker_url or "",
                            worker_token=worker_token or "",
                            speaker_wav_bytes=src_ref_path.read_bytes(),
                        )
                        char_ref_hashes[cid] = rhash
                        if rhash:
                            registry.update_character_ref_hash(project_id, cid, rhash)
                        speaker_ref_sources[spk_idx] = "source_vocal"
                    else:
                        char_ref_hashes[cid] = None
                        speaker_ref_sources[spk_idx] = f"colab_fallback_pool:{g_str}:{spk_idx}"
                speaker_ref_hashes[spk_idx] = char_ref_hashes.get(cid)
                if spk_idx not in speaker_ref_sources:
                    speaker_ref_sources[spk_idx] = f"colab_fallback_pool:{g_str}:{spk_idx}"
        elif effective_tts_engine == "colab_indextts":
            dg_ref_cache_dir = Path(storage_service.settings.STORAGE_DIR).resolve() / "_dg_ref_cache"
            spk_meta_by_idx: dict[int, tuple[str, str]] = {}
            for utt in utterances:
                s_idx = int(utt["speaker"])
                if s_idx not in spk_meta_by_idx:
                    prof = speaker_profiles.get(utt["speaker_label"], {})
                    spk_meta_by_idx[s_idx] = (
                        str(prof.get("inferred_gender") or "unknown"),
                        str(prof.get("seed_voice_id") or "aura-2-apollo-en"),
                    )
            for s_idx, (s_gender, seed_vid) in sorted(spk_meta_by_idx.items()):
                ref_path = speaker_refs.get(s_idx)
                ref_src = "source_vocal" if (ref_path and ref_path.is_file()) else ""
                if not ref_src and use_dg_seed_audio and deepgram_key:
                    dg_ref = await dubbing_service.get_or_create_deepgram_seed_ref(
                        api_key=deepgram_key,
                        voice_id=seed_vid,
                        cache_dir=dg_ref_cache_dir,
                    )
                    if dg_ref and dg_ref.is_file():
                        speaker_refs[s_idx] = dg_ref
                        ref_path = dg_ref
                        ref_src = f"deepgram_seed:{seed_vid}"
                if ref_path and ref_path.is_file():
                    speaker_ref_hashes[s_idx] = await colab_worker_service.upload_reference_wav(
                        worker_url=worker_url or "",
                        worker_token=worker_token or "",
                        speaker_wav_bytes=ref_path.read_bytes(),
                    )
                else:
                    ref_src = f"colab_fallback_pool:{s_gender}:{s_idx}"
                speaker_ref_sources[s_idx] = ref_src
                print(
                    f"[REF_ASSIGN] speaker={s_idx} gender={s_gender} source={ref_src} ref_hash={speaker_ref_hashes.get(s_idx) or 'pool'}",
                    flush=True,
                )

        colab_parallel = {"sem": asyncio.Semaphore(2 if effective_tts_engine == "colab_indextts" else 3), "degraded": False}
        serial_lock = asyncio.Lock()
        done_s3 = 0
        t_tts_start = time.perf_counter()
        seg_wav_paths: list[Path] = [storage_service.get_dub_segment_audio_path(user_id, project_id, i) for i in range(total)]
        line_diag: list[dict[str, Any]] = [
            {"retries": 0, "fallback": None, "empty_skipped": False, "rms_db": None}
            for _ in range(total)
        ]

        if True:
            async def _synth_one(i: int, utt: dict[str, Any]) -> None:
                nonlocal done_s3
                if queue_entry:
                    queue_entry.check_cancelled()
                sem = serial_lock if colab_parallel["degraded"] else colab_parallel["sem"]
                async with sem:
                    if queue_entry:
                        queue_entry.check_cancelled()
                    t_line0 = time.perf_counter()
                    line = adapted_lines[i]
                    voice_id = speaker_map[utt["speaker_label"]]
                    spk_idx = int(utt["speaker"])
                    spk_prof = speaker_profiles.get(utt["speaker_label"], {})
                    seed_voice_id = str(spk_prof.get("seed_voice_id") or "aura-2-apollo-en")
                    wav_bytes = b""
                    if effective_tts_engine == "colab_indextts":
                        cass = char_assignments.get(i)
                        if cass:
                            cid = cass["character_id"]
                            spk_gender = "female" if cass["demographic_bucket"] in ("female", "old_lady", "kid") else "male"
                            ref_hash = char_ref_hashes.get(cid)
                            c_path = char_ref_paths.get(cid)
                            ref_bytes = None if ref_hash else (c_path.read_bytes() if c_path and c_path.is_file() else None)
                            seed_voice_id = cass["deepgram_seed_voice_id"]
                            emo_alpha_val = max(0.25, min(0.70, float(cass.get("emo_alpha", 0.55))))
                            emo_slice_path = work_dir / f"emo_{i:04d}.wav"
                            emo_wav_bytes, emo_src = await asyncio.to_thread(
                                dubbing_service.gate_emo_audio_slice,
                                vocals_44k_wav,
                                float(utt["start"]),
                                float(utt["end"]),
                                emo_slice_path,
                            )
                            if emo_src == "text_only" and cass.get("emotion_label") == "neutral":
                                emo_src = "neutral_fallback"
                            cass["emo_source"] = emo_src
                            # Avoid triggering use_emo_text=True when worker has use_qwen_emo=False and no emo_audio is attached
                            emo_text_val = (cass.get("emo_text") or cass.get("emotion_label")) if emo_wav_bytes is not None else None
                        else:
                            spk_gender = str(spk_prof.get("inferred_gender") or "")
                            ref_hash = speaker_ref_hashes.get(spk_idx)
                            ref_path = speaker_refs.get(spk_idx)
                            ref_bytes = None if ref_hash else (ref_path.read_bytes() if ref_path and ref_path.is_file() else None)
                            emo_alpha_val = 0.55
                            emo_text_val = None
                            emo_wav_bytes = None
                        try:
                            wav_bytes, _ = await colab_worker_service.synthesize_indextts(
                                worker_url=worker_url or "",
                                worker_token=worker_token or "",
                                text=line,
                                lang=target_language,
                                speaker_wav_bytes=ref_bytes,
                                speaker_ref_hash=ref_hash,
                                speaker_gender=spk_gender,
                                speaker_index=spk_idx,
                                emo_alpha=emo_alpha_val,
                                emo_audio_bytes=emo_wav_bytes,
                                emo_text=emo_text_val,
                            )
                        except HTTPException as exc:
                            if exc.status_code in (429, 502, 503, 504):
                                colab_parallel["degraded"] = True
                            raise
                        ok, _, rms_db = dubbing_service.validate_tts_wav_non_empty(wav_bytes)
                        if not ok:
                            line_diag[i]["retries"] += 1
                            retry_text = re.sub(r"\.{2,}", ", ", line).strip() or line
                            try:
                                wav_bytes, _ = await colab_worker_service.synthesize_indextts(
                                    worker_url=worker_url or "",
                                    worker_token=worker_token or "",
                                    text=retry_text,
                                    lang=target_language,
                                    speaker_wav_bytes=ref_bytes,
                                    speaker_ref_hash=ref_hash,
                                    speaker_gender=spk_gender,
                                    speaker_index=spk_idx,
                                    emo_alpha=0.5,
                                )
                                ok, _, rms_db = dubbing_service.validate_tts_wav_non_empty(wav_bytes)
                            except Exception:
                                ok = False
                        if not ok and deepgram_key:
                            try:
                                wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
                                    api_key=deepgram_key,
                                    script=line,
                                    voice_id=seed_voice_id,
                                    speed=1.0,
                                    expressivity=0,
                                    page_number=i + 1,
                                )
                                ok, _, rms_db = dubbing_service.validate_tts_wav_non_empty(wav_bytes)
                                if ok:
                                    line_diag[i]["fallback"] = f"deepgram:{seed_voice_id}"
                            except Exception:
                                ok = False
                        line_diag[i]["rms_db"] = round(rms_db, 2)
                        if not ok:
                            line_diag[i]["empty_skipped"] = True
                    else:
                        wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
                            api_key=deepgram_key,
                            script=line,
                            voice_id=voice_id,
                            speed=1.0,
                            expressivity=0,
                            page_number=i + 1,
                        )
                        ok, _, rms_db = dubbing_service.validate_tts_wav_non_empty(wav_bytes)
                        line_diag[i]["rms_db"] = round(rms_db, 2)
                        if not ok:
                            line_diag[i]["empty_skipped"] = True
                    if not line_diag[i]["empty_skipped"]:
                        seg_wav_paths[i].write_bytes(wav_bytes)
                    done_s3 += 1
                    print(
                        f"[DUB_TIMING] line={i + 1}/{total} speaker={utt['speaker_label']} elapsed={time.perf_counter() - t_line0:.2f}s empty_skip={line_diag[i]['empty_skipped']}",
                        flush=True,
                    )
                    pct = 60 + int((done_s3 / max(1, total)) * 28)
                    state["current_step"] = done_s3
                    state["percent"] = pct
                    if queue_entry:
                        job_queue.update_progress(project_id, pct, f"Generating voices ({done_s3}/{total})...")

            tasks = [asyncio.create_task(_synth_one(i, u)) for i, u in enumerate(utterances)]
            try:
                for fut in asyncio.as_completed(tasks):
                    if queue_entry and queue_entry.cancel_event.is_set():
                        raise JobCancelledError("Generation stopped by user.")
                    await fut
            except Exception:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            print(f"[DUB_TIMING] stage_tts_total={time.perf_counter() - t_tts_start:.2f}s lines={total}", flush=True)
        def _save_final_segments(sess: Session) -> None:
            _add_usage(
                sess,
                user_id,
                "indextts" if tts_engine == "colab_indextts" else "deepgram",
                "video_dub_indextts" if tts_engine == "colab_indextts" else "video_dub_deepgram_flux",
                sum(len(x) for x in adapted_lines),
                "success",
            )
            if existing_segs and not force_regenerate:
                rows = (
                    sess.query(ScriptSegment)
                    .filter(ScriptSegment.project_id == project_id)
                    .order_by(ScriptSegment.page_or_chunk.asc())
                    .all()
                )
                for i, s in enumerate(rows):
                    if i < len(utterances):
                        s.voice_id = speaker_map[utterances[i]["speaker_label"]]
                        s.adapted_text = adapted_lines[i]
                        s.audio_url = str(seg_wav_paths[i])
            else:
                for i, utt in enumerate(utterances):
                    sess.add(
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
            proj = sess.query(Project).filter(Project.id == project_id).first()
            if proj:
                proj.status = "dubbed"
            sess.commit()

        await _run_db_op(app_overrides, _save_final_segments)

        # ── STAGE 4: FFmpeg Timing Alignment & Final Video Mux ──
        state["stage"] = "Finalizing video..."
        state["percent"] = 89
        if queue_entry:
            job_queue.update_progress(project_id, 89, "Finalizing video...")
            queue_entry.check_cancelled()
        final_out = storage_service.get_final_dubbed_video_path(user_id, project_id, must_exist=False)
        active_indices = [i for i in range(total) if not line_diag[i]["empty_skipped"] and seg_wav_paths[i].is_file()]
        seg_items = [
            {
                "wav_path": str(seg_wav_paths[i]),
                "start_sec": utterances[i]["start"],
                "end_sec": utterances[i]["end"],
                "text": adapted_lines[i],
                "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
            }
            for i in active_indices
        ]
        sub_ass_path: Optional[Path] = None
        vtt_path = final_out.parent / "subtitles.vtt"
        if include_subtitles:
            sub_items = [
                {
                    "start_sec": utterances[i]["start"],
                    "end_sec": utterances[i]["end"],
                    "text": adapted_lines[i],
                }
                for i in active_indices
            ]
            cues = subtitle_service.build_proportional_cues(sub_items, max_chars_per_line=40)
            if cues:
                sub_ass_path = work_dir / "dub_subs.ass"
                w_px = int(meta.get("width") or 1280)
                h_px = int(meta.get("height") or 720)
                subtitle_service.write_ass_file(cues, sub_ass_path, play_res_x=w_px, play_res_y=h_px)
                subtitle_service.write_vtt_file(cues, vtt_path)
            else:
                vtt_path.unlink(missing_ok=True)
        else:
            vtt_path.unlink(missing_ok=True)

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
            sub_ass_path,
        )

        seg_item_by_idx = {idx_orig: item for idx_orig, item in zip(active_indices, seg_items)}
        seg_telemetry = {
            str(i): {
                "detected_languages": utterances[i].get("detected_languages", []),
                "speaker_slot": utterances[i].get("speaker_slot") or f"slot_{int(utterances[i]['speaker'])}",
                "cast_role": speaker_profiles.get(utterances[i]["speaker_label"], {}).get("cast_role", "subordinate"),
                "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
                "dub_rms_db_after": seg_item_by_idx[i].get("dub_rms_db_after") if i in seg_item_by_idx else None,
                "gain_db": seg_item_by_idx[i].get("gain_db") if i in seg_item_by_idx else None,
                "distance_eq": bool(seg_item_by_idx[i].get("distance_eq", False)) if i in seg_item_by_idx else False,
                "orig_window_sec": seg_item_by_idx[i].get("orig_window_sec") if i in seg_item_by_idx else round(utterances[i]["end"] - utterances[i]["start"], 3),
                "dub_dur_sec": seg_item_by_idx[i].get("dub_dur_sec") if i in seg_item_by_idx else 0.0,
                "timing_delta_sec": seg_item_by_idx[i].get("timing_delta_sec") if i in seg_item_by_idx else 0.0,
                "missing_cue_flag": bool(seg_item_by_idx[i].get("missing_cue_flag", False)) if i in seg_item_by_idx else True,
                "atempo": seg_item_by_idx[i].get("atempo", 1.0) if i in seg_item_by_idx else 1.0,
                "ref_source": speaker_ref_sources.get(int(utterances[i]["speaker"])) or "colab_fallback_pool",
                "ref_hash": (
                    char_ref_hashes.get(char_assignments[i]["character_id"])
                    if i in char_assignments
                    else speaker_ref_hashes.get(int(utterances[i]["speaker"]))
                ),
                "character_id": char_assignments[i]["character_id"] if i in char_assignments else f"slot_{int(utterances[i]['speaker'])}",
                "demographic_bucket": char_assignments[i]["demographic_bucket"] if i in char_assignments else speaker_profiles.get(utterances[i]["speaker_label"], {}).get("inferred_gender", "unknown"),
                "deepgram_seed_voice_id": char_assignments[i]["deepgram_seed_voice_id"] if i in char_assignments else speaker_profiles.get(utterances[i]["speaker_label"], {}).get("seed_voice_id", ""),
                "seed_assignment_reason": char_assignments[i].get("seed_assignment_reason", "unique_bucket_match") if i in char_assignments else "legacy_heuristic",
                "short_cue_protected": bool(seg_item_by_idx[i].get("short_cue_protected", False)) if i in seg_item_by_idx else False,
                "emo_applied": bool(i in char_assignments),
                "emotion_label": char_assignments[i]["emotion_label"] if i in char_assignments else "neutral",
                "emotion_intensity": char_assignments[i].get("emotion_intensity", 0.35) if i in char_assignments else 0.35,
                "emo_text": char_assignments[i].get("emo_text", "calm steady narration") if i in char_assignments else "calm steady narration",
                "emo_alpha": char_assignments[i].get("emo_alpha", 0.41) if i in char_assignments else 0.41,
                "emo_source": char_assignments[i].get("emo_source", "neutral_fallback") if i in char_assignments else "neutral_fallback",
                "match_source": char_assignments[i]["match_source"] if i in char_assignments else "legacy_heuristic",
                "retries": line_diag[i]["retries"],
                "fallback_used": line_diag[i]["fallback"],
                "empty_skipped": line_diag[i]["empty_skipped"],
            }
            for i in range(total)
        }
        from app.services import dubbing_audit_service

        audit_report = dubbing_audit_service.build_round_trip_audit_report(
            utterances=utterances,
            adapted_lines=adapted_lines,
            seg_telemetry=seg_telemetry,
        )
        (final_out.parent / "dub_audit_report.json").write_text(
            json.dumps(audit_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        meta.update(
            {
                "target_language": target_language,
                "tts_engine": tts_engine,
                "bg_volume": bg_volume,
                "speaker_map": speaker_map,
                "speaker_profiles": speaker_profiles,
                "cast_voice_bank": cast_voice_bank,
                "clip_ref_db": clip_ref_db,
                "seg_telemetry": seg_telemetry,
                "audit_summary": audit_report.get("summary"),
                "atempo_map": {str(i): seg_item_by_idx.get(i, {}).get("atempo", 1.0) for i in range(total)},
                "warning": state.get("warning"),
            }
        )
        storage_service.save_video_meta(user_id, project_id, meta)

        def _mark_video_terminal(sess: Session, next_status: str, completed_ts: Optional[datetime]) -> None:
            proj = sess.query(Project).filter(Project.id == project_id).first()
            if proj is not None:
                proj.status = next_status
                proj.completed_at = completed_ts
                sess.commit()

        await _run_db_op(app_overrides, lambda sess: _mark_video_terminal(sess, "completed", datetime.now(timezone.utc)))

        state["state"] = "completed"
        state["stage"] = "Ready"
        state["percent"] = 100
        state["video_stale"] = False
        state["video_duration_sec"] = final_dur
        state["error"] = None
        _cleanup_video_scratch(user_id, project_id)
    except JobCancelledError:
        try:
            await _run_db_op(
                app_overrides,
                lambda sess: (
                    setattr(sess.query(Project).filter(Project.id == project_id).first(), "status", "stopped"),
                    sess.commit(),
                ),
            )
        except Exception:
            pass
        state["state"] = "cancelled"
        state["stage"] = "Stopped"
        state["error"] = None
        raise
    except Exception as exc:
        try:
            await _run_db_op(
                app_overrides,
                lambda sess: (
                    setattr(sess.query(Project).filter(Project.id == project_id).first(), "status", "failed"),
                    sess.commit(),
                ),
            )
        except Exception:
            pass
        print(f"[VIDEO_DUB] project={project_id} failed: {type(exc).__name__}: {exc!r}", flush=True)
        state["state"] = "failed"
        state["stage"] = "Failed"
        state["error"] = _friendly_video_error(exc)
        raise RuntimeError(state["error"]) from exc
    finally:
        _cleanup_video_scratch(user_id, project_id)


async def _run_rebuild_dub_job(
    app_overrides: dict[Any, Any],
    user_id: str,
    project_id: str,
) -> None:
    state = _VIDEO_JOBS[project_id]
    try:
        state["stage"] = "Re-muxing updated dubbed segments..."
        state["percent"] = 60
        source_video = storage_service.get_source_video_path(user_id, project_id)
        work_dir = storage_service.get_project_work_dir(user_id, project_id)
        meta = storage_service.load_video_meta(user_id, project_id) or {}
        seg_telem = meta.get("seg_telemetry") or {}
        seg_items = await _run_db_op(
            app_overrides,
            lambda sess: [
                {
                    "wav_path": str(storage_service.get_dub_segment_audio_path(user_id, project_id, s.page_or_chunk)),
                    "start_sec": float(s.start_sec or 0.0),
                    "end_sec": float(s.end_sec or 1.0),
                    "orig_rms_db": (seg_telem.get(str(s.page_or_chunk)) or {}).get("orig_rms_db"),
                }
                for s in sess.query(ScriptSegment)
                .filter(ScriptSegment.project_id == project_id)
                .order_by(ScriptSegment.page_or_chunk.asc())
                .all()
            ],
        )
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
    current_user: User = Depends(get_current_user),
) -> list[VideoProjectSummaryOut]:
    projects = (
        db.query(Project)
        .filter(Project.user_id == current_user.id, Project.type == "video_dub")
        .order_by(Project.created_at.desc())
        .all()
    )
    out: list[VideoProjectSummaryOut] = []
    dirty = False
    for p in projects:
        meta = storage_service.load_video_meta(current_user.id, p.id) or {}
        final_ready = storage_service.get_final_dubbed_video_path(current_user.id, p.id, must_exist=False).is_file()
        seg_count = db.query(ScriptSegment).filter(ScriptSegment.project_id == p.id).count()
        qinfo = job_queue.get_status(p.id)
        try:
            src_path = storage_service.get_source_video_path(current_user.id, p.id)
            f_size = src_path.stat().st_size if src_path.is_file() else None
            source_present = True
        except HTTPException:
            src_path = None
            f_size = None
            source_present = False
        dur_s = meta.get("duration_sec")
        tgt_lang = meta.get("target_language", "EN")
        eng = meta.get("tts_engine", "cloud_deepgram")
        if not source_present and not final_ready:
            desc = "Source video missing on server (ephemeral storage reset)"
        else:
            desc = (
                f"{round(float(dur_s))}s video dubbed to {tgt_lang}"
                if (final_ready and dur_s)
                else (f"{round(float(dur_s))}s source video ready for dubbing" if dur_s else "Uploaded video project")
            )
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
        out.append(
            VideoProjectSummaryOut(
                id=p.id,
                title=p.title,
                status=p.status,
                description=desc,
                file_size_bytes=f_size,
                target_language=tgt_lang,
                tts_engine=eng,
                duration_sec=dur_s,
                width=meta.get("width"),
                height=meta.get("height"),
                fps=meta.get("fps"),
                has_audio=bool(meta.get("has_audio", True)),
                video_ready=final_ready,
                segment_count=seg_count,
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


@router.post("/projects", response_model=VideoProjectSummaryOut)
async def upload_video_project(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> VideoProjectSummaryOut:
    filename = file.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Supported video formats: .mp4, .mov, .mkv, .webm.")

    raw_title = (title or Path(filename).stem).strip() or "Untitled Video"
    clean_title = unique_project_title(db, current_user.id, "video_dub", raw_title)
    project = Project(user_id=current_user.id, type="video_dub", title=clean_title, status="uploaded")
    db.add(project)
    db.commit()
    db.refresh(project)

    clean_ext = ext.lstrip(".").lower()
    dest = storage_service._safe_join(
        storage_service._project_dir(current_user.id, project.id),
        f"source.{clean_ext}",
    )
    try:
        await asyncio.to_thread(
            storage_service.stream_upload_to_file,
            file,
            dest,
            MAX_VIDEO_UPLOAD_BYTES,
            "Video file exceeds 100 MB limit.",
            "Uploaded video file is empty.",
        )
    except Exception:
        storage_service.delete_project_files(current_user.id, project.id)
        db.delete(project)
        db.commit()
        raise

    project.source_file_url = dest.relative_to(storage_service._storage_root()).as_posix()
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
    current_user: User = Depends(get_current_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    return _build_status_out(db, current_user, project)


@router.get("/projects/{project_id}/poster", response_model=None)
def get_video_poster(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    project = _get_user_video_project(db, current_user, project_id)
    poster_path = storage_service.get_video_poster_path(current_user.id, project.id)
    if not poster_path.is_file():
        raise HTTPException(status_code=404, detail="Poster image not found.")
    return FileResponse(path=str(poster_path), media_type="image/jpeg")


@router.patch("/projects/{project_id}", response_model=VideoProjectRenameOut)
def rename_video_project(
    project_id: str,
    req: RenameVideoProjectRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> VideoProjectRenameOut:
    project = _get_user_video_project(db, current_user, project_id)
    project.title = req.title
    db.commit()
    db.refresh(project)
    return VideoProjectRenameOut(id=project.id, title=project.title)


@router.delete("/projects/{project_id}")
def delete_video_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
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
    current_user: User = Depends(get_current_user),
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
    if not integ.indextts_url or not integ.indextts_token_encrypted:
        raise HTTPException(
            status_code=400,
            detail="Video Dubbing requires a connected Google Colab GPU worker in Settings. For fast captions without a GPU, use Transcribe & Subtitles.",
        )
    worker_url = integ.indextts_url
    worker_token = decrypt_secret(integ.indextts_token_encrypted)
    if not worker_token:
        raise HTTPException(status_code=400, detail="Colab worker token could not be decrypted.")

    meta = storage_service.load_video_meta(current_user.id, project.id) or {}
    full_dur = float(meta.get("duration_sec") or 30.0)
    if req.clip_start_sec is not None or req.clip_end_sec is not None:
        st_s = float(req.clip_start_sec or 0.0)
        en_s = float(req.clip_end_sec if req.clip_end_sec is not None else full_dur)
        if st_s < 0.0 or en_s <= st_s or en_s > full_dur + 0.5:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid clip range ({st_s:.1f}s - {en_s:.1f}s) for {full_dur:.1f}s video.",
            )
        dur_est = max(1.0, en_s - st_s)
    else:
        st_s, en_s = None, None
        dur_est = full_dur

    state.update(
        {
            "state": "running",
            "stage": "Waiting in queue...",
            "percent": 0,
            "current_step": 0,
            "total_steps": 0,
            "target_language": req.target_language,
            "tts_engine": req.tts_engine,
            "bg_volume": req.bg_volume,
            "warning": warning,
            "error": None,
        }
    )

    meta["tts_engine"] = req.tts_engine
    meta["target_language"] = req.target_language
    meta["bg_volume"] = req.bg_volume
    storage_service.save_video_meta(current_user.id, project.id, meta)

    project.status = "processing"
    project.completed_at = None
    db.commit()

    init_eta = estimate_initial_eta("video", dur_est, req.tts_engine)

    def _on_cancel() -> None:
        state["state"] = "cancelled"
        state["stage"] = "Stopped"
        state["error"] = None

    job_queue.enqueue(
        project_id=project.id,
        job_type="video",
        initial_eta_seconds=init_eta,
        coro_factory=lambda qentry: _run_video_dub_job(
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
            include_subtitles=req.include_subtitles,
            clip_start_sec=st_s,
            clip_end_sec=en_s,
            fast_separation=req.fast_separation,
            queue_entry=qentry,
        ),
        on_cancel_cb=_on_cancel,
    )
    return _build_status_out(db, current_user, project)


@router.post("/projects/{project_id}/transcribe")
async def transcribe_video_nova3(
    project_id: str,
    diarize: bool = Query(default=True),
    language: str = Query(default="multi"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, object]:
    """Extract compact MP3 audio from an uploaded video and generate Nova-3 transcripts + SRT/VTT/TXT."""
    import shutil
    import subprocess
    import tempfile

    project = _get_user_video_project(db, current_user, project_id)
    integ = db.query(UserIntegration).filter(UserIntegration.user_id == current_user.id).first()
    if integ is None or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Add your Deepgram API key in Settings first.")
    dg_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not dg_key:
        raise HTTPException(status_code=400, detail="Deepgram API key could not be decrypted.")

    video_path = storage_service.get_source_video_path(current_user.id, project.id)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(status_code=500, detail="ffmpeg is required for audio extraction.")

    with tempfile.TemporaryDirectory() as tmpdir:
        mp3_path = Path(tmpdir) / "audio.mp3"
        proc = await asyncio.to_thread(
            subprocess.run,
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(mp3_path)],
            capture_output=True,
        )
        if proc.returncode != 0 or not mp3_path.is_file():
            raise HTTPException(status_code=500, detail="Could not extract audio from video.")
        audio_bytes = mp3_path.read_bytes()

    res = await deepgram_service.transcribe_nova3(
        api_key=dg_key,
        audio_bytes=audio_bytes,
        content_type="audio/mpeg",
        diarize=diarize,
        language=language,
    )
    proj_dir = video_path.parent
    (proj_dir / "subtitles.srt").write_text(str(res["srt"]), encoding="utf-8")
    (proj_dir / "subtitles.vtt").write_text(str(res["vtt"]), encoding="utf-8")
    (proj_dir / "transcript.txt").write_text(str(res["txt"]), encoding="utf-8")
    db.add(
        UsageLog(
            user_id=current_user.id,
            provider="deepgram",
            operation="video_transcribe_nova3",
            chars_or_seconds=float(len(audio_bytes) / 1024.0),
            status="success",
        )
    )
    db.commit()
    return res


@router.get("/projects/{project_id}/transcript/download", response_model=None)
def download_video_transcript(
    project_id: str,
    fmt: str = Query(default="srt"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    project = _get_user_video_project(db, current_user, project_id)
    video_path = storage_service.get_source_video_path(current_user.id, project.id)
    clean_fmt = fmt.strip().lower()
    if clean_fmt not in ("srt", "vtt", "txt"):
        raise HTTPException(status_code=400, detail="Format must be srt, vtt, or txt.")
    fname = f"subtitles.{clean_fmt}" if clean_fmt in ("srt", "vtt") else "transcript.txt"
    target = video_path.parent / fname
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Transcript has not been generated yet.")
    return FileResponse(path=str(target), media_type="text/plain; charset=utf-8", filename=fname)


@router.post("/projects/{project_id}/cancel", response_model=VideoJobStatusOut)
def cancel_dub_job(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    res = job_queue.cancel(project.id)
    state = _get_job_state(project.id, current_user.id)
    if res in ("cancelled", "cancelling"):
        state["state"] = "cancelled"
        state["stage"] = "Stopped"
        state["error"] = None
    return _build_status_out(db, current_user, project)


@router.get("/projects/{project_id}/subtitles.vtt", response_model=None)
def get_video_subtitles_vtt(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    project = _get_user_video_project(db, current_user, project_id)
    final_path = storage_service.get_final_dubbed_video_path(current_user.id, project.id, must_exist=False)
    vtt_path = final_path.parent / "subtitles.vtt"
    if not vtt_path.is_file():
        return Response(content="WEBVTT\n\n", media_type="text/vtt")
    return FileResponse(path=str(vtt_path), media_type="text/vtt")


@router.get("/projects/{project_id}/status", response_model=VideoJobStatusOut)
def get_dub_status(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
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
    current_user: User = Depends(get_current_user),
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
    current_user: User = Depends(get_current_user),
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
    current_user: User = Depends(get_current_user),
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
    current_user: User = Depends(get_current_user),
) -> VideoJobStatusOut:
    project = _get_user_video_project(db, current_user, project_id)
    state = _get_job_state(project.id, current_user.id)
    if state["state"] == "running":
        raise HTTPException(status_code=409, detail="A dubbing job is already running.")

    state["state"] = "running"
    state["stage"] = "Waiting in queue..."
    state["percent"] = 0
    state["error"] = None

    job_queue.enqueue(
        project_id=project.id,
        job_type="video",
        initial_eta_seconds=15,
        coro_factory=lambda _qe: _run_rebuild_dub_job(request.app.dependency_overrides, current_user.id, project.id),
    )
    return _build_status_out(db, current_user, project)
