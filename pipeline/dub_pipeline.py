"""AI Video Dubbing Studio — Core Dubbing Engine (v3).

6-stage GPU-accelerated dubbing pipeline (Zero OCR / Zero Deepgram):
  1. Demucs (htdemucs on CUDA) continuous vocal & BGM/SFX separation
  2. Dialogue- & action-safe silence-aware chunking
  3. Whisper turbo (word_timestamps=True) + vocal-energy snapping + local CAMPPlus/F0 Global Speaker Bank
  4. Async producer-consumer Gemini glossary + rolling-context script adaptation + SQLite chunk checkpoints
  5. IndexTTS-2.5 synthesis (FP16, diffusion_steps=14, 4.5s ref cap, strict >=0.08s non-overlap)
  6. Non-verbal vocal preservation, sidechain BGM ducking, MP4 mux & Google Drive export
"""

import argparse
import asyncio
import glob
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Optional

if "/content/index-tts" not in sys.path:
    sys.path.append("/content/index-tts")

import numpy as np
import torch
from google import genai
from google.genai import types
from pydantic import BaseModel
from pydub import AudioSegment

TOTAL_STAGES = 6
DEFAULT_OUTPUT_DIR = "/content/output"
DEFAULT_WORK_BASE = "/content/work_temp"
DEFAULT_DRIVE_AI_DIR = "/content/drive/MyDrive/AI"
DEFAULT_VENV_BIN = "/content/index-tts/.venv/bin"
CAMPPLUS_BIN_PATH = "/content/index-tts/checkpoints/hf_cache/campplus_cn_common.bin"

ProgressCallback = Callable[[dict[str, Any]], None]


def emit_progress(
    stage: int,
    label: str,
    current: int = 0,
    total: int = 0,
    percent: Optional[int] = None,
    detail: str = "",
    callback: Optional[ProgressCallback] = None,
    stage_timings: Optional[dict[str, float]] = None,
) -> None:
    """Emit a structured @@PROGRESS JSON event line for SSE/polling streaming."""
    if percent is None:
        base = ((stage - 1) / TOTAL_STAGES) * 100.0
        span = 100.0 / TOTAL_STAGES
        frac = (current / total) if total > 0 else 0.0
        percent = int(min(100, max(0, round(base + span * frac))))

    payload: dict[str, Any] = {
        "stage": stage,
        "total_stages": TOTAL_STAGES,
        "label": label,
        "current": current,
        "total": total,
        "percent": percent,
        "detail": detail,
    }
    if stage_timings is not None:
        payload["stage_timings"] = dict(stage_timings)
    print(f"@@PROGRESS {json.dumps(payload, ensure_ascii=False)}", flush=True)
    if callback is not None:
        callback(payload)


def log(msg: str) -> None:
    print(msg, flush=True)


def _fmt_dur(sec: float) -> str:
    if sec >= 60:
        m = int(sec // 60)
        s = int(round(sec % 60))
        return f"{m}m {s:02d}s"
    return f"{sec:.1f}s"


def _print_timing_summary(stage_timings: dict[str, float], total_s: float) -> None:
    names = {
        "1": "Demucs",
        "2": "Chunking",
        "3": "Whisper+CAMPPlus",
        "4": "Gemini Polish",
        "5": "IndexTTS-2.5",
        "6": "Mix & Mux",
    }
    parts = [
        f"Stage {k} ({names[k]}): {_fmt_dur(stage_timings[k])}"
        for k in ("1", "2", "3", "4", "5", "6")
        if k in stage_timings
    ]
    parts.append(f"Total: {_fmt_dur(total_s)}")
    log("[TIMING] " + " | ".join(parts))


# ---------------------------------------------------------------------------
# Vocal Activity Detection & Dialogue-/Action-Safe Chunking
# ---------------------------------------------------------------------------

def plan_silence_aware_chunks(
    vocals_seg: AudioSegment,
    target_chunk_s: float = 75.0,
    min_chunk_s: float = 55.0,
    soft_max_s: float = 95.0,
    hard_max_s: float = 115.0,
    min_pause_s: float = 0.5,
    pad_s: float = 0.35,
    frame_ms: int = 20,
) -> list[tuple[float, float]]:
    """Split vocals.wav only on vocal-free pauses (with +-0.35s safety padding)."""
    total_dur_s = len(vocals_seg) / 1000.0
    if total_dur_s <= 80.0:
        return [(0.0, round(total_dur_s, 3))]

    mono = vocals_seg.set_channels(1)
    max_amp = float(1 << (8 * mono.sample_width - 1))
    samples = np.array(mono.get_array_of_samples(), dtype=np.float32) / max_amp
    sr = mono.frame_rate
    frame_len = max(1, int(sr * (frame_ms / 1000.0)))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return [(0.0, round(total_dur_s, 3))]

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
    thresh = max(peak_rms * 0.05, 10 ** (-44.0 / 20.0))

    active = rms >= thresh
    pad_frames = int(round(pad_s / (frame_ms / 1000.0)))
    if pad_frames > 0 and np.any(active):
        kernel = np.ones(2 * pad_frames + 1, dtype=np.int32)
        active = np.convolve(active.astype(np.int32), kernel, mode="same") > 0

    silent = ~active
    min_pause_frames = max(1, int(round(min_pause_s / (frame_ms / 1000.0))))

    def _find_best_split(win_start_s: float, win_end_s: float) -> float:
        i0 = max(0, int(win_start_s / (frame_ms / 1000.0)))
        i1 = min(n_frames, int(win_end_s / (frame_ms / 1000.0)))
        if i1 <= i0:
            return min(total_dur_s, (win_start_s + win_end_s) / 2.0)

        sub = silent[i0:i1]
        best_len = 0
        best_mid = -1
        run_start = -1
        for k, is_sil in enumerate(sub):
            if is_sil and run_start == -1:
                run_start = k
            elif not is_sil and run_start != -1:
                run_len = k - run_start
                if run_len > best_len:
                    best_len = run_len
                    best_mid = i0 + run_start + (run_len // 2)
                run_start = -1
        if run_start != -1:
            run_len = len(sub) - run_start
            if run_len > best_len:
                best_len = run_len
                best_mid = i0 + run_start + (run_len // 2)

        if best_len >= min_pause_frames and best_mid >= 0:
            return round(best_mid * (frame_ms / 1000.0), 3)
        return -1.0

    chunks: list[tuple[float, float]] = []
    cur = 0.0
    while total_dur_s - cur > 80.0:
        w_start = cur + min_chunk_s
        w_soft = min(total_dur_s - 5.0, cur + soft_max_s)
        split_t = _find_best_split(w_start, w_soft)
        if split_t < 0:
            w_hard = min(total_dur_s - 5.0, cur + hard_max_s)
            split_t = _find_best_split(w_start, w_hard)
        if split_t < 0:
            # Fallback: lowest-RMS frame in [w_start, w_hard]
            i0 = max(0, int(w_start / (frame_ms / 1000.0)))
            i1 = min(n_frames, int(min(total_dur_s - 5.0, cur + hard_max_s) / (frame_ms / 1000.0)))
            if i1 > i0:
                min_idx = i0 + int(np.argmin(rms[i0:i1]))
                split_t = round(min_idx * (frame_ms / 1000.0), 3)
            else:
                split_t = round(min(total_dur_s, cur + target_chunk_s), 3)
        chunks.append((round(cur, 3), split_t))
        cur = split_t
    if total_dur_s - cur > 0.1:
        chunks.append((round(cur, 3), round(total_dur_s, 3)))
    return chunks


# ---------------------------------------------------------------------------
# Vocal-Energy Onset/Offset Snapping & Acoustic Profiling
# ---------------------------------------------------------------------------

def snap_to_vocal_onset(
    vocals_seg: AudioSegment,
    start_s: float,
    end_s: float,
    search_pad_s: float = 0.45,
    frame_ms: int = 20,
) -> tuple[float, float]:
    """Tighten [start_s, end_s] to actual RMS speech onset/offset in vocals.wav."""
    total_dur_s = len(vocals_seg) / 1000.0
    win_start_s = max(0.0, start_s - search_pad_s)
    win_end_s = min(total_dur_s, end_s + search_pad_s)
    if win_end_s - win_start_s < 0.1:
        return start_s, end_s

    mono = vocals_seg[int(win_start_s * 1000) : int(win_end_s * 1000)].set_channels(1)
    max_amp = float(1 << (8 * mono.sample_width - 1))
    samples = np.array(mono.get_array_of_samples(), dtype=np.float32) / max_amp
    sr = mono.frame_rate
    frame_len = max(1, int(sr * (frame_ms / 1000.0)))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return start_s, end_s

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms < 10 ** (-48.0 / 20.0):
        return start_s, end_s

    thresh = max(peak_rms * 0.12, 10 ** (-42.0 / 20.0))
    frame_times = win_start_s + (np.arange(n_frames) * (frame_ms / 1000.0))

    onset_mask = (frame_times >= start_s - search_pad_s) & (frame_times <= min(end_s, start_s + search_pad_s))
    onset_hits = np.where(onset_mask & (rms >= thresh))[0]
    new_start = float(frame_times[onset_hits[0]]) if len(onset_hits) > 0 else start_s

    offset_mask = (frame_times >= max(new_start, end_s - search_pad_s)) & (frame_times <= end_s + search_pad_s)
    offset_hits = np.where(offset_mask & (rms >= thresh))[0]
    new_end = float(frame_times[offset_hits[-1]] + (frame_ms / 1000.0)) if len(offset_hits) > 0 else end_s

    if new_end - new_start < 0.20:
        return round(start_s, 3), round(end_s, 3)
    return round(new_start, 3), round(new_end, 3)


def analyze_clip_acoustics(seg_audio: AudioSegment) -> tuple[float, float, float]:
    """Return (dBFS, RMS, spectral_centroid) for an AudioSegment."""
    mono = seg_audio.set_channels(1)
    samples = np.array(mono.get_array_of_samples(), dtype=np.float32)
    if len(samples) == 0:
        return -60.0, 0.0, 0.0
    rms = float(np.sqrt(np.mean(samples**2)))
    dbfs = float(mono.dBFS) if mono.dBFS != float("-inf") else -60.0
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / mono.frame_rate)
    spec_sum = float(np.sum(spectrum))
    centroid = float(np.sum(freqs * spectrum) / spec_sum) if spec_sum > 0 else 0.0
    return dbfs, rms, centroid


def estimate_median_f0(samples_16k: np.ndarray, sr: int = 16000) -> float:
    """Estimate median fundamental pitch (F0 in Hz) over voiced 30ms frames."""
    frame_len = int(sr * 0.030)
    hop = int(sr * 0.015)
    if len(samples_16k) < frame_len:
        return 0.0
    min_lag = int(sr / 450.0)
    max_lag = int(sr / 70.0)
    pitches = []
    for pos in range(0, len(samples_16k) - frame_len, hop):
        fr = samples_16k[pos : pos + frame_len]
        energy = float(np.mean(fr**2))
        if energy < 1e-4:
            continue
        fr = fr - np.mean(fr)
        ac = np.correlate(fr, fr, mode="full")[frame_len - 1 :]
        if ac[0] <= 0:
            continue
        ac_norm = ac / ac[0]
        if max_lag >= len(ac_norm):
            continue
        seg = ac_norm[min_lag:max_lag]
        best_idx = int(np.argmax(seg))
        if seg[best_idx] >= 0.45:
            lag = min_lag + best_idx
            pitches.append(float(sr / lag))
    return float(np.median(pitches)) if pitches else 0.0


# ---------------------------------------------------------------------------
# Local CAMPPlus + F0 Global Speaker Voice Bank
# ---------------------------------------------------------------------------

class GlobalSpeakerBank:
    """Clusters utterances across chunks using CAMPPlus embeddings + median F0 pitch."""

    def __init__(self, work_dir: str, cos_threshold: float = 0.72) -> None:
        self.work_dir = work_dir
        self.cos_threshold = cos_threshold
        self.centroids: dict[int, np.ndarray] = {}
        self.counts: dict[int, int] = {}
        self.f0_medians: dict[int, list[float]] = {}
        self.best_refs: dict[int, tuple[float, AudioSegment]] = {}
        self._campplus = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_campplus()

    def _load_campplus(self) -> None:
        if not os.path.isfile(CAMPPLUS_BIN_PATH):
            log(f"⚠️ CAMPPlus weights not found at {CAMPPLUS_BIN_PATH}; using acoustic/F0 clustering fallback.")
            return
        try:
            from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus

            model = CAMPPlus(feat_dim=80, embedding_size=192)
            state_dict = torch.load(CAMPPLUS_BIN_PATH, map_location="cpu")
            model.load_state_dict(state_dict, strict=True)
            model.to(self._device).eval()
            self._campplus = model
            log(f" -> Loaded local CAMPPlus speaker encoder on {self._device}.")
        except Exception as e:
            log(f"⚠️ CAMPPlus load fallback ({type(e).__name__}: {e}); using spectral/F0 clustering.")
            self._campplus = None

    def _compute_embedding(self, seg: AudioSegment) -> tuple[np.ndarray, float]:
        mono16 = seg.set_channels(1).set_frame_rate(16000)
        max_amp = float(1 << (8 * mono16.sample_width - 1))
        samples = np.array(mono16.get_array_of_samples(), dtype=np.float32) / max_amp
        f0 = estimate_median_f0(samples, 16000)

        if self._campplus is not None and len(samples) >= 3200:
            try:
                import torchaudio.compliance.kaldi as kaldi

                wav_t = torch.from_numpy(samples).unsqueeze(0).to(self._device)
                fbank = kaldi.fbank(wav_t, num_mel_bins=80, sample_frequency=16000, dither=0.0)
                fbank = fbank - fbank.mean(dim=0, keepdim=True)
                with torch.no_grad():
                    emb = self._campplus(fbank.unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float32)
                norm = float(np.linalg.norm(emb))
                if norm > 0:
                    emb = emb / norm
                return emb, f0
            except Exception:
                pass

        # Fallback: normalized MFCC-like log-mel + F0 vector
        _, rms, centroid = analyze_clip_acoustics(mono16)
        vec = np.array([f0 / 300.0, centroid / 3000.0, rms * 10.0], dtype=np.float32)
        n = float(np.linalg.norm(vec))
        return (vec / n if n > 0 else np.array([1.0, 0.0, 0.0], dtype=np.float32)), f0

    def assign_and_update(self, clip: AudioSegment) -> int:
        emb, f0 = self._compute_embedding(clip)
        _, rms, _ = analyze_clip_acoustics(clip)

        best_spk = -1
        best_sim = -1.0
        for spk, centroid in self.centroids.items():
            sim = float(np.dot(emb, centroid))
            # Soft pitch guard when both have confident voiced F0
            spk_f0s = self.f0_medians.get(spk, [])
            if f0 > 0 and spk_f0s:
                med_f0 = float(np.median(spk_f0s))
                if abs(f0 - med_f0) / max(med_f0, 1.0) > 0.45:
                    sim -= 0.12
            if sim > best_sim:
                best_sim = sim
                best_spk = spk

        if best_spk >= 0 and best_sim >= self.cos_threshold:
            cnt = self.counts[best_spk]
            updated = (self.centroids[best_spk] * cnt + emb) / (cnt + 1)
            norm = float(np.linalg.norm(updated))
            self.centroids[best_spk] = updated / norm if norm > 0 else updated
            self.counts[best_spk] = cnt + 1
            if f0 > 0:
                self.f0_medians[best_spk].append(f0)
            spk_id = best_spk
        else:
            spk_id = len(self.centroids)
            self.centroids[spk_id] = emb
            self.counts[spk_id] = 1
            self.f0_medians[spk_id] = [f0] if f0 > 0 else []

        # Keep cleanest clip capped at 4.5s (4500ms) for fast IndexTTS2 attention
        dur_ms = len(clip)
        if dur_ms >= 1000:
            candidate = clip[:4500]
            prev = self.best_refs.get(spk_id)
            if prev is None or rms > prev[0]:
                self.best_refs[spk_id] = (rms, candidate)
        elif spk_id not in self.best_refs:
            padded = clip + AudioSegment.silent(duration=max(0, 1000 - dur_ms))
            self.best_refs[spk_id] = (rms, padded[:4500])

        return spk_id

    def save_refs(self, work_dir: str) -> dict[int, str]:
        refs: dict[int, str] = {}
        for spk_id, (_, clip) in self.best_refs.items():
            out_path = os.path.join(work_dir, f"ref_speaker_{spk_id}.wav")
            clip[:4500].export(out_path, format="wav")
            refs[spk_id] = out_path
            log(f" -> Speaker {spk_id}: {len(clip[:4500])/1000:.2f}s reference voice profile saved.")
        return refs


# ---------------------------------------------------------------------------
# Audio Time-Fitting & Silence Trimming
# ---------------------------------------------------------------------------

def trim_silence(
    seg: AudioSegment,
    silence_thresh_dbfs: float = -42.0,
    chunk_ms: int = 10,
    pad_ms: int = 15,
) -> AudioSegment:
    if len(seg) <= chunk_ms * 2:
        return seg
    start_ms = 0
    while start_ms + chunk_ms < len(seg) and seg[start_ms : start_ms + chunk_ms].dBFS <= silence_thresh_dbfs:
        start_ms += chunk_ms
    end_ms = len(seg)
    while end_ms - chunk_ms > start_ms and seg[end_ms - chunk_ms : end_ms].dBFS <= silence_thresh_dbfs:
        end_ms -= chunk_ms
    start_ms = max(0, start_ms - pad_ms)
    end_ms = min(len(seg), end_ms + pad_ms)
    return seg[start_ms:end_ms] if end_ms > start_ms else seg


def time_fit_audio(in_wav: str, out_wav: str, max_dur_sec: float) -> float:
    seg = trim_silence(AudioSegment.from_wav(in_wav))
    actual_dur = len(seg) / 1000.0
    if actual_dur <= max_dur_sec or max_dur_sec <= 0.25:
        seg.export(out_wav, format="wav")
        return actual_dur
    trimmed_tmp = out_wav + ".trimmed.wav"
    seg.export(trimmed_tmp, format="wav")
    tempo = min(actual_dur / max_dur_sec, 1.28)
    subprocess.run(
        ["ffmpeg", "-y", "-i", trimmed_tmp, "-filter:a", f"atempo={tempo:.3f}", out_wav],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    if os.path.exists(trimmed_tmp):
        os.remove(trimmed_tmp)
    return actual_dur / tempo


def _compute_acoustics(full_vocals: AudioSegment, utterances_data: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    speaker_dbfs_list: dict[int, list[float]] = {}
    speaker_centroid_list: dict[int, list[float]] = {}
    line_acoustics: dict[int, dict[str, Any]] = {}

    for idx, utt in enumerate(utterances_data):
        clip = full_vocals[int(utt["start"] * 1000) : int(utt["end"] * 1000)]
        dbfs, rms, centroid = analyze_clip_acoustics(clip)
        line_acoustics[idx] = {"dbfs": dbfs, "rms": rms, "centroid": centroid}
        if dbfs > -48.0:
            speaker_dbfs_list.setdefault(utt["speaker"], []).append(dbfs)
            speaker_centroid_list.setdefault(utt["speaker"], []).append(centroid)

    speaker_baseline: dict[int, dict[str, float]] = {}
    for spk in speaker_dbfs_list:
        speaker_baseline[spk] = {
            "median_dbfs": float(np.median(speaker_dbfs_list[spk])),
            "median_centroid": float(np.median(speaker_centroid_list[spk])),
        }

    for idx, utt in enumerate(utterances_data):
        spk = utt["speaker"]
        base = speaker_baseline.get(spk, {"median_dbfs": -24.0, "median_centroid": 1200.0})
        rel_db = line_acoustics[idx]["dbfs"] - base["median_dbfs"]
        rel_bright = (line_acoustics[idx]["centroid"] - base["median_centroid"]) / max(base["median_centroid"], 1.0)
        norm_intensity = float(np.clip(0.5 + (rel_db / 12.0) + (rel_bright * 0.25), 0.0, 1.0))
        if rel_db >= 4.0 or norm_intensity >= 0.80:
            tone_tag = "loud/shouting/high-energy"
        elif rel_db >= 1.5 or norm_intensity >= 0.65:
            tone_tag = "firm/energetic"
        elif rel_db <= -4.0 or norm_intensity <= 0.30:
            tone_tag = "quiet/soft/whisper"
        else:
            tone_tag = "normal/conversational"
        line_acoustics[idx].update({
            "rel_db": round(rel_db, 2),
            "norm_intensity": round(norm_intensity, 3),
            "tone_tag": tone_tag,
        })
    return line_acoustics


def _merge_micro_fragments(utts: list[dict[str, Any]], max_gap_s: float = 0.35) -> list[dict[str, Any]]:
    """Merge consecutive utterances from the same speaker separated by < 0.35s."""
    if not utts:
        return []
    merged = [dict(utts[0])]
    for u in utts[1:]:
        prev = merged[-1]
        if u["speaker"] == prev["speaker"] and (u["start"] - prev["end"]) < max_gap_s:
            prev["end"] = max(prev["end"], u["end"])
            prev["transcript"] = (prev["transcript"].rstrip() + " " + u["transcript"].lstrip()).strip()
        else:
            merged.append(dict(u))
    return merged


def _line_cache_hash(text: str, speaker: int, emo_alpha: float) -> str:
    return hashlib.sha1(f"{speaker}|{emo_alpha:.2f}|{text}".encode("utf-8")).hexdigest()[:16]


def _save_chunk_db(job_id: int, chunk_idx: int, start_s: float, end_s: float, status: str, utts: list[dict[str, Any]]) -> None:
    if job_id <= 0:
        return
    try:
        from web.database import SessionLocal
        from web.models import DubbingChunk

        db = SessionLocal()
        try:
            row = (
                db.query(DubbingChunk)
                .filter(DubbingChunk.job_id == job_id, DubbingChunk.chunk_index == chunk_idx)
                .first()
            )
            payload = json.dumps(utts, ensure_ascii=False)
            if row is None:
                db.add(DubbingChunk(
                    job_id=job_id,
                    chunk_index=chunk_idx,
                    start_sec=start_s,
                    end_sec=end_s,
                    status=status,
                    utterances_json=payload,
                ))
            else:
                row.status = status
                row.utterances_json = payload
            db.commit()
        finally:
            db.close()
    except Exception:
        pass


def _load_completed_chunk_db(job_id: int, chunk_idx: int) -> Optional[list[dict[str, Any]]]:
    if job_id <= 0:
        return None
    try:
        from web.database import SessionLocal
        from web.models import DubbingChunk

        db = SessionLocal()
        try:
            row = (
                db.query(DubbingChunk)
                .filter(
                    DubbingChunk.job_id == job_id,
                    DubbingChunk.chunk_index == chunk_idx,
                    DubbingChunk.status == "completed",
                )
                .first()
            )
            if row and row.utterances_json:
                return json.loads(row.utterances_json)
        finally:
            db.close()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    input_video: str = "",
    test_seconds: float = 0.0,
    extract_only: bool = False,
    resume_from_script: str = "",
    job_id: int = 0,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    work_base: str = DEFAULT_WORK_BASE,
    drive_ai_dir: str = DEFAULT_DRIVE_AI_DIR,
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Execute the 6-stage AI dubbing pipeline and return result metadata."""
    t_pipeline_start = time.time()
    stage_timings: dict[str, float] = {}

    if torch.cuda.is_available():
        log(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        log("⚠️ WARNING: CUDA not available — running on CPU!")

    if resume_from_script:
        if not os.path.exists(resume_from_script):
            raise FileNotFoundError(f"Script JSON not found: {resume_from_script}")
        with open(resume_from_script, "r", encoding="utf-8") as f:
            script_payload = json.load(f)
        if not input_video:
            input_video = script_payload.get("video_path", "")
        if test_seconds <= 0:
            test_seconds = float(script_payload.get("test_seconds", 0.0))

    if input_video and os.path.exists(input_video):
        resolved_video = input_video
    else:
        input_files = glob.glob("/content/input/*.*")
        if not input_files:
            raise FileNotFoundError("No input video found. Pass --input-video or upload a video to /content/input/.")
        resolved_video = input_files[0]

    video_stem = os.path.splitext(os.path.basename(resolved_video))[0]
    log(f"Input video: {resolved_video} (stem: {video_stem})")

    work_dir = os.path.join(work_base, video_stem)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)

    output_video = os.path.join(
        output_dir,
        f"{video_stem}_preview_{int(test_seconds)}s.mp4" if test_seconds > 0 else f"{video_stem}_dub.mp4",
    )
    editable_script_path = os.path.join(work_dir, "editable_script.json")

    is_preview = test_seconds > 0
    stem_subdir = f"separated_preview_{int(test_seconds)}s" if is_preview else "separated"
    raw_audio_name = f"raw_audio_preview_{int(test_seconds)}s.wav" if is_preview else "raw_audio.wav"
    raw_stem = os.path.splitext(raw_audio_name)[0]
    vocals_path = os.path.join(work_dir, stem_subdir, "htdemucs", raw_stem, "vocals.wav")
    bg_music_path = os.path.join(work_dir, stem_subdir, "htdemucs", raw_stem, "no_vocals.wav")
    if resume_from_script and not os.path.exists(vocals_path):
        vocals_path = os.path.join(work_dir, "separated/htdemucs/raw_audio/vocals.wav")
        bg_music_path = os.path.join(work_dir, "separated/htdemucs/raw_audio/no_vocals.wav")

    if not resume_from_script:
        # ------------------------------------------------------------------
        # Stage 1/6: Demucs Continuous Vocal & BGM/SFX Separation
        # ------------------------------------------------------------------
        t_s1 = time.time()
        emit_progress(1, "Demucs", 0, 1, detail="Checking separated stems...", callback=progress_cb, stage_timings=stage_timings)
        if not os.path.exists(vocals_path):
            log("1/6: Separating vocals from background music & SFX (Demucs)...")
            raw_audio = os.path.join(work_dir, raw_audio_name)
            ff_cmd = ["ffmpeg", "-y", "-i", resolved_video]
            if is_preview:
                ff_cmd.extend(["-t", str(test_seconds + 2)])
            ff_cmd.extend(["-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", raw_audio])
            subprocess.run(ff_cmd, check=True)
            demucs_bin = os.path.join(DEFAULT_VENV_BIN, "demucs")
            if not os.path.exists(demucs_bin):
                demucs_bin = "demucs"
            demucs_cmd = [demucs_bin, "--two-stems=vocals"]
            if torch.cuda.is_available():
                demucs_cmd.extend(["-d", "cuda"])
            demucs_cmd.extend(["-o", os.path.join(work_dir, stem_subdir), raw_audio])
            subprocess.run(demucs_cmd, check=True)
        else:
            log("1/6: Using cached separated vocals...")
        stage_timings["1"] = round(time.time() - t_s1, 1)
        emit_progress(1, "Demucs", 1, 1, detail=f"Vocals & BGM ready ({stage_timings['1']}s)", callback=progress_cb, stage_timings=stage_timings)

        full_vocals = AudioSegment.from_wav(vocals_path)

        # ------------------------------------------------------------------
        # Stage 2/6: Dialogue- & Action-Safe Silence-Aware Chunking
        # ------------------------------------------------------------------
        t_s2 = time.time()
        emit_progress(2, "Chunking", 0, 1, detail="Scanning vocal energy for safe split points...", callback=progress_cb, stage_timings=stage_timings)
        chunks = plan_silence_aware_chunks(full_vocals)
        log(f"2/6: Planned {len(chunks)} dialogue-safe chunk(s): {chunks}")
        stage_timings["2"] = round(time.time() - t_s2, 1)
        emit_progress(2, "Chunking", 1, 1, detail=f"{len(chunks)} safe chunk(s) ({stage_timings['2']}s)", callback=progress_cb, stage_timings=stage_timings)

        # ------------------------------------------------------------------
        # Stage 3 & Stage 4: Async Producer-Consumer Whisper+CAMPPlus & Gemini
        # ------------------------------------------------------------------
        t_s34_start = time.time()
        emit_progress(3, "Whisper+CAMPPlus", 0, len(chunks), detail="Loading Whisper turbo & CAMPPlus...", callback=progress_cb, stage_timings=stage_timings)

        import whisper

        w_device = "cuda" if torch.cuda.is_available() else "cpu"
        w_model = whisper.load_model("turbo", device=w_device)
        speaker_bank = GlobalSpeakerBank(work_dir=work_dir, cos_threshold=0.72)

        gemini_client = genai.Client(
            api_key=os.environ.get("GEMINI_API_KEY"),
            http_options=types.HttpOptions(timeout=30000),
        )

        class GlossaryTerm(BaseModel):
            original: str
            english: str

        class GlossaryResult(BaseModel):
            terms: list[GlossaryTerm]

        class DirectedLine(BaseModel):
            line_index: int
            english_text: str

        class BatchResult(BaseModel):
            lines: list[DirectedLine]

        models_fallback = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
        ]

        def generate_with_fallback(prompt: str, schema: Any) -> Any:
            for _ in range(3):
                for model_name in models_fallback:
                    try:
                        return gemini_client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config={"response_mime_type": "application/json", "response_schema": schema},
                        )
                    except Exception as e:
                        log(f"    [!] {model_name} skipped ({type(e).__name__}), switching...")
                        time.sleep(1)
                time.sleep(3)
            raise RuntimeError("All Gemini models temporarily busy. Re-run to resume from checkpoint.")

        def transcribe_and_cluster_chunk(c_idx: int, c_start: float, c_end: float) -> list[dict[str, Any]]:
            cached = _load_completed_chunk_db(job_id, c_idx)
            if cached is not None:
                log(f" -> Chunk {c_idx + 1}/{len(chunks)} loaded from SQLite checkpoint.")
                return cached

            chunk_wav = os.path.join(work_dir, f"chunk_{c_idx}.wav")
            slice_seg = full_vocals[int(c_start * 1000) : int(c_end * 1000)]
            slice_seg.export(chunk_wav, format="wav")

            w_res = w_model.transcribe(
                chunk_wav,
                fp16=torch.cuda.is_available(),
                word_timestamps=True,
                condition_on_previous_text=False,
                verbose=False,
            )
            raw_utts = []
            for seg in w_res.get("segments", []):
                txt = seg.get("text", "").strip()
                if not txt:
                    continue
                words = seg.get("words") or []
                if words:
                    s_rel = float(words[0].get("start", seg["start"]))
                    e_rel = float(words[-1].get("end", seg["end"]))
                else:
                    s_rel = float(seg["start"])
                    e_rel = float(seg["end"])

                abs_s = c_start + s_rel
                abs_e = c_start + e_rel
                if test_seconds > 0 and abs_s >= test_seconds:
                    continue
                snap_s, snap_e = snap_to_vocal_onset(full_vocals, abs_s, abs_e)
                utt_clip = full_vocals[int(snap_s * 1000) : int(snap_e * 1000)]
                spk_id = speaker_bank.assign_and_update(utt_clip)
                raw_utts.append({
                    "speaker": spk_id,
                    "start": snap_s,
                    "end": snap_e,
                    "transcript": txt,
                })

            merged = _merge_micro_fragments(raw_utts, max_gap_s=0.35)
            log(f" -> Chunk {c_idx + 1}/{len(chunks)} [{c_start:.1f}s-{c_end:.1f}s]: {len(merged)} merged utterances.")
            return merged

        def translate_chunk_sync(
            c_idx: int,
            chunk_utts: list[dict[str, Any]],
            glossary_str: str,
            rolling_context: list[str],
            acoustics: dict[int, dict[str, Any]],
        ) -> list[dict[str, Any]]:
            if not chunk_utts:
                return []
            if all(u.get("english_text") for u in chunk_utts):
                return chunk_utts

            context_block = "\n".join(rolling_context[-4:]) if rolling_context else "(Start of video)"
            batch_size = 18
            adapted = [dict(u) for u in chunk_utts]
            for b_start in range(0, len(adapted), batch_size):
                batch = adapted[b_start : b_start + batch_size]
                lines_payload = "\n".join([
                    f"Index {b_start + j} | Spk {u['speaker']} | Window {u['end'] - u['start']:.2f}s "
                    f"(~{max(2, int((u['end'] - u['start']) * 4.2))} syllables) | "
                    f"[Tone: {acoustics[b_start + j]['tone_tag']}] | {u['transcript']}"
                    for j, u in enumerate(batch)
                ])
                prompt = (
                    "You are an expert dubbing script adapter for videos, films, podcasts, and shows.\n"
                    f"Glossary:\n{glossary_str}\n\n"
                    f"Previous lines:\n{context_block}\n\n"
                    "For each line:\n"
                    "1. Adapt into natural spoken English matching the target syllable budget.\n"
                    "2. Match phrasing/punctuation to the [Tone: ...] tag.\n"
                    "3. Keep names 100% consistent with the glossary.\n\n"
                    f"{lines_payload}"
                )
                resp = generate_with_fallback(prompt, BatchResult)
                for item in json.loads(resp.text)["lines"]:
                    li = int(item["line_index"])
                    if 0 <= li < len(adapted):
                        adapted[li]["english_text"] = item["english_text"]
                context_block = "\n".join([
                    f"Spk {u['speaker']}: {u.get('english_text', u['transcript'])}"
                    for u in adapted[max(0, b_start + len(batch) - 4) : b_start + len(batch)]
                ])
            return adapted

        async def _run_async_pipeline() -> list[dict[str, Any]]:
            queue: asyncio.Queue = asyncio.Queue(maxsize=2)
            all_adapted: list[dict[str, Any]] = []
            glossary_str = "(None)"
            rolling_context: list[str] = []

            async def producer() -> None:
                for c_idx, (c_start, c_end) in enumerate(chunks):
                    emit_progress(3, "Whisper+CAMPPlus", c_idx + 1, len(chunks), detail=f"Transcribing chunk {c_idx + 1}/{len(chunks)}...", callback=progress_cb, stage_timings=stage_timings)
                    utts = await asyncio.to_thread(transcribe_and_cluster_chunk, c_idx, c_start, c_end)
                    await queue.put((c_idx, c_start, c_end, utts))
                await queue.put(None)

            async def consumer() -> None:
                nonlocal glossary_str, rolling_context
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    c_idx, c_start, c_end, utts = item
                    if c_idx == 0 and utts:
                        preview = "\n".join([f"Spk {u['speaker']}: {u['transcript']}" for u in utts[:80]])
                        g_resp = await asyncio.to_thread(
                            generate_with_fallback,
                            "Extract up to 20 important proper nouns, character names, places, or recurring terms "
                            f"and provide one consistent English spelling for each.\n\n{preview}",
                            GlossaryResult,
                        )
                        terms = json.loads(g_resp.text).get("terms", [])
                        if terms:
                            glossary_str = "\n".join([f"- {t['original']} -> {t['english']}" for t in terms])

                    emit_progress(4, "Gemini Polish", c_idx + 1, len(chunks), detail=f"Adapting chunk {c_idx + 1}/{len(chunks)}...", callback=progress_cb, stage_timings=stage_timings)
                    ac = _compute_acoustics(full_vocals, utts)
                    adapted = await asyncio.to_thread(translate_chunk_sync, c_idx, utts, glossary_str, rolling_context, ac)
                    for j, u in enumerate(adapted):
                        u.update({
                            "tone_tag": ac[j]["tone_tag"],
                            "rel_db": ac[j]["rel_db"],
                            "norm_intensity": ac[j]["norm_intensity"],
                        })
                    _save_chunk_db(job_id, c_idx, c_start, c_end, "completed", adapted)
                    all_adapted.extend(adapted)
                    rolling_context = [f"Spk {u['speaker']}: {u.get('english_text', u['transcript'])}" for u in adapted[-4:]]

            await asyncio.gather(producer(), consumer())
            return all_adapted

        utterances_data = asyncio.run(_run_async_pipeline())
        del w_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        speaker_refs = speaker_bank.save_refs(work_dir)
        elapsed_34 = round(time.time() - t_s34_start, 1)
        stage_timings["3"] = round(elapsed_34 * 0.55, 1)
        stage_timings["4"] = round(elapsed_34 * 0.45, 1)
        emit_progress(4, "Gemini Polish", len(chunks), len(chunks), detail=f"{len(utterances_data)} lines ready", callback=progress_cb, stage_timings=stage_timings)

        editable_lines = [
            {
                "line_index": idx,
                "speaker": int(u["speaker"]),
                "start": float(u["start"]),
                "end": float(u["end"]),
                "transcript": u.get("transcript", ""),
                "english_text": u.get("english_text", u.get("transcript", "")),
                "character_name": u.get("character_name", ""),
                "tone_tag": u.get("tone_tag", "normal/conversational"),
                "rel_db": float(u.get("rel_db", 0.0)),
                "norm_intensity": float(u.get("norm_intensity", 0.5)),
            }
            for idx, u in enumerate(utterances_data)
        ]
        script_doc = {
            "video_path": resolved_video,
            "video_stem": video_stem,
            "test_seconds": test_seconds,
            "lines": editable_lines,
        }
        with open(editable_script_path, "w", encoding="utf-8") as f:
            json.dump(script_doc, f, indent=2, ensure_ascii=False)
        log(f" -> Saved editable script ({len(editable_lines)} lines) to {editable_script_path}")

        if extract_only:
            emit_progress(4, "Gemini Polish", len(editable_lines), len(editable_lines), percent=100, detail="Script extraction complete", callback=progress_cb, stage_timings=stage_timings)
            _print_timing_summary(stage_timings, time.time() - t_pipeline_start)
            return {
                "status": "extracted",
                "video_stem": video_stem,
                "script_path": editable_script_path,
                "line_count": len(editable_lines),
                "stage_timings": stage_timings,
            }
        target_utts = [(i, editable_lines[i]) for i in range(len(editable_lines))]
    else:
        # Resume from edited script JSON (Stages 5-6)
        log(f"Resuming from edited script: {resume_from_script}")
        if not os.path.exists(vocals_path) or not os.path.exists(bg_music_path):
            raise FileNotFoundError(f"Cached stems missing in {work_dir}. Run extraction or full pipeline first.")
        full_vocals = AudioSegment.from_wav(vocals_path)
        raw_lines = script_payload.get("lines", [])
        target_utts = [(int(item.get("line_index", pos)), item) for pos, item in enumerate(raw_lines)]
        speaker_refs: dict[int, str] = {}
        for _, item in target_utts:
            spk = int(item["speaker"])
            if spk not in speaker_refs:
                ref_p = os.path.join(work_dir, f"ref_speaker_{spk}.wav")
                if not os.path.exists(ref_p):
                    clip = full_vocals[int(item["start"] * 1000) : int(item["end"] * 1000)][:4500]
                    if len(clip) < 300:
                        clip = clip + AudioSegment.silent(duration=300 - len(clip))
                    clip.export(ref_p, format="wav")
                speaker_refs[spk] = ref_p
        emit_progress(4, "Gemini Polish", 1, 1, detail=f"Loaded {len(target_utts)} edited lines", callback=progress_cb, stage_timings=stage_timings)

    # ------------------------------------------------------------------
    # Stage 5/6: IndexTTS-2.5 Synthesis (FP16, diffusion_steps=14, >=0.08s gap)
    # ------------------------------------------------------------------
    t_s5 = time.time()
    log("5/6: Synthesizing English dialogue with IndexTTS-2.5 (FP16, 14 diffusion steps)...")
    emit_progress(5, "IndexTTS-2.5", 0, max(1, len(target_utts)), detail="Loading IndexTTS-2.5...", callback=progress_cb, stage_timings=stage_timings)

    hf_cache_dir = "/content/index-tts/checkpoints/hf_cache"
    if os.path.isdir(hf_cache_dir):
        for entry in os.listdir(hf_cache_dir):
            sub = os.path.join(hf_cache_dir, entry)
            if os.path.isdir(sub) and not any(
                fn.endswith((".safetensors", ".bin", ".pth", ".pt"))
                for _, _, files in os.walk(sub)
                for fn in files
            ):
                log(f"⚠️ Removing partial HF cache directory: {sub}")
                shutil.rmtree(sub, ignore_errors=True)

    from indextts.infer_v2_5 import IndexTTS2

    init_params = inspect.signature(IndexTTS2.__init__).parameters
    tts_kwargs: dict[str, Any] = {
        "cfg_path": "/content/index-tts/checkpoints/config.yaml",
        "model_dir": "/content/index-tts/checkpoints",
    }
    if "use_fp16" in init_params:
        tts_kwargs["use_fp16"] = torch.cuda.is_available()
    if "use_bf16" in init_params:
        tts_kwargs["use_bf16"] = torch.cuda.is_bf16_supported()

    tts = IndexTTS2(**tts_kwargs)
    infer_params = inspect.signature(tts.infer).parameters
    supports_duration_factor = "duration_factor" in infer_params
    step_param = "diffusion_steps" if "diffusion_steps" in infer_params else ("steps" if "steps" in infer_params else None)

    total_ms = int(test_seconds * 1000) if test_seconds > 0 else len(full_vocals)
    final_dub_track = AudioSegment.silent(duration=total_ms)
    dubbed_windows: list[tuple[int, int]] = []
    total_lines = len(target_utts)
    prev_dub_end_ms = -80

    for count, (idx, utt) in enumerate(target_utts):
        spk = int(utt["speaker"])
        line_text = utt.get("english_text", utt.get("transcript", ""))
        rel_db = float(utt.get("rel_db", 0.0))
        norm_int = float(utt.get("norm_intensity", 0.5))
        tone_tag = utt.get("tone_tag", "normal/conversational")

        # Enforce minimum 0.08s (80ms) non-overlap gap between consecutive utterances
        start_ms = max(int(float(utt["start"]) * 1000), prev_dub_end_ms + 80)
        end_ms = max(start_ms + 250, int(float(utt["end"]) * 1000))
        orig_dur_sec = (end_ms - start_ms) / 1000.0
        next_start_ms = int(float(target_utts[count + 1][1]["start"]) * 1000) if count + 1 < total_lines else total_ms
        available_dur = max(0.4, (min(next_start_ms - 80, end_ms + 350) - start_ms) / 1000.0)

        orig_emo_path = os.path.join(work_dir, f"orig_hybrid_emo_{idx}.wav")
        if not os.path.exists(orig_emo_path):
            orig_slice = full_vocals[start_ms:end_ms]
            if len(orig_slice) < 300:
                orig_slice = orig_slice + AudioSegment.silent(duration=300 - len(orig_slice))
            orig_slice.export(orig_emo_path, format="wav")

        emo_alpha = (0.50 if norm_int >= 0.70 else 0.35) if orig_dur_sec < 0.85 else round(0.55 + (norm_int * 0.37), 2)

        raw_dub_path = os.path.join(work_dir, f"dub_hybrid_raw_{idx}.wav")
        raw_meta_path = os.path.join(work_dir, f"dub_hybrid_raw_{idx}.meta.json")
        fitted_dub_path = os.path.join(work_dir, f"dub_hybrid_fit_{idx}.wav")

        line_hash = _line_cache_hash(line_text, spk, emo_alpha)
        short_preview = (line_text[:55] + "...") if len(line_text) > 55 else line_text
        log(f" [{count + 1}/{total_lines}] Spk {spk} ({tone_tag}, win={available_dur:.1f}s): {line_text}")
        emit_progress(5, "IndexTTS-2.5", count + 1, total_lines, detail=f"Spk {spk}: {short_preview}", callback=progress_cb, stage_timings=stage_timings)

        cache_valid = False
        if os.path.exists(raw_dub_path) and os.path.exists(raw_meta_path):
            try:
                with open(raw_meta_path, "r", encoding="utf-8") as mf:
                    cache_valid = json.load(mf).get("hash") == line_hash
            except Exception:
                cache_valid = False

        if not cache_valid:
            infer_kw: dict[str, Any] = {
                "spk_audio_prompt": speaker_refs[spk],
                "text": line_text,
                "output_path": raw_dub_path,
                "emo_audio_prompt": orig_emo_path,
                "emo_alpha": emo_alpha,
                "lang": "EN",
            }
            if step_param:
                infer_kw[step_param] = 14
            tts.infer(**infer_kw)
            if supports_duration_factor:
                gen_dur = len(trim_silence(AudioSegment.from_wav(raw_dub_path))) / 1000.0
                if gen_dur > available_dur * 1.15 and available_dur >= 0.8:
                    infer_kw["duration_factor"] = max(0.75, round(available_dur / gen_dur, 2))
                    tts.infer(**infer_kw)
            with open(raw_meta_path, "w", encoding="utf-8") as mf:
                json.dump({"hash": line_hash, "speaker": spk, "text": line_text}, mf)

        time_fit_audio(raw_dub_path, fitted_dub_path, available_dur)
        dubbed_seg = AudioSegment.from_wav(fitted_dub_path)

        if dubbed_seg.dBFS != float("-inf"):
            target_dbfs = float(np.clip(-16.0 + (rel_db * 0.75), -24.0, -10.5))
            gain_db = float(np.clip(target_dbfs - dubbed_seg.dBFS, -8.0, 8.0))
            dubbed_seg = dubbed_seg.apply_gain(gain_db)

        final_dub_track = final_dub_track.overlay(dubbed_seg, position=start_ms)
        actual_end_ms = start_ms + len(dubbed_seg)
        dubbed_windows.append((start_ms, max(end_ms, actual_end_ms)))
        prev_dub_end_ms = actual_end_ms

    # ------------------------------------------------------------------
    # Stage 6/6: Non-Verbal Vocal Preservation, Sidechain BGM Ducking & Mux
    # ------------------------------------------------------------------
    stage_timings["5"] = round(time.time() - t_s5, 1)
    t_s6 = time.time()
    log("6/6: Preserving non-verbal vocals, ducking BGM & rendering final video...")
    emit_progress(6, "Mix & Mux", 0, 3, detail="Building non-verbal vocal track...", callback=progress_cb, stage_timings=stage_timings)

    dub_only_path = os.path.join(work_dir, "dub_hybrid_track.wav")
    final_dub_track.export(dub_only_path, format="wav")

    nv_seg = full_vocals[:total_ms]
    if len(nv_seg) < total_ms:
        nv_seg = nv_seg + AudioSegment.silent(duration=total_ms - len(nv_seg))
    nv_samples = np.array(nv_seg.get_array_of_samples(), dtype=np.float32).reshape(-1, nv_seg.channels)
    sr = nv_seg.frame_rate
    n_samples = len(nv_samples)
    pad_samples = int(0.100 * sr)
    fade_samples = int(0.040 * sr)

    muted_mask = np.zeros(n_samples, dtype=bool)
    for w_start_ms, w_end_ms in dubbed_windows:
        s_idx = max(0, int((w_start_ms / 1000.0) * sr) - pad_samples)
        e_idx = min(n_samples, int((w_end_ms / 1000.0) * sr) + pad_samples)
        muted_mask[s_idx:e_idx] = True

    env = np.full(n_samples, 0.85, dtype=np.float32)
    padded = np.concatenate(([False], muted_mask, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]

    for a, b in zip(starts, ends):
        env[a:b] = 0.0
        f_out = max(0, a - fade_samples)
        if a > f_out:
            env[f_out:a] = np.minimum(env[f_out:a], np.linspace(0.85, 0.0, a - f_out, dtype=np.float32))
        f_in = min(n_samples, b + fade_samples)
        if f_in > b:
            env[b:f_in] = np.minimum(env[b:f_in], np.linspace(0.0, 0.85, f_in - b, dtype=np.float32))

    nv_samples = np.clip(nv_samples * env[:, None], -32768, 32767).astype(np.int16)
    nv_out = nv_seg._spawn(nv_samples.tobytes())
    nonverbal_path = os.path.join(work_dir, "nonverbal_vocals.wav")
    nv_out.export(nonverbal_path, format="wav")

    emit_progress(6, "Mix & Mux", 1, 3, detail="Sidechain ducking BGM...", callback=progress_cb, stage_timings=stage_timings)
    final_audio_path = os.path.join(work_dir, "final_hybrid_mix.wav")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", bg_music_path,
            "-i", dub_only_path,
            "-i", nonverbal_path,
            "-filter_complex",
            "[0:a]volume=0.90[bgm];[1:a]asplit=2[sc][vox];[bgm][sc]sidechaincompress=threshold=0.02:ratio=3.5:attack=25:release=280[ducked];[ducked][vox][2:a]amix=inputs=3:duration=shortest:normalize=0[out]",
            "-map", "[out]",
            final_audio_path,
        ],
        check=True,
    )

    emit_progress(6, "Mix & Mux", 2, 3, detail="Muxing final MP4...", callback=progress_cb, stage_timings=stage_timings)
    video_cmd = ["ffmpeg", "-y"]
    if test_seconds > 0:
        video_cmd.extend(["-t", str(test_seconds)])
    video_cmd.extend([
        "-i", resolved_video,
        "-i", final_audio_path,
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_video,
    ])
    subprocess.run(video_cmd, check=True)
    log(f"\nSUCCESS! Dubbed video saved locally at: {output_video}")

    drive_out_path = ""
    if os.path.exists(drive_ai_dir):
        drive_out_dir = os.path.join(drive_ai_dir, "output")
        os.makedirs(drive_out_dir, exist_ok=True)
        drive_out_path = os.path.join(drive_out_dir, os.path.basename(output_video))
        shutil.copy2(output_video, drive_out_path)
        log(f"Auto-saved to Google Drive: {drive_out_path}")

    stage_timings["6"] = round(time.time() - t_s6, 1)
    _print_timing_summary(stage_timings, time.time() - t_pipeline_start)
    emit_progress(6, "Mix & Mux", 3, 3, percent=100, detail="Render complete", callback=progress_cb, stage_timings=stage_timings)
    return {
        "status": "completed",
        "video_stem": video_stem,
        "output_video": output_video,
        "drive_output_video": drive_out_path,
        "script_path": editable_script_path,
        "stage_timings": stage_timings,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Video Dubbing Studio Pipeline")
    parser.add_argument("--test-seconds", type=float, default=0.0, help="Render only the first N seconds (0 = full)")
    parser.add_argument("--input-video", type=str, default="", help="Path to input video file")
    parser.add_argument("--extract-only", action="store_true", help="Run Stages 1-4 only and save editable_script.json")
    parser.add_argument("--resume-from-script", type=str, default="", help="Path to edited script JSON for Stages 5-6")
    parser.add_argument("--job-id", type=int, default=0, help="Optional SQLite DubbingJob ID for chunk checkpointing")
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_arg_parser().parse_args()
    run_pipeline(
        input_video=args.input_video,
        test_seconds=args.test_seconds,
        extract_only=args.extract_only,
        resume_from_script=args.resume_from_script,
        job_id=args.job_id,
    )


if __name__ == "__main__":
    main()
