"""Persistent SQLite Voice Identity & Character Timeline Registry with Two-Zone Cosine Matching."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

DEMOGRAPHIC_BUCKETS = ("male", "female", "old_lady", "old_man", "kid")
CAST_ROLES = ("narrator", "protagonist", "antagonist", "subordinate")

CURATED_VOICE_POOL: dict[str, list[str]] = {
    "male": [
        "aura-2-apollo-en",
        "aura-2-orion-en",
        "aura-2-arcas-en",
        "aura-2-aries-en",
        "aura-2-hermes-en",
        "aura-2-hyperion-en",
        "aura-2-orpheus-en",
        "aura-2-mars-en",
    ],
    "female": [
        "aura-2-thalia-en",
        "aura-2-helena-en",
        "aura-2-hera-en",
        "aura-2-luna-en",
        "aura-2-iris-en",
        "aura-2-juno-en",
        "aura-2-vesta-en",
        "aura-2-cora-en",
    ],
    "old_man": [
        "aura-2-zeus-en",
        "aura-2-odysseus-en",
        "aura-2-saturn-en",
        "aura-2-atlas-en",
        "aura-2-pluto-en",
    ],
    "old_lady": [
        "aura-2-athena-en",
        "aura-2-minerva-en",
        "aura-2-pandora-en",
        "aura-2-ophelia-en",
    ],
    "kid": [
        "aura-2-andromeda-en",
        "aura-2-phoebe-en",
        "aura-2-asteria-en",
        "aura-2-aurora-en",
    ],
}


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(vec.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(clean))
    if norm <= 1e-9:
        return np.zeros_like(clean, dtype=np.float32)
    return (clean / norm).astype(np.float32)


def _is_norm_ok(vec: Optional[np.ndarray]) -> bool:
    if vec is None or vec.size == 0:
        return False
    if not bool(np.all(np.isfinite(vec))):
        return False
    norm = float(np.linalg.norm(vec))
    return 0.98 <= norm <= 1.02


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = _l2_normalize(a)
    nb = _l2_normalize(b)
    if float(np.linalg.norm(na)) <= 1e-9 or float(np.linalg.norm(nb)) <= 1e-9:
        return 0.0
    return float(np.clip(np.dot(na, nb), -1.0, 1.0))


def _dct_type2_matrix(n_filters: int, n_coeffs: int) -> np.ndarray:
    n = np.arange(n_filters, dtype=np.float32)[None, :]
    k = np.arange(n_coeffs, dtype=np.float32)[:, None]
    mat = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * n_filters))
    mat[0, :] *= math.sqrt(1.0 / n_filters)
    if n_coeffs > 1:
        mat[1:, :] *= math.sqrt(2.0 / n_filters)
    return mat.astype(np.float32)


def _discover_onnx_speaker_model(explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Locate configured or cached ONNX speaker embedding model (ECAPA-TDNN / WeSpeaker)."""
    if explicit_path and explicit_path.is_file():
        return explicit_path
    try:
        from app.core.config import settings

        env_p = (getattr(settings, "SPEAKER_EMBEDDING_ONNX_PATH", "") or "").strip()
        if env_p and Path(env_p).is_file():
            return Path(env_p)
        emb_dir = settings.effective_models_dir / "speaker_embeddings"
        if emb_dir.is_dir():
            for name in ("ecapa_tdnn.onnx", "wespeaker.onnx", "voxceleb_resnet34.onnx"):
                cand = emb_dir / name
                if cand.is_file():
                    return cand
            for cand in sorted(emb_dir.glob("*.onnx")):
                if cand.is_file():
                    return cand
    except Exception:
        pass
    return None


class SpeakerEmbeddingEngine:
    """CPU-safe speaker embedding extractor (ONNX ECAPA/WeSpeaker with zero-centered discriminative fallback)."""

    EMBEDDING_DIM = 40

    def __init__(self, onnx_model_path: Optional[Path] = None) -> None:
        self._onnx_session: Any = None
        self.engine_name = "fallback_non_onnx"
        resolved = _discover_onnx_speaker_model(onnx_model_path)
        if resolved is not None:
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                self._onnx_session = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
                self.engine_name = "onnx_speaker_embedding"
            except Exception as exc:
                self._onnx_session = None
                self.engine_name = "fallback_non_onnx"
                print(f"[SPEAKER_EMB] Failed to load ONNX weights ({resolved}): {exc} — using fallback_non_onnx", flush=True)
        else:
            print("[SPEAKER_EMB] ONNX weights absent — using fallback_non_onnx", flush=True)

    def extract_embedding(self, wav_path: Path) -> Optional[np.ndarray]:
        if not wav_path.is_file():
            return None
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate() or 16000
                ch = wf.getnchannels() or 1
                raw = wf.readframes(wf.getnframes())
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                samples = samples.reshape(-1, ch).mean(axis=1)
            return self.extract_embedding_from_samples(samples, sr)
        except Exception:
            return None

    def extract_embedding_from_samples(self, samples: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        if samples.size < max(256, int(sr * 0.06)):
            return None
        clean_samples = np.nan_to_num(samples.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if float(np.max(np.abs(clean_samples))) <= 1e-6:
            return None

        if self._onnx_session is not None:
            try:
                inp_name = self._onnx_session.get_inputs()[0].name
                x = clean_samples[None, :]
                out = self._onnx_session.run(None, {inp_name: x})[0]
                vec = _l2_normalize(np.asarray(out, dtype=np.float32).reshape(-1))
                if vec.size >= 16 and _is_norm_ok(vec):
                    return vec
            except Exception:
                pass

        # Zero-centered discriminative fallback (MFCC c1..c16 + delta MFCC + centered F0/spectral moments)
        frame_len = min(512, max(128, int(sr * 0.025)))
        hop_len = max(64, frame_len // 2)
        n_frames = max(1, (len(clean_samples) - frame_len) // hop_len + 1)
        win = np.hanning(frame_len).astype(np.float32)

        # Gentle vocal-band emphasis (avoid crushing low-F0 voices under high-frequency noise)
        pre = np.empty_like(clean_samples)
        pre[0] = clean_samples[0]
        pre[1:] = clean_samples[1:] - 0.35 * clean_samples[:-1]

        spectra: list[np.ndarray] = []
        freqs_all = np.fft.rfftfreq(frame_len, d=1.0 / sr)
        vocal_mask = (freqs_all >= 70.0) & (freqs_all <= 4200.0)
        for i in range(n_frames):
            st = i * hop_len
            seg = pre[st : st + frame_len]
            if len(seg) < frame_len:
                seg = np.pad(seg, (0, frame_len - len(seg)))
            mag = np.abs(np.fft.rfft(seg * win)) + 1e-6
            spectra.append(mag[vocal_mask] if np.any(vocal_mask) else mag)
        spec_mat = np.stack(spectra, axis=0)
        frame_sums = np.sum(spec_mat, axis=1, keepdims=True) + 1e-6
        spec_norm = spec_mat / frame_sums

        n_bins = spec_norm.shape[1]
        n_bands = 24
        edges = np.unique(np.linspace(1, n_bins, n_bands + 1, dtype=int))
        while len(edges) < n_bands + 1:
            edges = np.arange(0, n_bands + 1)
        band_energies = []
        for b in range(n_bands):
            lo = int(edges[b]) if b < len(edges) - 1 else b
            hi = int(edges[b + 1]) if b + 1 < len(edges) else lo + 1
            hi = max(lo + 1, min(n_bins, hi))
            lo = min(lo, hi - 1)
            band_energies.append(np.log1p(np.mean(spec_norm[:, lo:hi], axis=1) * 500.0))
        log_bands = np.stack(band_energies, axis=1)  # (T, 24)

        dct_mat = _dct_type2_matrix(n_bands, 17)
        mfcc_all = log_bands @ dct_mat.T  # (T, 17)
        mfcc = mfcc_all[:, 1:17]  # drop c0 DC energy -> zero-centered shape descriptors (T, 16)

        mfcc_mean = np.mean(mfcc, axis=0)
        mfcc_std = np.std(mfcc, axis=0) - 0.35
        if mfcc.shape[0] >= 2:
            delta_m = np.mean(np.diff(mfcc, axis=0), axis=0)[:4]
        else:
            delta_m = np.zeros(4, dtype=np.float32)

        freqs = freqs_all[vocal_mask] if np.any(vocal_mask) else freqs_all
        mean_mag = np.mean(spec_norm, axis=0)
        centroid = float(np.sum(freqs * mean_mag) / max(1e-6, float(np.sum(mean_mag)))) / 4200.0
        cum = np.cumsum(mean_mag)
        roll_idx = int(np.searchsorted(cum, cum[-1] * 0.85))
        rolloff = float(freqs[min(roll_idx, len(freqs) - 1)]) / 4200.0

        from app.services import dubbing_service

        f0 = dubbing_service.estimate_f0_hz_from_samples(clean_samples, sr) or 160.0
        f0_centered = float(np.clip((f0 - 165.0) / 55.0, -2.5, 2.5))
        extra_4 = np.array(
            [
                f0_centered * 2.0,
                (centroid - 0.22) * 8.0,
                (rolloff - 0.40) * 6.0,
                float(np.mean(mfcc_std)),
            ],
            dtype=np.float32,
        )

        raw_sig = np.concatenate([mfcc_mean.astype(np.float32), mfcc_std.astype(np.float32), delta_m.astype(np.float32), extra_4])
        # Zero-center across feature dimensions before L2 normalization
        centered = raw_sig - float(np.mean(raw_sig))
        normed = _l2_normalize(centered)
        return normed if _is_norm_ok(normed) else None


class VoiceRegistryService:
    """Atomic SQLite-backed Voice Identity & Speaking Timeline Registry."""

    AUTO_MATCH_THRESHOLD = 0.74
    GRAY_ZONE_THRESHOLD = 0.58
    SHORT_CUE_MAX_SEC = 0.80

    def __init__(
        self,
        db_path: Path,
        embedding_engine: Optional[SpeakerEmbeddingEngine] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.engine = embedding_engine or SpeakerEmbeddingEngine()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS characters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    character_id TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    series_id TEXT DEFAULT '',
                    display_name TEXT NOT NULL,
                    demographic_bucket TEXT NOT NULL,
                    cast_role TEXT NOT NULL,
                    embedding_centroid TEXT NOT NULL,
                    embedding_count INTEGER NOT NULL DEFAULT 1,
                    deepgram_seed_voice_id TEXT NOT NULL,
                    seed_assignment_reason TEXT NOT NULL DEFAULT 'unique_bucket_match',
                    colab_ref_hash TEXT DEFAULT '',
                    default_emo_alpha REAL NOT NULL DEFAULT 0.55,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(project_id, character_id)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS character_timelines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    character_id TEXT NOT NULL,
                    segment_index INTEGER NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    source_text TEXT DEFAULT '',
                    adapted_text TEXT DEFAULT '',
                    emotion_label TEXT DEFAULT 'neutral',
                    rms_db REAL DEFAULT -24.0,
                    match_confidence REAL NOT NULL DEFAULT 1.0,
                    match_source TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            cols = {r["name"] for r in cur.execute("PRAGMA table_info(characters)").fetchall()}
            if "seed_assignment_reason" not in cols:
                cur.execute("ALTER TABLE characters ADD COLUMN seed_assignment_reason TEXT NOT NULL DEFAULT 'unique_bucket_match'")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def list_characters(self, project_id: str, series_id: str = "") -> list[dict[str, Any]]:
        with self._lock:
            if series_id:
                rows = self._conn.execute(
                    "SELECT * FROM characters WHERE project_id = ? OR series_id = ? ORDER BY id ASC",
                    (project_id, series_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM characters WHERE project_id = ? ORDER BY id ASC",
                    (project_id,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["embedding_centroid"] = json.loads(d["embedding_centroid"])
            out.append(d)
        return out

    def list_timelines(self, project_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM character_timelines WHERE project_id = ? ORDER BY segment_index ASC, id ASC",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_character_ref_hash(self, project_id: str, character_id: str, ref_hash: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE characters SET colab_ref_hash = ?, updated_at = ? WHERE project_id = ? AND character_id = ?",
                (ref_hash, time.time(), project_id, character_id),
            )
            self._conn.commit()

    def _allocate_distinct_seed_voice(self, project_id: str, demographic_bucket: str) -> tuple[str, str]:
        bucket = demographic_bucket if demographic_bucket in CURATED_VOICE_POOL else "male"
        used = {
            r["deepgram_seed_voice_id"]
            for r in self._conn.execute(
                "SELECT deepgram_seed_voice_id FROM characters WHERE project_id = ?",
                (project_id,),
            ).fetchall()
        }
        for vid in CURATED_VOICE_POOL[bucket]:
            if vid not in used:
                return vid, "unique_bucket_match"
        fallback_order = (
            ("male", "old_man", "kid", "female", "old_lady")
            if bucket in ("male", "old_man")
            else ("female", "kid", "old_lady", "male", "old_man")
        )
        for b in fallback_order:
            for vid in CURATED_VOICE_POOL[b]:
                if vid not in used:
                    return vid, "cross_bucket_fallback"
        pool = CURATED_VOICE_POOL[bucket]
        return pool[len(used) % len(pool)], "pool_exhausted_reuse"

    def match_or_enroll_cue(
        self,
        *,
        project_id: str,
        segment_index: int,
        start_sec: float,
        end_sec: float,
        source_text: str = "",
        adapted_text: str = "",
        embedding: Optional[np.ndarray] = None,
        demographic_bucket: str = "male",
        cast_role: str = "subordinate",
        emotion_label: str = "neutral",
        rms_db: float = -24.0,
        snr_db: float = 12.0,
        series_id: str = "",
        adjacent_character_id: Optional[str] = None,
        gray_zone_confirm_fn: Optional[Callable[[dict[str, Any]], tuple[str, str]]] = None,
        default_emo_alpha: float = 0.55,
    ) -> dict[str, Any]:
        """Match cue against existing characters using two-zone cosine thresholds + short-cue guard."""
        dur = round(max(0.05, float(end_sec) - float(start_sec)), 3)
        bucket = demographic_bucket if demographic_bucket in DEMOGRAPHIC_BUCKETS else "male"
        role = cast_role if cast_role in CAST_ROLES else "subordinate"
        now = time.time()

        existing = self.list_characters(project_id, series_id=series_id)
        best_char: Optional[dict[str, Any]] = None
        best_sim = -1.0
        if embedding is not None and existing:
            for ch in existing:
                cen = np.asarray(ch["embedding_centroid"], dtype=np.float32)
                sim = cosine_similarity(embedding, cen)
                if sim > best_sim:
                    best_sim = sim
                    best_char = ch

        chosen_char: Optional[dict[str, Any]] = None
        match_source = "new_character"
        match_conf = 1.0

        # 1. Short-cue guard: never mint a new character solely from a < 0.8s exclamation
        if dur < self.SHORT_CUE_MAX_SEC and existing:
            if best_char is not None:
                chosen_char = best_char
                match_conf = round(max(0.0, best_sim), 3)
            elif adjacent_character_id:
                chosen_char = next((c for c in existing if c["character_id"] == adjacent_character_id), existing[-1])
                match_conf = 0.5
            else:
                chosen_char = existing[-1]
                match_conf = 0.5
            match_source = "short_cue_inherit"

        # 2. Auto-match (sim >= 0.74)
        elif best_char is not None and best_sim >= self.AUTO_MATCH_THRESHOLD:
            chosen_char = best_char
            match_source = "embedding_auto"
            match_conf = round(best_sim, 3)

        # 3. Gray zone (0.58 <= sim < 0.74)
        elif best_char is not None and best_sim >= self.GRAY_ZONE_THRESHOLD:
            confirmed_bucket = bucket
            confirmed_role = role
            if gray_zone_confirm_fn is not None:
                try:
                    confirmed_bucket, confirmed_role = gray_zone_confirm_fn(best_char)
                except Exception:
                    pass
            if confirmed_bucket == best_char["demographic_bucket"]:
                chosen_char = best_char
                match_source = "gray_zone_gemini"
                match_conf = round(best_sim, 3)
            else:
                bucket = confirmed_bucket if confirmed_bucket in DEMOGRAPHIC_BUCKETS else bucket
                role = confirmed_role if confirmed_role in CAST_ROLES else role

        with self._lock:
            if chosen_char is None:
                count_rows = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM characters WHERE project_id = ?",
                    (project_id,),
                ).fetchone()
                next_num = int(count_rows["cnt"]) + 1
                char_id = f"char_{next_num:03d}"
                seed_vid, seed_reason = self._allocate_distinct_seed_voice(project_id, bucket)
                emb_vec = _l2_normalize(embedding) if embedding is not None else np.zeros(40, dtype=np.float32)
                if next_num == 1 and role == "subordinate":
                    role = "protagonist"
                self._conn.execute(
                    """
                    INSERT INTO characters (
                        character_id, project_id, series_id, display_name, demographic_bucket,
                        cast_role, embedding_centroid, embedding_count, deepgram_seed_voice_id,
                        seed_assignment_reason, colab_ref_hash, default_emo_alpha, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?)
                    """,
                    (
                        char_id,
                        project_id,
                        series_id,
                        f"Character {next_num}",
                        bucket,
                        role,
                        json.dumps(emb_vec.tolist()),
                        1,
                        seed_vid,
                        seed_reason,
                        float(default_emo_alpha),
                        now,
                        now,
                    ),
                )
                chosen_char = {
                    "character_id": char_id,
                    "project_id": project_id,
                    "series_id": series_id,
                    "display_name": f"Character {next_num}",
                    "demographic_bucket": bucket,
                    "cast_role": role,
                    "deepgram_seed_voice_id": seed_vid,
                    "seed_assignment_reason": seed_reason,
                    "colab_ref_hash": "",
                    "default_emo_alpha": float(default_emo_alpha),
                }
                match_source = "new_character"
                match_conf = 1.0
            else:
                char_id = chosen_char["character_id"]
                # Guard centroid against noisy, clipped, short, or extreme-emotion (shouting/whisper) turns
                extreme_emotions = {"angry", "desperate", "fearful", "triumphant", "whisper"}
                if (
                    match_source in ("embedding_auto", "gray_zone_gemini")
                    and embedding is not None
                    and dur >= 1.2
                    and snr_db >= 10.0
                    and -40.0 <= rms_db <= -3.0
                    and str(emotion_label or "").strip().lower() not in extreme_emotions
                ):
                    old_cen = np.asarray(chosen_char["embedding_centroid"], dtype=np.float32)
                    cnt = max(1, int(chosen_char.get("embedding_count") or 1))
                    if old_cen.shape == embedding.shape:
                        new_cen = _l2_normalize((old_cen * cnt + _l2_normalize(embedding)) / float(cnt + 1))
                        self._conn.execute(
                            "UPDATE characters SET embedding_centroid = ?, embedding_count = ?, updated_at = ? WHERE project_id = ? AND character_id = ?",
                            (json.dumps(new_cen.tolist()), cnt + 1, now, project_id, char_id),
                        )

            self._conn.execute(
                """
                INSERT INTO character_timelines (
                    project_id, character_id, segment_index, start_sec, end_sec, duration_sec,
                    source_text, adapted_text, emotion_label, rms_db, match_confidence, match_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    char_id,
                    int(segment_index),
                    float(start_sec),
                    float(end_sec),
                    dur,
                    source_text,
                    adapted_text,
                    emotion_label,
                    float(rms_db),
                    float(match_conf),
                    match_source,
                    now,
                ),
            )
            self._conn.commit()

        return {
            "character_id": chosen_char["character_id"],
            "display_name": chosen_char["display_name"],
            "demographic_bucket": chosen_char["demographic_bucket"],
            "cast_role": chosen_char["cast_role"],
            "deepgram_seed_voice_id": chosen_char["deepgram_seed_voice_id"],
            "seed_assignment_reason": chosen_char.get("seed_assignment_reason") or "unique_bucket_match",
            "colab_ref_hash": chosen_char.get("colab_ref_hash") or "",
            "default_emo_alpha": float(chosen_char.get("default_emo_alpha") or default_emo_alpha),
            "match_confidence": match_conf,
            "match_source": match_source,
        }

    def export_registry_snapshot(self, project_id: str, series_id: str = "") -> dict[str, Any]:
        """Export characters, pairwise cosine matrix, duplicate-seed alerts, and timeline linkage stats."""
        chars = self.list_characters(project_id, series_id=series_id)
        timelines = self.list_timelines(project_id)
        char_ids = {c["character_id"] for c in chars}

        seed_counts: dict[str, int] = {}
        for c in chars:
            sv = str(c.get("deepgram_seed_voice_id") or "")
            seed_counts[sv] = seed_counts.get(sv, 0) + 1
        duplicate_seeds = [sv for sv, cnt in seed_counts.items() if cnt > 1]

        cos_matrix: dict[str, dict[str, float]] = {}
        for c1 in chars:
            v1 = np.asarray(c1["embedding_centroid"], dtype=np.float32)
            cos_matrix[c1["character_id"]] = {}
            for c2 in chars:
                v2 = np.asarray(c2["embedding_centroid"], dtype=np.float32)
                cos_matrix[c1["character_id"]][c2["character_id"]] = round(cosine_similarity(v1, v2), 4)

        match_counts: dict[str, int] = {}
        unlinked = 0
        for tl in timelines:
            ms = str(tl.get("match_source") or "unknown")
            match_counts[ms] = match_counts.get(ms, 0) + 1
            if tl.get("character_id") not in char_ids:
                unlinked += 1

        return {
            "project_id": project_id,
            "character_count": len(chars),
            "has_duplicate_seeds": bool(duplicate_seeds),
            "duplicate_seed_voices": duplicate_seeds,
            "timeline_count": len(timelines),
            "timelines_linked_ok": (unlinked == 0),
            "match_source_counts": match_counts,
            "pairwise_cosine_similarity": cos_matrix,
            "characters": chars,
        }


def detect_embedding_collapse(
    embeddings: list[np.ndarray],
    f0_vals: Optional[list[Optional[float]]] = None,
    cluster_threshold: float = 0.74,
) -> dict[str, Any]:
    """Flag single-cluster collapse or uniformly high off-diagonal similarity (>= 0.92)."""
    valid = [e for e in embeddings if e is not None and _is_norm_ok(e)]
    if len(valid) < 2:
        return {
            "collapsed": False,
            "cluster_count": len(valid),
            "min_sim": 1.0,
            "median_sim": 1.0,
            "max_sim": 1.0,
            "reason": "insufficient_embeddings",
        }

    off_diag: list[float] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            off_diag.append(cosine_similarity(valid[i], valid[j]))

    min_sim = round(float(min(off_diag)), 4)
    median_sim = round(float(np.median(off_diag)), 4)
    max_sim = round(float(max(off_diag)), 4)

    # Greedy centroid clustering at cluster_threshold
    clusters: list[tuple[np.ndarray, int]] = []
    for vec in valid:
        best_idx = -1
        best_s = -1.0
        for idx, (cen, _) in enumerate(clusters):
            s = cosine_similarity(vec, cen)
            if s > best_s:
                best_s = s
                best_idx = idx
        if best_idx >= 0 and best_s >= cluster_threshold:
            cen, cnt = clusters[best_idx]
            new_cen = _l2_normalize((cen * cnt + vec) / float(cnt + 1))
            clusters[best_idx] = (new_cen, cnt + 1)
        else:
            clusters.append((vec, 1))

    cluster_count = len(clusters)
    valid_f0 = [float(f) for f in (f0_vals or []) if f is not None and f > 0]
    f0_spread = (float(np.percentile(valid_f0, 85)) - float(np.percentile(valid_f0, 15))) if len(valid_f0) >= 3 else 0.0

    high_sim_collapse = len(valid) >= 3 and median_sim >= 0.92
    single_cluster_collapse = len(valid) >= 3 and cluster_count == 1 and (f0_spread >= 35.0 or not valid_f0)
    collapsed = bool(high_sim_collapse or single_cluster_collapse)
    reason = "ok"
    if high_sim_collapse:
        reason = "off_diagonal_similarity_too_high"
    elif single_cluster_collapse:
        reason = "single_cluster_collapse_despite_distinct_f0"

    return {
        "collapsed": collapsed,
        "cluster_count": cluster_count,
        "min_sim": min_sim,
        "median_sim": median_sim,
        "max_sim": max_sim,
        "f0_spread_hz": round(f0_spread, 1),
        "reason": reason,
    }


def build_embedding_audit_trail(
    segments: list[dict[str, Any]],
    samples: np.ndarray,
    sr: int,
    engine: Optional[SpeakerEmbeddingEngine] = None,
    assigned_character_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Extract per-segment embeddings, nearest-neighbor similarities, and collapse diagnostics."""
    eng = engine or SpeakerEmbeddingEngine()
    records: list[dict[str, Any]] = []
    embs: list[Optional[np.ndarray]] = []
    f0_list: list[Optional[float]] = []

    from app.services import dubbing_service

    for idx, seg in enumerate(segments):
        st = float(seg.get("start_sec", seg.get("start", 0.0)))
        en = float(seg.get("end_sec", seg.get("end", st + 0.5)))
        dur = round(max(0.0, en - st), 3)
        i0 = max(0, int(st * sr))
        i1 = min(len(samples), int(en * sr))
        sl = samples[i0:i1]
        vec = eng.extract_embedding_from_samples(sl, sr) if sl.size > 0 else None
        f0 = dubbing_service.estimate_f0_hz_from_samples(sl, sr) if sl.size > 0 else None
        embs.append(vec)
        f0_list.append(f0)
        records.append(
            {
                "embedding_id": f"emb_{idx:04d}",
                "segment_index": int(seg.get("segment_index", seg.get("index", idx))),
                "source_text": str(seg.get("source_text") or ""),
                "adapted_text": str(seg.get("adapted_text") or ""),
                "duration_sec": dur,
                "engine_name": eng.engine_name,
                "norm_ok": _is_norm_ok(vec),
                "f0_hz": f0,
                "assigned_character_id": (
                    assigned_character_ids[idx]
                    if assigned_character_ids and idx < len(assigned_character_ids)
                    else str(seg.get("character_id") or "")
                ),
                "nearest_neighbor_cosine": None,
            }
        )

    for i in range(len(records)):
        vi = embs[i]
        if vi is None or not _is_norm_ok(vi):
            continue
        best_nn = -1.0
        for j in range(len(records)):
            if i == j:
                continue
            vj = embs[j]
            if vj is not None and _is_norm_ok(vj):
                s = cosine_similarity(vi, vj)
                if s > best_nn:
                    best_nn = s
        records[i]["nearest_neighbor_cosine"] = round(best_nn, 4) if best_nn >= -1.0 else None

    valid_embs = [e for e in embs if e is not None and _is_norm_ok(e)]
    collapse = detect_embedding_collapse(valid_embs, f0_vals=f0_list)
    return {
        "engine_name": eng.engine_name,
        "embedding_dim": len(valid_embs[0]) if valid_embs else eng.EMBEDDING_DIM,
        "segment_count": len(records),
        "valid_embedding_count": len(valid_embs),
        "collapse_check": collapse,
        "records": records,
    }
