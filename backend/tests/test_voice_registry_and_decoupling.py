import io
import math
import os
import struct
import sys
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.services import dubbing_audit_service
from app.services.voice_registry_service import (
    SpeakerEmbeddingEngine,
    VoiceRegistryService,
    build_embedding_audit_trail,
    cosine_similarity,
    detect_embedding_collapse,
)


def _make_tone_wav(hz: float = 220.0, dur_sec: float = 1.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(dur_sec * sr)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * hz * i / sr))) for i in range(n))
        wf.writeframes(frames)
    return buf.getvalue()


def test_voice_registry_two_zone_matching_short_cue_and_unique_seeds(tmp_path):
    reg = VoiceRegistryService(tmp_path / "voice_registry.db")
    try:
        # Orthogonal-ish unit vectors for deterministic cosine testing
        v_a = np.zeros(40, dtype=np.float32)
        v_a[0] = 1.0
        v_b = np.zeros(40, dtype=np.float32)
        v_b[1] = 1.0

        # 1. Enroll char_001
        r1 = reg.match_or_enroll_cue(
            project_id="proj_1",
            segment_index=0,
            start_sec=0.0,
            end_sec=2.0,
            source_text="Hello",
            adapted_text="Hello",
            embedding=v_a,
            demographic_bucket="male",
            cast_role="protagonist",
        )
        assert r1["character_id"] == "char_001"
        assert r1["match_source"] == "new_character"

        # 2. Auto-match (sim >= 0.74) reuses char_001
        v_a_near = v_a.copy()
        v_a_near[2] = 0.2
        r2 = reg.match_or_enroll_cue(
            project_id="proj_1",
            segment_index=1,
            start_sec=2.2,
            end_sec=4.0,
            source_text="Look out",
            adapted_text="Look out",
            embedding=v_a_near,
            demographic_bucket="male",
            snr_db=15.0,
            rms_db=-22.0,
        )
        assert r2["character_id"] == "char_001"
        assert r2["match_source"] == "embedding_auto"

        # 3. Gray zone (0.58 <= sim < 0.74) with matching demographic_bucket merges
        v_gray = np.zeros(40, dtype=np.float32)
        v_gray[0] = 0.65
        v_gray[3] = 0.76  # cos ~ 0.65
        r3 = reg.match_or_enroll_cue(
            project_id="proj_1",
            segment_index=2,
            start_sec=4.2,
            end_sec=6.0,
            embedding=v_gray,
            demographic_bucket="male",
            gray_zone_confirm_fn=lambda _ch: ("male", "protagonist"),
        )
        assert r3["character_id"] == "char_001"
        assert r3["match_source"] == "gray_zone_gemini"

        # 4. Short-cue guard (< 0.8s) NEVER mints a new character even with orthogonal embedding
        r4 = reg.match_or_enroll_cue(
            project_id="proj_1",
            segment_index=3,
            start_sec=6.2,
            end_sec=6.6,
            source_text="I... win!",
            adapted_text="I... win!",
            embedding=v_b,
            demographic_bucket="male",
            adjacent_character_id="char_001",
        )
        assert r4["character_id"] == "char_001"
        assert r4["match_source"] == "short_cue_inherit"

        # 5. Distinct long cue (sim < 0.58) mints char_002 with a DIFFERENT Deepgram seed voice
        r5 = reg.match_or_enroll_cue(
            project_id="proj_1",
            segment_index=4,
            start_sec=7.0,
            end_sec=9.0,
            source_text="Stand back!",
            adapted_text="Stand back!",
            embedding=v_b,
            demographic_bucket="male",
        )
        assert r5["character_id"] == "char_002"
        assert r5["deepgram_seed_voice_id"] != r1["deepgram_seed_voice_id"]

        # 6. Verify timelines & embedding extraction fallback
        timelines = reg.list_timelines("proj_1")
        assert len(timelines) == 5
        wav_p = tmp_path / "tone.wav"
        wav_p.write_bytes(_make_tone_wav(220.0, 1.0, 16000))
        emb = SpeakerEmbeddingEngine().extract_embedding(wav_p)
        assert emb is not None and abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4
    finally:
        reg.close()


def test_colab_server_emo_decoupling_endpoint(tmp_path, monkeypatch):
    colab_dir = str(Path(__file__).resolve().parents[2] / "colab-worker")
    if colab_dir not in sys.path:
        sys.path.insert(0, colab_dir)
    monkeypatch.setenv("WORKER_TOKEN", "tok_test")
    monkeypatch.setenv("WORKER_JOBS_DIR", str(tmp_path / "jobs"))
    import server as colab_srv

    monkeypatch.setattr(colab_srv, "REF_CACHE_DIR", tmp_path / "jobs" / "_ref_cache")
    captured_kwargs: dict = {}

    class FakeEngine:
        def infer(self, spk_audio_prompt, text, output_path, emo_alpha=0.55, emo_audio_prompt=None, emo_text=None, lang="EN"):
            captured_kwargs.update(
                {
                    "spk_audio_prompt": spk_audio_prompt,
                    "emo_audio_prompt": emo_audio_prompt,
                    "emo_alpha": emo_alpha,
                    "emo_text": emo_text,
                }
            )
            Path(output_path).write_bytes(_make_tone_wav(220.0, 0.5, 24000))

    monkeypatch.setattr(colab_srv, "_ensure_tts_loaded", lambda: FakeEngine())
    client = TestClient(colab_srv.app)
    hdrs = {"Authorization": "Bearer tok_test"}

    ref_wav = _make_tone_wav(180.0, 1.2, 24000)
    r_up = client.post("/refs/upload", headers=hdrs, files={"speaker_wav": ("ref.wav", ref_wav, "audio/wav")})
    assert r_up.status_code == 200
    rhash = r_up.json()["ref_hash"]

    r_man = client.get("/refs/manifest", headers=hdrs)
    assert r_man.status_code == 200 and rhash in r_man.json()["entries"]

    emo_wav = _make_tone_wav(300.0, 0.8, 24000)
    r_syn = client.post(
        "/synthesize",
        headers=hdrs,
        data={"text": "I win!", "lang": "EN", "speaker_ref_hash": rhash, "emo_alpha": "0.55", "emo_text": "triumphant"},
        files={"emo_audio": ("emo.wav", emo_wav, "audio/wav")},
    )
    assert r_syn.status_code == 200
    assert r_syn.headers.get("x-dub-emo-applied") == "true"
    assert captured_kwargs.get("emo_audio_prompt") is not None


def test_audit_non_overlapping_asr_prevents_bleed():
    utts = [
        {"index": 0, "start": 0.0, "end": 1.0, "speaker_label": "Speaker 0", "source_text": "A"},
        {"index": 1, "start": 1.05, "end": 2.0, "speaker_label": "Speaker 1", "source_text": "B"},
    ]
    adapted = ["Hello world.", "Goodbye now."]
    tel = {
        "0": {"character_id": "char_001", "demographic_bucket": "male", "deepgram_seed_voice_id": "aura-2-apollo-en", "emo_applied": True, "match_source": "new_character", "dub_dur_sec": 1.0},
        "1": {"character_id": "char_002", "demographic_bucket": "female", "deepgram_seed_voice_id": "aura-2-thalia-en", "emo_applied": True, "match_source": "new_character", "dub_dur_sec": 0.95},
    }
    # Boundary word "world" ends at 1.04 (within 0.12s of segment 1 too), must ONLY belong to segment 0
    redub_asr = [
        {
            "start": 0.05,
            "end": 1.95,
            "words": [
                {"word": "Hello", "start": 0.05, "end": 0.45},
                {"word": "world", "start": 0.55, "end": 1.04},
                {"word": "Goodbye", "start": 1.15, "end": 1.55},
                {"word": "now", "start": 1.60, "end": 1.95},
            ],
        }
    ]
    rep = dubbing_audit_service.build_round_trip_audit_report(utts, adapted, tel, redub_asr_lines=redub_asr)
    assert rep["rows"][0]["en_redub_asr_text"] == "Hello world"
    assert rep["rows"][1]["en_redub_asr_text"] == "Goodbye now"
    assert rep["rows"][0]["character_id"] == "char_001"
    assert "deepgram_seed_voice_id" in dubbing_audit_service.render_audit_csv(rep)


def _make_rich_voice(f0_hz: float, dur_sec: float = 1.5, sr: int = 16000, bright: float = 0.0, noise_amp: float = 0.0) -> np.ndarray:
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * f0_hz * t)
    sig += (0.12 + 0.10 * bright) * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
    sig += (0.06 + 0.12 * bright) * np.sin(2.0 * np.pi * (3.0 * f0_hz) * t)
    if noise_amp > 0.0:
        rng = np.random.default_rng(42)
        sig += rng.normal(0.0, noise_amp, size=sig.shape).astype(np.float32)
    return sig.astype(np.float32)


def test_step1_discriminative_embeddings_no_collapse_and_same_speaker_closer():
    eng = SpeakerEmbeddingEngine()
    assert eng.engine_name == "fallback_non_onnx"

    # Guard against NaN / Inf / all-zero inputs
    assert eng.extract_embedding_from_samples(np.zeros(8000, dtype=np.float32), 16000) is None
    nan_arr = np.full(8000, np.nan, dtype=np.float32)
    assert eng.extract_embedding_from_samples(nan_arr, 16000) is None

    # 3 distinct synthetic voices
    v_male_a = _make_rich_voice(105.0, 1.5, 16000, bright=0.0)
    v_male_a_noisy = _make_rich_voice(108.0, 1.5, 16000, bright=0.0, noise_amp=0.015)
    v_mid_b = _make_rich_voice(170.0, 1.5, 16000, bright=0.4)
    v_female_c = _make_rich_voice(255.0, 1.5, 16000, bright=0.9)

    e_a = eng.extract_embedding_from_samples(v_male_a, 16000)
    e_a_noisy = eng.extract_embedding_from_samples(v_male_a_noisy, 16000)
    e_b = eng.extract_embedding_from_samples(v_mid_b, 16000)
    e_c = eng.extract_embedding_from_samples(v_female_c, 16000)
    assert e_a is not None and e_a_noisy is not None and e_b is not None and e_c is not None

    # Same-speaker repeated/noisy clip is closer than cross-speaker clips
    sim_same = cosine_similarity(e_a, e_a_noisy)
    sim_ab = cosine_similarity(e_a, e_b)
    sim_ac = cosine_similarity(e_a, e_c)
    assert sim_same > sim_ab and sim_same > sim_ac

    # Multi-speaker collapse check must NOT collapse
    collapse = detect_embedding_collapse([e_a, e_b, e_c], f0_vals=[105.0, 170.0, 255.0])
    assert collapse["collapsed"] is False
    assert collapse["cluster_count"] >= 2
    assert collapse["min_sim"] < 0.74

    # Audit trail structure
    concat = np.concatenate([v_male_a, v_mid_b, v_female_c])
    segs = [
        {"segment_index": 0, "start_sec": 0.0, "end_sec": 1.5, "source_text": "JA 0", "adapted_text": "EN 0"},
        {"segment_index": 1, "start_sec": 1.5, "end_sec": 3.0, "source_text": "JA 1", "adapted_text": "EN 1"},
        {"segment_index": 2, "start_sec": 3.0, "end_sec": 4.5, "source_text": "JA 2", "adapted_text": "EN 2"},
    ]
    trail = build_embedding_audit_trail(segs, concat, 16000, eng)
    assert trail["collapse_check"]["collapsed"] is False
    assert len(trail["records"]) == 3
    assert trail["records"][0]["embedding_id"] == "emb_0000"
    assert trail["records"][0]["norm_ok"] is True
    assert trail["records"][0]["nearest_neighbor_cosine"] is not None


def test_step2_emotion_direction_no_neutral_collapse_and_gating(tmp_path):
    from app.services import dubbing_service

    # 1. Battle / exclamation lines must NOT collapse to neutral, and emo_alpha must stay in [0.25, 0.70]
    cases = [
        ("やった！", "Yes!", -18.0, 210.0, 1.0, "triumphant"),
        ("くそっ。", "Damn it.", -16.0, 140.0, 1.1, "angry"),
        ("すげえ崩れてるぞ。", "It's collapsing badly.", -17.0, 195.0, 1.5, "desperate"),
        ("静かに。", "Quiet.", -36.0, 130.0, 1.2, "whisper"),
    ]
    for src, en, rms, f0, dur, expected_lbl in cases:
        res = dubbing_service.classify_cue_emotion(src, en, rms_db=rms, clip_ref_db=-18.0, f0_hz=f0, duration_sec=dur)
        assert res["emotion_label"] == expected_lbl, res
        assert res["emotion_label"] != "neutral"
        assert 0.25 <= res["emo_alpha"] <= 0.70
        assert res["emo_text"]

    # 2. Emotion audio gating rejects silent & short (< 0.45s) slices, accepts clean vocal slices
    silent_wav = tmp_path / "silent.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 48000)
    b_sil, src_sil = dubbing_service.gate_emo_audio_slice(silent_wav, 0.0, 1.0, tmp_path / "out_sil.wav")
    assert b_sil is None and src_sil == "text_only"

    clean_wav = tmp_path / "clean.wav"
    clean_wav.write_bytes(_make_tone_wav(220.0, 1.5, 24000))
    b_short, src_short = dubbing_service.gate_emo_audio_slice(clean_wav, 0.0, 0.30, tmp_path / "out_short.wav")
    assert b_short is None and src_short == "text_only"

    b_ok, src_ok = dubbing_service.gate_emo_audio_slice(clean_wav, 0.0, 1.0, tmp_path / "out_ok.wav")
    assert b_ok is not None and src_ok == "audio_and_text"


def test_step3_seed_uniqueness_centroid_protection_and_snapshot(tmp_path):
    reg = VoiceRegistryService(tmp_path / "step3_registry.db")
    try:
        # 1. Enroll 10 distinct male characters (exceeds 8-voice 'male' bucket -> triggers cross_bucket_fallback without duplicates)
        reasons = []
        for idx in range(10):
            v = np.zeros(40, dtype=np.float32)
            v[idx] = 1.0
            res = reg.match_or_enroll_cue(
                project_id="proj_step3",
                segment_index=idx,
                start_sec=float(idx * 2),
                end_sec=float(idx * 2 + 1.5),
                embedding=v,
                demographic_bucket="male",
                emotion_label="determined",
            )
            reasons.append(res["seed_assignment_reason"])
        assert "unique_bucket_match" in reasons
        assert "cross_bucket_fallback" in reasons

        snap = reg.export_registry_snapshot("proj_step3")
        assert snap["character_count"] == 10
        assert snap["has_duplicate_seeds"] is False
        assert snap["timelines_linked_ok"] is True
        assert snap["timeline_count"] == 10

        # 2. Screaming ('angry') or noisy ('snr_db=5.0') cues must NOT corrupt char_001 centroid
        v0_noisy = np.zeros(40, dtype=np.float32)
        v0_noisy[0] = 0.92
        v0_noisy[20] = 0.39
        reg.match_or_enroll_cue(
            project_id="proj_step3",
            segment_index=10,
            start_sec=22.0,
            end_sec=24.0,
            embedding=v0_noisy,
            demographic_bucket="male",
            emotion_label="angry",
            snr_db=15.0,
            rms_db=-18.0,
        )
        reg.match_or_enroll_cue(
            project_id="proj_step3",
            segment_index=11,
            start_sec=25.0,
            end_sec=27.0,
            embedding=v0_noisy,
            demographic_bucket="male",
            emotion_label="neutral",
            snr_db=5.0,
            rms_db=-20.0,
        )
        char1 = reg.list_characters("proj_step3")[0]
        assert char1["embedding_count"] == 1

        # 3. Clean non-extreme cue DOES update centroid
        reg.match_or_enroll_cue(
            project_id="proj_step3",
            segment_index=12,
            start_sec=28.0,
            end_sec=30.0,
            embedding=v0_noisy,
            demographic_bucket="male",
            emotion_label="neutral",
            snr_db=15.0,
            rms_db=-20.0,
        )
        char1_after = reg.list_characters("proj_step3")[0]
        assert char1_after["embedding_count"] == 2
    finally:
        reg.close()


def test_step4_atempo_bounds_and_audit_timing_fields():
    from app.services import dubbing_service

    # 1. Short cues (< 0.80s) clamp gently within [0.92, 1.22]; normal cues clamp within [0.85, 1.35]
    assert dubbing_service.clamp_atempo_for_slot(1.2, 0.50) == 1.22
    assert dubbing_service.clamp_atempo_for_slot(0.4, 0.50) == 1.0
    assert dubbing_service.clamp_atempo_for_slot(3.0, 1.50) == 1.35
    assert dubbing_service.clamp_atempo_for_slot(1.4, 1.40) == 1.0

    # 2. Audit report distinguishes ok / drifted / missing_cue / low_energy and surfaces Step 4 fields
    utts = [
        {"index": 0, "start": 0.0, "end": 0.6, "speaker_label": "Speaker 0", "source_text": "ゼファー。"},
        {"index": 1, "start": 1.0, "end": 2.5, "speaker_label": "Speaker 0", "source_text": "すげえ崩れてるぞ。"},
        {"index": 2, "start": 3.0, "end": 4.0, "speaker_label": "Speaker 1", "source_text": "い"},
        {"index": 3, "start": 4.5, "end": 5.5, "speaker_label": "Speaker 1", "source_text": "静かに。"},
    ]
    adapted = ["Zephyr.", "It's collapsing!", "Huh?", "Quiet."]
    tel = {
        "0": {
            "character_id": "char_001",
            "demographic_bucket": "male",
            "deepgram_seed_voice_id": "aura-2-apollo-en",
            "seed_assignment_reason": "unique_bucket_match",
            "emo_applied": True,
            "emo_source": "audio_and_text",
            "atempo": 1.15,
            "match_source": "short_cue_inherit",
            "dub_dur_sec": 0.62,
            "dub_rms_db_after": -18.0,
            "missing_cue_flag": False,
        },
        "1": {
            "character_id": "char_001",
            "demographic_bucket": "male",
            "deepgram_seed_voice_id": "aura-2-apollo-en",
            "seed_assignment_reason": "unique_bucket_match",
            "emo_applied": True,
            "emo_source": "audio_and_text",
            "atempo": 1.35,
            "match_source": "embedding_auto",
            "dub_dur_sec": 1.60,
            "dub_rms_db_after": -17.0,
        },
        "2": {
            "character_id": "char_002",
            "demographic_bucket": "female",
            "deepgram_seed_voice_id": "aura-2-thalia-en",
            "seed_assignment_reason": "unique_bucket_match",
            "emo_applied": True,
            "emo_source": "text_only",
            "atempo": 1.0,
            "match_source": "short_cue_inherit",
            "dub_dur_sec": 0.0,
            "missing_cue_flag": True,
        },
        "3": {
            "character_id": "char_002",
            "demographic_bucket": "female",
            "deepgram_seed_voice_id": "aura-2-thalia-en",
            "seed_assignment_reason": "unique_bucket_match",
            "emo_applied": True,
            "emo_source": "text_only",
            "atempo": 1.0,
            "match_source": "new_character",
            "dub_dur_sec": 1.0,
            "dub_rms_db_after": -52.0,
        },
    }
    redub_asr = [
        {"start": 0.02, "end": 0.55, "words": [{"word": "Zephyr", "start": 0.05, "end": 0.52}]},
        {"start": 1.05, "end": 2.40, "words": [{"word": "It's", "start": 1.05, "end": 1.35}, {"word": "collapsing", "start": 1.40, "end": 2.20}]},
        {"start": 4.55, "end": 5.40, "words": [{"word": "Quiet", "start": 4.55, "end": 5.30}]},
    ]
    rep = dubbing_audit_service.build_round_trip_audit_report(utts, adapted, tel, redub_asr_lines=redub_asr)
    assert rep["summary"]["ok"] == 2
    assert rep["summary"]["missing_cue"] == 1
    assert rep["summary"]["low_energy"] == 1
    row0 = rep["rows"][0]
    for k in ("timing_delta_sec", "atempo", "emo_source", "character_id", "seed_assignment_reason"):
        assert k in row0
    csv_txt = dubbing_audit_service.render_audit_csv(rep)
    assert "seed_assignment_reason" in csv_txt and "emo_source" in csv_txt and "atempo" in csv_txt
    md_txt = dubbing_audit_service.render_audit_markdown(rep)
    assert "Seed Reason" in md_txt and "Emo Src" in md_txt


def test_step5_onnx_discovery_assigned_char_and_language_pinning(tmp_path, monkeypatch):
    import asyncio
    from app.services import dubbing_service
    from app.services.voice_registry_service import _discover_onnx_speaker_model

    # 1. ONNX discovery returns None when absent, or finds configured/cached .onnx path
    monkeypatch.setattr("app.core.config.settings.SPEAKER_EMBEDDING_ONNX_PATH", "")
    monkeypatch.setattr("app.core.config.settings.LOCAL_MODELS_DIR", str(tmp_path / "models"))
    assert _discover_onnx_speaker_model() is None

    emb_dir = tmp_path / "models" / "speaker_embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    fake_onnx = emb_dir / "ecapa_tdnn.onnx"
    fake_onnx.write_bytes(b"fake_onnx")
    assert _discover_onnx_speaker_model() == fake_onnx

    # 2. Audit trail includes assigned_character_id
    eng = SpeakerEmbeddingEngine()
    concat = np.concatenate([_make_rich_voice(110.0, 1.0), _make_rich_voice(240.0, 1.0)])
    segs = [
        {"segment_index": 0, "start_sec": 0.0, "end_sec": 1.0, "source_text": "A", "adapted_text": "A"},
        {"segment_index": 1, "start_sec": 1.0, "end_sec": 2.0, "source_text": "B", "adapted_text": "B"},
    ]
    trail = build_embedding_audit_trail(segs, concat, 16000, eng, assigned_character_ids=["char_001", "char_002"])
    assert trail["records"][0]["assigned_character_id"] == "char_001"
    assert trail["records"][1]["assigned_character_id"] == "char_002"

    # 3. transcribe_deepgram_nova3(language='en') pins language='en' without multi-pass fallback
    seen_langs = []

    async def fake_nova(api_key, audio_bytes, language="multi"):
        seen_langs.append(language)
        return {"results": {"utterances": [{"start": 0.0, "end": 0.5, "speaker": 0, "transcript": "Huh?", "language": language}]}}

    monkeypatch.setattr(dubbing_service, "_call_deepgram_nova3", fake_nova)
    out = asyncio.run(dubbing_service.transcribe_deepgram_nova3("dg_key", b"RIFF" + b"\x00" * 100, language="en"))
    assert seen_langs == ["en"]
    assert out[0]["source_text"] == "Huh?"


def test_deepgram_seed_audio_disabled_by_default():
    from app.core.config import settings

    assert settings.USE_DEEPGRAM_SEED_AUDIO is False
