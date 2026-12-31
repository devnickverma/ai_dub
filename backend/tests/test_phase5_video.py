"""Unit and integration tests for Phase 5 Video Dubbing Studio & Colab Worker."""

import asyncio
import io
import json
import math
import shutil
import struct
import subprocess
import time
import wave

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import get_db
from app.main import app

from app.models.entities import Base
from app.services import colab_worker_service, deepgram_service, dubbing_service, gemini_service, pocket_tts_service, separation_service, storage_service, video_service


def _make_wav(duration_sec: float = 0.5, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = b"".join(struct.pack("<h", int(4000 * math.sin(2 * math.pi * 440 * i / sample_rate))) for i in range(n))
        wf.writeframes(frames)
    return buf.getvalue()


def _make_test_mp4(tmp_path) -> bytes:
    mp4 = tmp_path / "sample.mp4"
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2.0:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0:sample_rate=16000",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", errors="ignore")
    return mp4.read_bytes()


@pytest.fixture()
def vid_ctx(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    storage_dir = tmp_path / "storage"
    monkeypatch.setattr(storage_service.settings, "STORAGE_DIR", str(storage_dir))
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client, storage_dir
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def test_nova3_parser_and_colab_worker_client(monkeypatch):
    # 1. Nova-3 utterance + speaker diarization parser
    sample_dg = {
        "results": {
            "utterances": [
                {"start": 0.12, "end": 1.45, "speaker": 0, "transcript": "Hello there!", "language": "en"},
                {"start": 1.60, "end": 2.95, "speaker": 1, "transcript": "Nice to meet you.", "language": "en"},
            ]
        }
    }
    parsed = dubbing_service.parse_deepgram_utterances(sample_dg)
    assert len(parsed) == 2
    assert parsed[0]["speaker_label"] == "Speaker 0"
    assert parsed[1]["speaker_label"] == "Speaker 1"

    # 2. Colab worker client health + synthesize + language validation + offline error
    valid_wav = _make_wav(0.4, 22050)

    class FakeResp:
        def __init__(self, code, json_data=None, content=b""):
            self.status_code = code
            self._json = json_data or {}
            self.content = content
            self.text = "ok"

        def json(self):
            return self._json

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            return FakeResp(200, {"status": "ok", "engine": "indextts-2.5", "gpu": "Tesla T4", "vram_gb": 15.0, "ready": True})

        async def post(self, url, headers=None, data=None, files=None):
            assert data["lang"] in ("EN", "JA")
            return FakeResp(200, content=valid_wav)

    monkeypatch.setattr(colab_worker_service.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(colab_worker_service, "validate_worker_url", lambda u: u)

    h = asyncio.run(colab_worker_service.check_worker_health("https://demo.trycloudflare.com", "tok123"))
    assert h["reachable"] is True and h["engine"] == "indextts-2.5"

    wav_out, dur = asyncio.run(
        colab_worker_service.synthesize_indextts("https://demo.trycloudflare.com", "tok123", "Konnichiwa", lang="ja")
    )
    assert wav_out[:4] == b"RIFF" and dur > 0.3

    try:
        asyncio.run(colab_worker_service.synthesize_indextts("https://demo.trycloudflare.com", "tok123", "Test", lang="FR"))
        assert False, "Expected 400 for unsupported lang FR"
    except HTTPException as exc:
        assert exc.status_code == 400


def test_video_dubbing_lifecycle_and_worker_notebook(vid_ctx, tmp_path, monkeypatch):
    client, _ = vid_ctx

    # Notebook download endpoint
    r_nb = client.get("/api/worker/notebook")
    assert r_nb.status_code == 200
    nb = json.loads(r_nb.content.decode("utf-8"))
    nb_src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "IndexTTS" in nb_src and "cloudflared" in nb_src

    from app.api import integrations as integrations_api
    monkeypatch.setattr(integrations_api, "validate_worker_url", lambda u: u.rstrip("/"))
    monkeypatch.setattr(colab_worker_service, "validate_worker_url", lambda u: u.rstrip("/"))
    client.post("/api/auth/register", json={"username": "vid_u", "email": "vid@gmail.com", "password": "password123"})
    r_integ = client.put(
        "/api/integrations",
        json={
            "gemini_api_key": "AIzaFakeKey1234",
            "deepgram_api_key": "dg_fake_1234",
            "indextts_url": "https://mock-colab-worker.trycloudflare.com",
            "indextts_token": "tok_fake_1234",
        },
    )
    assert r_integ.status_code == 200, r_integ.text

    mp4_bytes = _make_test_mp4(tmp_path)
    r_up = client.post(
        "/api/video/projects",
        data={"title": "Test Dub"},
        files={"file": ("sample.mp4", mp4_bytes, "video/mp4")},
    )
    assert r_up.status_code == 200, r_up.text
    pid = r_up.json()["id"]
    assert r_up.json()["duration_sec"] > 1.0

    # Retired cloud_deepgram returns 422
    r_retired = client.post(
        f"/api/video/projects/{pid}/generate",
        json={"target_language": "EN", "tts_engine": "cloud_deepgram"},
    )
    assert r_retired.status_code == 422

    # Mock STT, Gemini adaptation, and Colab Worker TTS
    async def fake_stt(api_key, wav_bytes):
        return [
            {"index": 0, "start": 0.1, "end": 0.9, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "Hi!", "detected_language": "en"},
            {"index": 1, "start": 1.0, "end": 1.8, "speaker": 1, "speaker_label": "Speaker 1", "source_text": "Hello!", "detected_language": "en"},
        ]

    async def fake_adapt(api_key, contents, **kwargs):
        return "Hey there!", "gemini-3.5-flash-lite", []

    long_wav = _make_wav(1.2, 24000)

    async def fake_colab_tts(worker_url, **kwargs):
        return long_wav, 1.2

    def fake_separate(source_44k, vocals_out, no_vocals_out, model_filename="UVR-MDX-NET-Inst_HQ_3.onnx"):
        vocals_out.parent.mkdir(parents=True, exist_ok=True)
        vocals_out.write_bytes(_make_wav(2.5, 44100))
        no_vocals_out.write_bytes(_make_wav(2.5, 44100))
        return {"vocals": str(vocals_out), "no_vocals": str(no_vocals_out)}

    monkeypatch.setattr(separation_service, "separate_vocals_and_bgm", fake_separate)
    monkeypatch.setattr(dubbing_service, "transcribe_deepgram_nova3", fake_stt)
    monkeypatch.setattr(gemini_service, "generate_with_fallback", fake_adapt)
    monkeypatch.setattr(colab_worker_service, "synthesize_indextts", fake_colab_tts)

    r_gen = client.post(
        f"/api/video/projects/{pid}/generate",
        json={"target_language": "EN", "tts_engine": "colab_indextts", "bg_volume": 0.1, "force_regenerate": True},
    )
    assert r_gen.status_code == 202

    st = None
    for _ in range(100):
        st = client.get(f"/api/video/projects/{pid}/status").json()
        if st["state"] in ("completed", "failed"):
            break
        time.sleep(0.2)

    assert st is not None and st["state"] == "completed", st
    assert st["video_ready"] is True
    assert len(st["segments"]) == 2

    # 200 & 206 streaming
    assert client.get(f"/api/video/projects/{pid}/video").status_code == 200
    assert client.get(f"/api/video/projects/{pid}/video", headers={"Range": "bytes=0-511"}).status_code == 206

    # Regenerate single segment + rebuild
    seg_id = st["segments"][0]["id"]
    r_seg = client.post(
        f"/api/video/projects/{pid}/segments/{seg_id}/regenerate",
        json={"instruction": "Make it warmer"},
    )
    assert r_seg.status_code == 200
    assert client.get(f"/api/video/projects/{pid}/status").json()["video_stale"] is True

    r_rb = client.post(f"/api/video/projects/{pid}/video/rebuild")
    assert r_rb.status_code == 202
    for _ in range(80):
        st2 = client.get(f"/api/video/projects/{pid}/status").json()
        if st2["state"] in ("completed", "failed"):
            assert st2["state"] == "completed" and st2["video_stale"] is False
            break
        time.sleep(0.2)


def test_word_level_diarization_split_meaning_preservation_and_zero_drive(vid_ctx, monkeypatch):
    client, _ = vid_ctx

    # 1. Zero Google Drive references in worker notebook
    r_nb = client.get("/api/worker/notebook")
    assert r_nb.status_code == 200
    nb_txt = r_nb.content.decode("utf-8")
    assert "drive.mount" not in nb_txt
    assert "MyDrive" not in nb_txt

    # 2. Mid-utterance speaker switch splitting
    merged_utt = {
        "results": {
            "channels": [{"detected_language": "en", "alternatives": [{"words": []}]}],
            "utterances": [
                {
                    "start": 0.0,
                    "end": 3.5,
                    "speaker": 0,
                    "transcript": "Hello there. Nice to meet you.",
                    "words": [
                        {"word": "hello", "punctuated_word": "Hello", "start": 0.0, "end": 0.5, "speaker": 0},
                        {"word": "there", "punctuated_word": "there.", "start": 0.5, "end": 1.0, "speaker": 0},
                        {"word": "nice", "punctuated_word": "Nice", "start": 1.5, "end": 2.0, "speaker": 1},
                        {"word": "to", "punctuated_word": "to", "start": 2.0, "end": 2.4, "speaker": 1},
                        {"word": "meet", "punctuated_word": "meet", "start": 2.4, "end": 2.9, "speaker": 1},
                        {"word": "you", "punctuated_word": "you.", "start": 2.9, "end": 3.5, "speaker": 1},
                    ],
                }
            ],
        }
    }
    segs = dubbing_service.parse_deepgram_utterances(merged_utt)
    assert len(segs) == 2
    assert segs[0]["speaker_label"] == "Speaker 0" and segs[0]["source_text"] == "Hello there."
    assert segs[1]["speaker_label"] == "Speaker 1" and segs[1]["source_text"] == "Nice to meet you."

    # 3. English-to-English preserves exact words; foreign-to-English enforces 100% meaning preservation
    preserved, model_tag = asyncio.run(
        dubbing_service.adapt_dubbing_line(
            api_key="fake",
            source_text="Let's check how this dubbing pipeline handles two speakers.",
            target_language="EN",
            slot_duration_sec=3.0,
            speaker_label="Speaker 0",
            source_language="en",
        )
    )
    assert model_tag == "preserved_en"
    assert "handles two speakers" in preserved

    seen_prompts = []

    async def fake_gen(api_key, contents, **kwargs):
        seen_prompts.append(contents)
        return "Translated sentence keeping all details.", "gemini-3.5-flash-lite", []

    monkeypatch.setattr(gemini_service, "generate_with_fallback", fake_gen)
    tr_line, _ = asyncio.run(
        dubbing_service.adapt_dubbing_line(
            api_key="fake",
            source_text="Hola, bienvenidos al estudio de doblaje.",
            target_language="EN",
            slot_duration_sec=3.0,
            speaker_label="Speaker 0",
            source_language="es",
        )
    )
    assert "PRESERVE 100% OF THE ORIGINAL MEANING" in seen_prompts[0]
    assert tr_line == "Translated sentence keeping all details."


def test_multilingual_stt_f0_gender_db_distance_and_context(tmp_path, monkeypatch):
    import numpy as np

    # 1. Deepgram Nova-3 sends language=multi and does NOT send detect_language
    captured_stt_params = []

    class FakeSttResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "results": {
                    "utterances": [
                        {
                            "start": 0.0,
                            "end": 1.5,
                            "speaker": 0,
                            "transcript": "Chalo let's go.",
                            "words": [
                                {"word": "chalo", "punctuated_word": "Chalo", "start": 0.0, "end": 0.5, "speaker": 0, "language": "hi"},
                                {"word": "lets", "punctuated_word": "let's", "start": 0.6, "end": 1.0, "speaker": 0, "language": "en"},
                                {"word": "go", "punctuated_word": "go.", "start": 1.0, "end": 1.5, "speaker": 0, "language": "en"},
                            ],
                        }
                    ]
                }
            }

    class FakeSttClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None, content=None):
            captured_stt_params.append(params)
            return FakeSttResp()

    monkeypatch.setattr(dubbing_service.httpx, "AsyncClient", FakeSttClient)
    segs = asyncio.run(dubbing_service.transcribe_deepgram_nova3("dg_fake", b"RIFFfake"))
    assert captured_stt_params[0]["language"] == "multi"
    assert "detect_language" not in captured_stt_params[0]
    assert segs[0]["detected_languages"] == ["hi", "en"]

    # 2. F0 pitch estimator on synthetic 115 Hz (male) vs 220 Hz (female) tones
    sr = 16000
    t1 = np.arange(int(sr * 1.0)) / sr
    tone_male = (0.4 * np.sin(2 * np.pi * 115.0 * t1) * 32767).astype(np.int16)
    tone_female = (0.4 * np.sin(2 * np.pi * 220.0 * t1) * 32767).astype(np.int16)
    silence = np.zeros(int(sr * 0.2), dtype=np.int16)
    merged_pcm = np.concatenate([tone_male, silence, tone_female])

    src_wav = tmp_path / "two_tones.wav"
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(merged_pcm.tobytes())

    mock_segs = [
        {"index": 0, "start": 0.0, "end": 1.0, "speaker": 0, "speaker_label": "Speaker 0"},
        {"index": 1, "start": 1.2, "end": 2.2, "speaker": 1, "speaker_label": "Speaker 1"},
    ]
    profiles = dubbing_service.estimate_speaker_f0_and_assign_voices(src_wav, mock_segs)
    assert profiles["Speaker 0"]["inferred_gender"] == "male"
    assert profiles["Speaker 0"]["voice_id"] in dubbing_service.DEEP_MALE_VOICES
    assert profiles["Speaker 1"]["inferred_gender"] == "female"
    assert profiles["Speaker 1"]["voice_id"] in dubbing_service.BRIGHT_FEMALE_VOICES

    # 3. Per-segment dB matching & distance EQ (-28 dBFS vs -14 dBFS)
    loud_wav = tmp_path / "dub_raw.wav"
    loud_wav.write_bytes(_make_wav(0.8, 24000))
    fit_fg = tmp_path / "fit_fg.wav"
    fit_bg = tmp_path / "fit_bg.wav"
    _, _, rms_fg, _, eq_fg = dubbing_service.fit_segment_audio_to_slot(
        loud_wav, fit_fg, 1.0, orig_rms_db=-14.0, clip_ref_db=-14.0
    )
    _, _, rms_bg, _, eq_bg = dubbing_service.fit_segment_audio_to_slot(
        loud_wav, fit_bg, 1.0, orig_rms_db=-28.0, clip_ref_db=-14.0
    )
    assert eq_fg is False
    assert eq_bg is True
    assert rms_bg < rms_fg - 8.0

    # 4. Neighbor-context translation prompt includes CONTEXT ONLY without leaking context into output
    seen_ctx_prompts = []

    async def fake_ctx_gen(api_key, contents, **kwargs):
        seen_ctx_prompts.append(contents)
        return "Let's go right now.", "gemini-3.5-flash-lite", []

    monkeypatch.setattr(gemini_service, "generate_with_fallback", fake_ctx_gen)
    out_line, _ = asyncio.run(
        dubbing_service.adapt_dubbing_line(
            api_key="fake",
            source_text="Chalo abhi chalte hain.",
            target_language="EN",
            slot_duration_sec=2.0,
            speaker_label="Speaker 0",
            detected_languages=["hi", "en"],
            prev_context=["Wait for me!"],
            next_context=["We are already late."],
        )
    )
    assert "CONTEXT ONLY - DO NOT TRANSLATE OR REPEAT" in seen_ctx_prompts[0]
    assert "Wait for me!" in seen_ctx_prompts[0]
    assert out_line == "Let's go right now."


def test_audit_fixes_flicker_merge_gender_sanitizer_and_gain_clamp(tmp_path, monkeypatch):
    # 1. Punctuation-only segments dropped; 1-word speaker flicker smoothed; micro-fragments merged; overlaps clamped
    dg_payload = {
        "results": {
            "channels": [{"detected_language": "ja", "alternatives": [{"words": []}]}],
            "utterances": [
                {"start": 0.1, "end": 0.4, "speaker": 0, "transcript": "。"},
                {"start": 0.5, "end": 0.8, "speaker": 0, "transcript": "..."},
                {
                    "start": 1.0,
                    "end": 2.5,
                    "speaker": 1,
                    "transcript": "勝った。",
                    "words": [
                        {"word": "勝", "start": 1.0, "end": 1.2, "speaker": 1},
                        {"word": "った。", "start": 1.25, "end": 1.5, "speaker": 2},
                    ],
                },
                {"start": 1.7, "end": 2.6, "speaker": 1, "transcript": "お前は。"},
                {"start": 2.5, "end": 3.4, "speaker": 1, "transcript": "宝家の子。"},
                {"start": 3.3, "end": 4.5, "speaker": 0, "transcript": "何だと？"},
            ],
        }
    }
    segs = dubbing_service.parse_deepgram_utterances(dg_payload)
    # Punctuation-only segments dropped; 1-word flicker smoothed to Speaker 1; no aggressive cross-pause merge; overlap clamped
    assert all(s["source_text"] not in ("。", "...") for s in segs)
    assert segs[0]["speaker_label"] == "Speaker 1"
    assert segs[0]["source_text"] == "勝った。"
    assert any("お前は。" in s["source_text"] for s in segs)
    assert any("宝家の子。" in s["source_text"] for s in segs)
    for i in range(len(segs) - 1):
        assert segs[i]["end"] <= segs[i + 1]["start"]

    # 2. Batch translation sanitizer strips echoed (Speaker 0, langs=ja, ~4w): prefix
    assert dubbing_service.sanitize_dubbed_line("(Speaker 0, langs=ja, ~4w): Hello there!") == "Hello there!"
    assert dubbing_service.sanitize_dubbed_line("[3] Speaker 1: Let's go.") == "Let's go."

    # 3. Gain adjustment never exceeds +12.0 dB even on near-silent audio
    quiet_buf = io.BytesIO()
    sr = 24000
    with wave.open(quiet_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(80 * math.sin(2 * math.pi * 300 * i / sr))) for i in range(int(sr * 0.5)))
        wf.writeframes(frames)
    quiet_wav = tmp_path / "very_quiet.wav"
    quiet_wav.write_bytes(quiet_buf.getvalue())
    fit_q = tmp_path / "fit_q.wav"
    _, _, _, gain_db, _ = dubbing_service.fit_segment_audio_to_slot(
        quiet_wav, fit_q, 1.0, orig_rms_db=-14.0, clip_ref_db=-14.0
    )
    assert gain_db <= 12.0

    # 4. Linguistic gender confirmation overrides ambiguous 180 Hz F0 when speaker uses masculine 俺
    profiles = {
        "Speaker 0": {
            "speaker_label": "Speaker 0",
            "voice_id": "flux-elise-en",
            "median_f0_hz": 180.0,
            "acoustic_lean": "ambiguous",
            "inferred_gender": "female",
        }
    }
    sample_segs = [
        {"speaker_label": "Speaker 0", "source_text": "俺が必ず守ってみせる。"},
        {"speaker_label": "Speaker 0", "source_text": "俺の力を見せてやる。"},
    ]

    async def fake_gender_llm(api_key, contents, **kwargs):
        return "Speaker 0: male", "gemini-3.5-flash-lite", []

    monkeypatch.setattr(gemini_service, "generate_with_fallback", fake_gender_llm)
    updated = asyncio.run(dubbing_service.confirm_speaker_genders_with_gemini("fake", profiles, sample_segs))
    assert updated["Speaker 0"]["inferred_gender"] == "male"
    assert updated["Speaker 0"]["voice_id"] in dubbing_service.MID_MALE_VOICES


def test_zero_bleed_mux_never_uses_source_audio(tmp_path, monkeypatch):
    # 1. _postprocess_segments must NOT merge across a 0.45s pause
    pauses = [
        {"start": 0.0, "end": 1.0, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "First sentence.", "detected_language": "en"},
        {"start": 1.45, "end": 2.4, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "Second sentence.", "detected_language": "en"},
    ]
    kept = dubbing_service._postprocess_segments(pauses)
    assert len(kept) == 2

    # 2. _trim_tts_silence_42db trims leading/trailing silence while keeping 15ms pad
    import numpy as np
    sr = 24000
    silence = [0.0] * int(0.4 * sr)
    tone = [0.25 * math.sin(2 * math.pi * 440 * i / sr) for i in range(int(0.5 * sr))]
    trimmed = dubbing_service._trim_tts_silence_42db(np.array(silence + tone + silence, dtype=np.float32), sr, pad_ms=15)
    assert 0.50 <= len(trimmed) / sr <= 0.55

    # 3. build_final_dubbed_video uses no_vocals.wav + sidechaincompress + loudnorm, NEVER [0:a] or source_audio.wav
    src_vid = tmp_path / "source.mp4"
    src_vid.write_bytes(b"fake")
    no_vocals = tmp_path / "stems" / "no_vocals.wav"
    no_vocals.parent.mkdir(parents=True, exist_ok=True)
    no_vocals.write_bytes(_make_wav(2.0, 44100))
    seg_wav = tmp_path / "seg_0.wav"
    seg_wav.write_bytes(_make_wav(0.8, 24000))
    out_mp4 = tmp_path / "final.mp4"

    captured_cmds = []

    def fake_probe_dur(path) -> float:
        return 2.0

    def fake_run(cmd, **kwargs):
        from pathlib import Path as _P
        captured_cmds.append(cmd)
        target = _P(cmd[-1])
        if target.suffix == ".wav":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_make_wav(0.8, 24000))
        elif target.suffix == ".mp4":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fake_mp4")
        class R:
            returncode = 0
            stdout = b""
            stderr = b""
        return R()

    monkeypatch.setattr(video_service, "probe_media_duration", fake_probe_dur)
    monkeypatch.setattr(dubbing_service.subprocess, "run", fake_run)

    dubbing_service.build_final_dubbed_video(
        src_vid,
        [{"wav_path": str(seg_wav), "start_sec": 0.2, "end_sec": 1.0, "orig_rms_db": -16.0}],
        out_mp4,
        tmp_path / "work",
        bg_volume=0.8,
        has_source_audio=True,
        clip_ref_db=-16.0,
        no_vocals_wav=no_vocals,
    )
    assert captured_cmds, "Expected ffmpeg commands to run"
    mux_cmd = " ".join(str(c) for c in captured_cmds[-1])
    assert str(no_vocals) in mux_cmd
    assert "[0:a]" not in mux_cmd
    assert "source_audio" not in mux_cmd
    assert "sidechaincompress" in mux_cmd
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in mux_cmd
    assert "apad=whole_dur=2.000,atrim=0:2.000" in mux_cmd
    assert " -shortest " not in f" {mux_cmd} "


def test_milestone2_duration_lock_age_gender_casting_and_ref_cap(tmp_path, monkeypatch):
    # 1. (gender, age_group) voice mapping never gives adult deep male to child/female
    profiles = {
        "Speaker 0": {"speaker_label": "Speaker 0", "median_f0_hz": 250.0, "inferred_gender": "female", "age_group": "child"},
        "Speaker 1": {"speaker_label": "Speaker 1", "median_f0_hz": 195.0, "inferred_gender": "female", "age_group": "adult"},
        "Speaker 2": {"speaker_label": "Speaker 2", "median_f0_hz": 145.0, "inferred_gender": "male", "age_group": "teen"},
        "Speaker 3": {"speaker_label": "Speaker 3", "median_f0_hz": 110.0, "inferred_gender": "male", "age_group": "elder"},
    }
    dubbing_service.assign_voices_from_profiles(profiles)
    assert profiles["Speaker 0"]["voice_id"] in dubbing_service.BRIGHT_FEMALE_VOICES
    assert profiles["Speaker 1"]["voice_id"] in dubbing_service.WARM_FEMALE_VOICES
    assert profiles["Speaker 2"]["voice_id"] in dubbing_service.MID_MALE_VOICES
    assert profiles["Speaker 3"]["voice_id"] in dubbing_service.DEEP_MALE_VOICES
    assert profiles["Speaker 0"]["voice_id"] not in dubbing_service.DEEP_MALE_VOICES

    # 2. Gemini JSON casting response updates gender, age_group, and archetype
    async def fake_casting_llm(api_key, contents, **kwargs):
        return (
            '{"Speaker 0": {"gender": "female", "age_group": "child", "archetype": "energetic young girl"}, '
            '"Speaker 3": {"gender": "male", "age_group": "elder", "archetype": "wise elder"}}',
            "gemini-3.5-flash-lite",
            [],
        )

    monkeypatch.setattr(gemini_service, "generate_with_fallback", fake_casting_llm)
    casted = asyncio.run(
        dubbing_service.confirm_speaker_genders_with_gemini(
            "fake",
            profiles,
            [{"speaker_label": "Speaker 0", "source_text": "Hey!"}, {"speaker_label": "Speaker 3", "source_text": "Listen."}],
        )
    )
    assert casted["Speaker 0"]["age_group"] == "child"
    assert casted["Speaker 0"]["archetype"] == "energetic young girl"
    assert casted["Speaker 3"]["age_group"] == "elder"

    # 3. Pooled reference clip slicer caps duration at <= 10.0s
    from pathlib import Path as _P
    src_wav = tmp_path / "vocals_44k.wav"
    src_wav.write_bytes(_make_wav(12.0, 44100))
    long_segs = [{"speaker": 0, "speaker_label": "Speaker 0", "start": 1.0, "end": 10.0}]
    refs = dubbing_service.extract_speaker_reference_clips(
        src_wav, long_segs, lambda idx: tmp_path / "refs" / f"speaker_{idx}_ref.wav"
    )
    assert 0 in refs and refs[0].is_file()
    ref_dur = video_service.probe_media_duration(refs[0])
    assert ref_dur is not None and 3.4 <= ref_dur <= 10.0


def test_milestone3_short_line_retention_and_qa_verifier(tmp_path):
    # 1. Short trailing speaker turn after >= 0.15s pause is NOT collapsed into previous male speaker
    dg_payload = {
        "results": {
            "channels": [{"detected_language": "en", "alternatives": [{"words": []}]}],
            "utterances": [
                {
                    "start": 0.5,
                    "end": 3.0,
                    "speaker": 0,
                    "transcript": "Let us head out right now. Okay.",
                    "words": [
                        {"word": "Let", "start": 0.5, "end": 0.7, "speaker": 0},
                        {"word": "us", "start": 0.7, "end": 0.9, "speaker": 0},
                        {"word": "head", "start": 0.9, "end": 1.2, "speaker": 0},
                        {"word": "out", "start": 1.2, "end": 1.4, "speaker": 0},
                        {"word": "right", "start": 1.4, "end": 1.6, "speaker": 0},
                        {"word": "now.", "start": 1.6, "end": 1.85, "speaker": 0},
                        {"word": "Okay.", "start": 2.35, "end": 2.75, "speaker": 2},
                    ],
                }
            ],
        }
    }
    segs = dubbing_service.parse_deepgram_utterances(dg_payload)
    assert len(segs) == 2
    assert segs[0]["speaker_label"] == "Speaker 0"
    assert segs[1]["speaker_label"] == "Speaker 2"
    assert segs[1]["source_text"] == "Okay."


def test_colab_worker_signature_filtering_and_notebook_cells(tmp_path):
    import importlib.util
    from pathlib import Path

    worker_path = Path(__file__).resolve().parents[2] / "colab-worker" / "worker_server.py"
    spec = importlib.util.spec_from_file_location("colab_worker_server_mod", str(worker_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class MockUseFp16:
        def __init__(self, cfg_path, model_dir, use_fp16=False, use_cuda_kernel=False, use_qwen_emo=True):
            self.kwargs = dict(
                cfg_path=cfg_path,
                model_dir=model_dir,
                use_fp16=use_fp16,
                use_cuda_kernel=use_cuda_kernel,
                use_qwen_emo=use_qwen_emo,
            )

        def infer(self, spk_audio_prompt, text, output_path, emo_alpha=0.5, lang="EN", verbose=False):
            return dict(spk_audio_prompt=spk_audio_prompt, text=text, output_path=output_path, lang=lang)

    class MockIsFp16:
        def __init__(self, config_path, model_dir, is_fp16=False, use_bf16=False):
            self.kwargs = dict(
                config_path=config_path,
                model_dir=model_dir,
                is_fp16=is_fp16,
                use_bf16=use_bf16,
            )

        def infer(self, spk_audio_prompt, text, output_path):
            return dict(spk_audio_prompt=spk_audio_prompt, text=text, output_path=output_path)

    class MockMinimal:
        def __init__(self, cfg_path, model_dir):
            self.kwargs = dict(cfg_path=cfg_path, model_dir=model_dir)

    for cls in (MockUseFp16, MockIsFp16, MockMinimal):
        kw = mod.build_indextts_init_kwargs(
            cls.__init__,
            cfg_path="/tmp/config.yaml",
            ckpt_dir="/tmp/ckpt",
            use_fp16=True,
            use_bf16=False,
            use_cuda_kernel=True,
        )
        inst = cls(**kw)
        assert inst.kwargs["model_dir"] == "/tmp/ckpt"

    kw_is = mod.build_indextts_init_kwargs(MockIsFp16.__init__, "/tmp/c.yaml", "/tmp/ckpt", True, False, True)
    assert kw_is["is_fp16"] is True and "use_fp16" not in kw_is and kw_is["config_path"] == "/tmp/c.yaml"

    kw_min = mod.build_indextts_init_kwargs(MockMinimal.__init__, "/tmp/c.yaml", "/tmp/ckpt", True, False, True)
    assert set(kw_min.keys()) == {"cfg_path", "model_dir"}

    ref_wav = tmp_path / "ref.wav"
    out_wav = tmp_path / "out.wav"
    inf1 = mod.build_indextts_infer_kwargs(
        MockUseFp16("/tmp/c.yaml", "/tmp/ckpt").infer,
        ref_wav,
        "Hello",
        out_wav,
        "EN",
        0.5,
        1.0,
        [0.1] * 8,
    )
    assert set(inf1.keys()) == {"spk_audio_prompt", "text", "output_path", "emo_alpha", "lang", "verbose"}
    inf2 = mod.build_indextts_infer_kwargs(
        MockIsFp16("/tmp/c.yaml", "/tmp/ckpt").infer,
        ref_wav,
        "Hello",
        out_wav,
        "EN",
        0.5,
        1.0,
        [0.1] * 8,
    )
    assert set(inf2.keys()) == {"spk_audio_prompt", "text", "output_path"}

    nb_path = Path(__file__).resolve().parents[2] / "colab-worker" / "index_tts2_worker.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 2
    assert "worker_server.py" in code_cells[0] and "preflight_smoke.wav" in code_cells[0]
    assert "worker_server.py" in code_cells[1] and "b64decode" not in code_cells[1]


def test_automatic_sidechain_ducking_and_timing_sync(tmp_path):
    # 1. Verify automatic sidechain ducking filtergraph
    flt = dubbing_service.build_ducking_mix_filter("12.500", ",afade=t=out:st=12.450:d=0.05")
    assert "volume=0.35" in flt
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in flt
    assert "sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400" in flt
    assert "amix=inputs=2:duration=first:normalize=0" in flt

    # 2. Verify silence trim + overrun atempo fitting (<= 1.30x) + exact adelay placement
    sr = 24000
    silent_pad = b"\x00\x00" * int(0.4 * sr)
    active_tone = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr))) for i in range(int(1.6 * sr))
    )
    raw_wav = tmp_path / "raw_with_silence.wav"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(silent_pad + active_tone + silent_pad)

    fitted_wav = tmp_path / "fitted.wav"
    fitted_dur, applied_tempo, _, _, _ = dubbing_service.fit_segment_audio_to_slot(
        raw_wav,
        fitted_wav,
        slot_sec=1.3,
    )
    assert fitted_wav.is_file()
    assert 1.0 < applied_tempo <= 1.30
    assert fitted_dur < 1.8

    # 3. Verify build_final_dubbed_video uses no_vocals_wav automatically even with bg_volume=0.0
    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(_make_test_mp4(tmp_path))
    bg_wav = tmp_path / "no_vocals.wav"
    bg_wav.write_bytes(_make_wav(2.0, 44100))
    final_mp4 = tmp_path / "final.mp4"
    sub_ass = tmp_path / "subs.ass"
    seg_items = [
        {"wav_path": str(raw_wav), "start_sec": 0.25, "end_sec": 1.55, "text": "Hello synced world."},
    ]
    out_dur = dubbing_service.build_final_dubbed_video(
        src_mp4,
        seg_items,
        final_mp4,
        tmp_path,
        bg_volume=0.0,
        no_vocals_wav=bg_wav,
        subtitle_ass_path=sub_ass,
    )
    assert final_mp4.is_file() and out_dur > 1.0
    assert "fitted_start_sec" in seg_items[0] and "fitted_end_sec" in seg_items[0]
    assert sub_ass.is_file() and "Hello synced world." in sub_ass.read_text(encoding="utf-8")


def test_distinct_speaker_refs_word_timing_silent_gap_and_stem_cache(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from app.api import video as video_api

    # 1. Distinct per-speaker fallback reference selection in colab-worker/worker_server.py
    worker_path = Path(__file__).resolve().parents[2] / "colab-worker" / "worker_server.py"
    spec = importlib.util.spec_from_file_location("colab_worker_refs_mod", str(worker_path))
    assert spec is not None and spec.loader is not None
    wmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wmod)

    ex_dir = tmp_path / "examples"
    ex_dir.mkdir()
    for n in range(1, 5):
        (ex_dir / f"voice_0{n}.wav").write_bytes(_make_wav(1.0, 24000))

    r0 = wmod._select_distinct_fallback_ref("male", 0, ex_dir / "voice_01.wav")
    r1 = wmod._select_distinct_fallback_ref("female", 1, ex_dir / "voice_01.wav")
    r2 = wmod._select_distinct_fallback_ref("male", 1, ex_dir / "voice_01.wav")
    assert r0.name != r1.name and r0.name != r2.name

    # 2. Word-level boundary trimming + >= 0.35s pause splitting in parse_deepgram_utterances
    dg_payload = {
        "results": {
            "channels": [{"detected_language": "en", "alternatives": [{"words": []}]}],
            "utterances": [
                {
                    "start": 0.0,
                    "end": 5.0,
                    "speaker": 0,
                    "transcript": "First clause. Second clause.",
                    "words": [
                        {"word": "First", "start": 0.6, "end": 0.9, "speaker": 0},
                        {"word": "clause.", "start": 0.95, "end": 1.3, "speaker": 0},
                        {"word": "Second", "start": 2.1, "end": 2.4, "speaker": 0},
                        {"word": "clause.", "start": 2.45, "end": 2.9, "speaker": 0},
                    ],
                }
            ],
        }
    }
    segs = dubbing_service.parse_deepgram_utterances(dg_payload)
    assert len(segs) == 2
    assert segs[0]["start"] == 0.6 and segs[0]["end"] == 1.3
    assert segs[1]["start"] == 2.1 and segs[1]["end"] == 2.9

    # 3. Silent gap_rescue skip (all-zero WAV triggers zero extra STT calls)
    silent_wav = tmp_path / "silent.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * (16000 * 6))

    stt_calls = []

    async def fake_nova(*args, **kwargs):
        stt_calls.append(1)
        return {"results": {"utterances": []}}

    monkeypatch.setattr(dubbing_service, "_call_deepgram_nova3", fake_nova)
    asyncio.run(dubbing_service._rescue_active_gaps("dg_key", silent_wav.read_bytes(), [], "en"))
    assert len(stt_calls) == 0

    # 4. Stem cache path deterministic by (sha256, separator_model)
    c1 = video_api._stem_cache_dir("abc123", "UVR-MDX-NET-Inst_HQ_3")
    c2 = video_api._stem_cache_dir("abc123", "UVR-MDX-NET-Inst_HQ_3")
    assert c1 == c2 and "_stem_cache" in str(c1)


def _make_freq_wav(freqs_with_dur: list[tuple[float, float]], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames: list[bytes] = []
        for hz, dur in freqs_with_dur:
            n = int(dur * sr)
            frames.append(b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * hz * i / sr))) for i in range(n)))
        wf.writeframes(b"".join(frames))
    return buf.getvalue()


def test_speaker_splitting_cast_bank_and_short_cue_retention(tmp_path):
    # 1. Over-merged Speaker 0 with bimodal F0 (110 Hz vs 240 Hz) splits into 2 speaker slots
    wav_p = tmp_path / "bimodal.wav"
    wav_p.write_bytes(_make_freq_wav([(110.0, 1.0)] * 3 + [(240.0, 1.0)] * 3, sr=16000))
    utts = [
        {"index": i, "start": float(i), "end": float(i) + 0.9, "speaker": 0, "speaker_label": "Speaker 0", "source_text": f"Line {i}"}
        for i in range(6)
    ]
    refined = dubbing_service.refine_and_split_speakers(wav_p, utts)
    assert len({u["speaker_label"] for u in refined}) == 2
    assert all(u.get("speaker_slot", "").startswith("slot_") for u in refined)

    # 2. Locked cast voice bank assigns distinct seed_voice_id and cast_role per slot
    profs = {
        "Speaker 0": {"speaker_label": "Speaker 0", "median_f0_hz": 110.0, "inferred_gender": "male", "age_group": "adult"},
        "Speaker 1": {"speaker_label": "Speaker 1", "median_f0_hz": 240.0, "inferred_gender": "female", "age_group": "teen"},
    }
    bank = dubbing_service.build_locked_cast_voice_bank(profs, refined)
    assert bank["Speaker 0"]["seed_voice_id"] != bank["Speaker 1"]["seed_voice_id"]
    assert bank["Speaker 0"]["cast_role"] == "protagonist"

    # 3. Short intense cue ("I... win!") is never merged into adjacent turn
    raw_segs = [
        {"start": 0.0, "end": 1.2, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "Watch closely.", "detected_languages": ["en"]},
        {"start": 1.25, "end": 1.55, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "I... win!", "detected_languages": ["en"]},
    ]
    post = dubbing_service._postprocess_segments(raw_segs)
    assert len(post) == 2
    assert post[1]["source_text"] == "I... win!"
    assert post[1]["short_intense_cue"] is True


def test_round_trip_audit_report_schema_and_hook(tmp_path):
    from app.services import dubbing_audit_service

    fake_mp4 = tmp_path / "dubbed.mp4"
    fake_mp4.write_bytes(b"fake")
    utts = [
        {"index": 0, "start": 0.0, "end": 1.5, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "Katsu!"},
        {"index": 1, "start": 2.0, "end": 3.0, "speaker": 1, "speaker_label": "Speaker 1", "source_text": "Nani?"},
    ]
    adapted = ["I win!", "What?"]
    tel = {
        "0": {"cast_role": "protagonist", "ref_source": "source_vocal", "ref_hash": "aaa111", "dub_dur_sec": 1.45, "dub_rms_db_after": -18.0},
        "1": {"cast_role": "subordinate", "ref_source": "deepgram_seed:aura-2-thalia-en", "ref_hash": "bbb222", "dub_dur_sec": 0.0, "missing_cue_flag": True},
    }

    async def mock_stt(_path):
        return [{"start": 0.05, "end": 1.4, "source_text": "I win!"}]

    report = asyncio.run(
        dubbing_audit_service.run_post_dub_verification_hook(
            fake_mp4, utts, adapted, tel, stt_fn=mock_stt
        )
    )
    assert report["total_segments"] == 2
    assert report["summary"]["ok"] == 1
    assert report["summary"]["missing_cue"] == 1
    row0 = report["rows"][0]
    for key in (
        "segment_index",
        "start_sec",
        "end_sec",
        "speaker_label",
        "cast_role",
        "ref_source",
        "ref_hash",
        "ja_source_text",
        "en_adapted_text",
        "en_redub_asr_text",
        "timestamp_delta_sec",
        "duration_delta_sec",
        "wer_or_similarity",
        "status",
    ):
        assert key in row0
    assert "Dubbing Round-Trip Audit" in dubbing_audit_service.render_audit_markdown(report)
    assert "ja_source_text,en_adapted_text" in dubbing_audit_service.render_audit_csv(report)


def test_iterative_multi_way_speaker_split_and_real_mp4_asr_hook(tmp_path, monkeypatch):
    from app.services import dubbing_audit_service

    # 1. Iterative splitting separates 4 distinct F0 bands (95, 145, 205, 275 Hz) from 1 merged cluster
    wav_p = tmp_path / "quad_modal.wav"
    wav_p.write_bytes(
        _make_freq_wav([(95.0, 0.8)] * 2 + [(145.0, 0.8)] * 2 + [(205.0, 0.8)] * 2 + [(275.0, 0.8)] * 2, sr=16000)
    )
    utts = [
        {"index": i, "start": i * 0.8, "end": (i + 1) * 0.8 - 0.05, "speaker": 0, "speaker_label": "Speaker 0", "source_text": f"Turn {i}"}
        for i in range(8)
    ]
    refined = dubbing_service.refine_and_split_speakers(wav_p, utts, max_speakers=8)
    assert len({u["speaker_label"] for u in refined}) >= 4

    # 2. Post-dub verification hook extracts 16k WAV from real MP4 and populates en_redub_asr_text
    mp4_p = tmp_path / "real_sample.mp4"
    mp4_p.write_bytes(_make_test_mp4(tmp_path))

    async def fake_transcribe(api_key, audio_bytes, language="en"):
        assert len(audio_bytes) > 1000
        return [{"start": 0.05, "end": 1.4, "source_text": "I win!"}]

    monkeypatch.setattr(dubbing_service, "transcribe_deepgram_nova3", fake_transcribe)
    report = asyncio.run(
        dubbing_audit_service.run_post_dub_verification_hook(
            mp4_p,
            [{"index": 0, "start": 0.0, "end": 1.5, "speaker": 0, "speaker_label": "Speaker 0", "source_text": "Katsu!"}],
            ["I win!"],
            {"0": {"cast_role": "protagonist", "ref_source": "source_vocal", "ref_hash": "abc", "dub_dur_sec": 1.45, "dub_rms_db_after": -18.0}},
            deepgram_key="dg_fake",
        )
    )
    assert report["rows"][0]["en_redub_asr_text"] == "I win!"
    assert report["rows"][0]["wer_or_similarity"] == 1.0
    assert report["rows"][0]["status"] == "ok"




