"""Helper script to pre-generate static Deepgram Aura-2 & Flux Expressivity MP3 samples."""

import asyncio
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.voices import DEEPGRAM_CATALOG
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal
from app.models.entities import UserIntegration
from app.services import deepgram_service

EXPRESSIVITY_ACTORS = [
    {
        "id": "flux-sienna-en",
        "text": "I can't believe we actually made it in time! Let's see what happens next in the story.",
    },
    {
        "id": "flux-heather-en",
        "text": "Every single detail comes together when the pacing stays steady, warm, and clear.",
    },
    {
        "id": "flux-cliff-en",
        "text": "Listen closely. What we uncover in the next chapter changes everything we thought we knew.",
    },
    {
        "id": "flux-jordan-en",
        "text": "Let's walk through the key findings step by step, keeping the energy natural and engaging.",
    },
]
EXPRESSIVITY_LEVELS = [-2, -1, 0, 1, 2]


async def main() -> None:
    out_dir = REPO_ROOT / "frontend" / "public" / "voice-samples"
    exp_dir = out_dir / "expressivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    dg_key = (os.environ.get("DEEPGRAM_API_KEY") or "").strip()
    if not dg_key:
        db = SessionLocal()
        try:
            integ = (
                db.query(UserIntegration)
                .filter(UserIntegration.deepgram_key_encrypted.isnot(None))
                .first()
            )
            if integ is not None and integ.deepgram_key_encrypted:
                dg_key = (decrypt_secret(integ.deepgram_key_encrypted) or "").strip()
        finally:
            db.close()

    if not dg_key:
        print("No Deepgram API key found in DEEPGRAM_API_KEY env or database UserIntegration.")
        return

    # 1. All 12 active Aura-2 studio voices
    for entry in DEEPGRAM_CATALOG:
        voice_id = entry["id"]
        dest = out_dir / f"{voice_id}.mp3"
        if dest.is_file() and dest.stat().st_size > 4096:
            print(f"SKIP {voice_id} ({dest.stat().st_size} bytes)")
            continue
        try:
            mp3_bytes = await deepgram_service.synthesize_deepgram_flux_mp3(
                api_key=dg_key,
                script=entry["sample_text"],
                voice_id=voice_id,
                speed=1.0,
                expressivity=None,
            )
            dest.write_bytes(mp3_bytes)
            print(f"OK   {voice_id} -> {len(mp3_bytes)} bytes")
        except Exception as exc:
            print(f"WARN {voice_id} failed: {exc}")

    # 2. Flux Expressivity Showcase (-2 to +2)
    for actor in EXPRESSIVITY_ACTORS:
        vid = actor["id"]
        for lvl in EXPRESSIVITY_LEVELS:
            dest = exp_dir / f"{vid}_exp_{lvl}.mp3"
            if dest.is_file() and dest.stat().st_size > 4096:
                print(f"SKIP {vid}_exp_{lvl} ({dest.stat().st_size} bytes)")
                continue
            try:
                mp3_bytes = await deepgram_service.synthesize_deepgram_flux_mp3(
                    api_key=dg_key,
                    script=actor["text"],
                    voice_id=vid,
                    speed=1.0,
                    expressivity=lvl,
                    allow_raw_flux=True,
                )
                dest.write_bytes(mp3_bytes)
                print(f"OK   {vid}_exp_{lvl} -> {len(mp3_bytes)} bytes")
            except Exception as exc:
                print(f"WARN {vid}_exp_{lvl} failed: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
