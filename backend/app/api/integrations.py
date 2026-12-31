"""BYOK API key vault & Colab IndexTTS-2.5 worker endpoints."""

from pathlib import Path
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import BACKEND_ROOT
from app.core.crypto import decrypt_secret, encrypt_secret, mask_encrypted
from app.core.database import get_db
from app.core.security import get_current_user
from app.core.ssrf import validate_worker_url
from app.models.entities import User, UserIntegration
from app.schemas.integrations import (
    IntegrationStatusOut,
    IntegrationUpdateRequest,
    WorkerConfigRequest,
    WorkerHealthOut,
    WorkerTestRequest,
)
from app.services import colab_worker_service

router = APIRouter(prefix="/api/integrations", tags=["integrations"])
worker_router = APIRouter(prefix="/api/worker", tags=["worker"])


def _get_or_create_integration(db: Session, user: User) -> UserIntegration:
    integ = db.query(UserIntegration).filter(UserIntegration.user_id == user.id).first()
    if integ is None:
        integ = UserIntegration(user_id=user.id)
        db.add(integ)
        db.commit()
        db.refresh(integ)
    return integ


def _to_status_out(integ: UserIntegration) -> IntegrationStatusOut:
    gemini_cfg = bool(integ.gemini_key_encrypted)
    deepgram_cfg = bool(integ.deepgram_key_encrypted)
    indextts_cfg = bool(integ.indextts_url and integ.indextts_token_encrypted)
    return IntegrationStatusOut(
        gemini_configured=gemini_cfg,
        gemini_hint=mask_encrypted(integ.gemini_key_encrypted),
        deepgram_configured=deepgram_cfg,
        deepgram_hint=mask_encrypted(integ.deepgram_key_encrypted),
        indextts_configured=indextts_cfg,
        indextts_url=integ.indextts_url,
        indextts_token_hint=mask_encrypted(integ.indextts_token_encrypted),
        preferred_tts_provider=integ.preferred_tts_provider,
        cloud_ai_ready=gemini_cfg and deepgram_cfg,
        voice_cloning_ready=indextts_cfg,
        updated_at=integ.updated_at,
    )


@router.get("", response_model=IntegrationStatusOut)
def get_integrations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IntegrationStatusOut:
    integ = _get_or_create_integration(db, current_user)
    return _to_status_out(integ)


@router.put("", response_model=IntegrationStatusOut)
def update_integrations(
    req: IntegrationUpdateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IntegrationStatusOut:
    integ = _get_or_create_integration(db, current_user)
    fields = req.model_fields_set

    if "gemini_api_key" in fields and req.gemini_api_key is not None:
        val = req.gemini_api_key.strip()
        integ.gemini_key_encrypted = encrypt_secret(val) if val else None

    if "deepgram_api_key" in fields and req.deepgram_api_key is not None:
        val = req.deepgram_api_key.strip()
        integ.deepgram_key_encrypted = encrypt_secret(val) if val else None

    if "indextts_url" in fields:
        if not req.indextts_url or not req.indextts_url.strip():
            raise HTTPException(
                status_code=400,
                detail="Cloud GPU Connection URL cannot be empty. Use Disconnect to remove a saved connection.",
            )
        integ.indextts_url = validate_worker_url(req.indextts_url)

    if "indextts_token" in fields:
        if not req.indextts_token or not req.indextts_token.strip():
            raise HTTPException(
                status_code=400,
                detail="Access Token cannot be empty. Use Disconnect to remove a saved connection.",
            )
        integ.indextts_token_encrypted = encrypt_secret(req.indextts_token.strip())

    if "indextts_url" in fields and not integ.indextts_token_encrypted:
        raise HTTPException(
            status_code=400,
            detail="Access Token is required when linking a Cloud GPU Connection URL.",
        )

    if "preferred_tts_provider" in fields and req.preferred_tts_provider is not None:
        integ.preferred_tts_provider = req.preferred_tts_provider

    db.commit()
    db.refresh(integ)
    return _to_status_out(integ)


@router.delete("/{key_name}", response_model=IntegrationStatusOut)
def delete_integration_key(
    key_name: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IntegrationStatusOut:
    integ = _get_or_create_integration(db, current_user)
    key = key_name.strip().lower()
    if key == "gemini":
        integ.gemini_key_encrypted = None
    elif key == "deepgram":
        integ.deepgram_key_encrypted = None
    elif key == "indextts":
        integ.indextts_url = None
        integ.indextts_token_encrypted = None
    else:
        raise HTTPException(status_code=400, detail="key_name must be 'gemini', 'deepgram', or 'indextts'.")

    db.commit()
    db.refresh(integ)
    return _to_status_out(integ)


@router.post("/indextts/test", response_model=WorkerHealthOut)
async def test_indextts_worker(
    req: Optional[WorkerTestRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> WorkerHealthOut:
    integ = _get_or_create_integration(db, current_user)
    raw_url = (req.indextts_url if req and req.indextts_url else integ.indextts_url) or ""
    if not raw_url:
        raise HTTPException(status_code=400, detail="No Colab worker URL provided or saved.")

    safe_url = validate_worker_url(raw_url)
    token: Optional[str] = None
    if req and req.indextts_token:
        token = req.indextts_token.strip()
    elif integ.indextts_token_encrypted:
        token = decrypt_secret(integ.indextts_token_encrypted)

    headers = {"User-Agent": "ai-dub-backend/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    health_url = f"{safe_url}/health"

    try:
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as client:
            resp = await client.get(health_url, headers=headers)
        reachable = 200 <= resp.status_code < 300
        payload = resp.json() if reachable and resp.headers.get("content-type", "").startswith("application/json") else {}
        return WorkerHealthOut(
            reachable=reachable,
            status_code=resp.status_code,
            url=health_url,
            detail=(
                f"Connected ({payload.get('engine', 'indextts-2.5')} • {payload.get('gpu', 'GPU')})"
                if reachable
                else f"Worker returned HTTP {resp.status_code}"
            ),
            engine=payload.get("engine"),
            gpu=payload.get("gpu"),
            vram_gb=payload.get("vram_gb"),
        )
    except httpx.HTTPError as exc:
        return WorkerHealthOut(
            reachable=False,
            status_code=None,
            url=health_url,
            detail=f"Connection failed: {type(exc).__name__}",
        )


@router.get("/worker", response_model=IntegrationStatusOut)
def get_worker_integration(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IntegrationStatusOut:
    return _to_status_out(_get_or_create_integration(db, current_user))


@router.put("/worker", response_model=IntegrationStatusOut)
def update_worker_integration(
    req: WorkerConfigRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IntegrationStatusOut:
    integ = _get_or_create_integration(db, current_user)
    if req.worker_url is not None:
        val = req.worker_url.strip()
        integ.indextts_url = validate_worker_url(val) if val else None
    if req.worker_token is not None:
        tok = req.worker_token.strip()
        integ.indextts_token_encrypted = encrypt_secret(tok) if tok else None
    db.commit()
    db.refresh(integ)
    return _to_status_out(integ)


@router.delete("/worker", response_model=IntegrationStatusOut)
def delete_worker_integration(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IntegrationStatusOut:
    return delete_integration_key("indextts", db=db, current_user=current_user)


@router.post("/worker/test", response_model=WorkerHealthOut)
async def test_worker_integration(
    req: Optional[WorkerTestRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> WorkerHealthOut:
    integ = _get_or_create_integration(db, current_user)
    raw_url = (
        (req.worker_url if req and req.worker_url else None)
        or (req.indextts_url if req and req.indextts_url else None)
        or integ.indextts_url
        or ""
    )
    if not raw_url:
        raise HTTPException(status_code=400, detail="No Colab worker URL provided or saved.")

    token = (
        (req.worker_token if req and req.worker_token else None)
        or (req.indextts_token if req and req.indextts_token else None)
        or (decrypt_secret(integ.indextts_token_encrypted) if integ.indextts_token_encrypted else "")
    )
    try:
        res = await colab_worker_service.check_worker_health(raw_url, token)
        return WorkerHealthOut(
            reachable=True,
            status_code=200,
            url=f"{raw_url.rstrip('/')}/health",
            detail=res["detail"],
            engine=res.get("engine"),
            gpu=res.get("gpu"),
            vram_gb=res.get("vram_gb"),
        )
    except HTTPException as exc:
        return WorkerHealthOut(
            reachable=False,
            status_code=exc.status_code,
            url=f"{raw_url.rstrip('/')}/health",
            detail=str(exc.detail),
        )


@worker_router.get("/notebook", response_model=None)
def download_worker_notebook() -> FileResponse:
    nb_path = BACKEND_ROOT.parent / "colab-worker" / "index_tts2_worker.ipynb"
    if not nb_path.is_file():
        raise HTTPException(status_code=404, detail="Colab worker notebook not found.")
    return FileResponse(
        path=str(nb_path),
        media_type="application/x-ipynb+json",
        filename="index_tts2_worker.ipynb",
    )
