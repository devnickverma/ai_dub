"""Email/password authentication endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import (
    clear_session_cookie,
    create_access_token,
    get_current_user,
    hash_password,
    is_verified_gmail,
    normalize_gmail,
    set_session_cookie,
    verify_password,
)
from app.models.entities import User, UserIntegration
from app.schemas.auth import LoginRequest, OtpRequestIn, OtpRequestOut, OtpVerifyIn, RegisterRequest, UserOut
from app.services.otp_service import OTP_TTL_SECONDS, request_email_otp, verify_email_otp

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _user_out(user: User) -> UserOut:
    integ = user.integration
    cloud_ai_ready = bool(integ and integ.gemini_key_encrypted and integ.deepgram_key_encrypted)
    voice_cloning_ready = bool(integ and integ.indextts_url and integ.indextts_token_encrypted)
    return UserOut(
        id=str(user.id),
        username=user.username,
        email=user.email,
        role=user.role,
        is_email_verified=bool(getattr(user, "is_email_verified", False)),
        email_verified_at=getattr(user, "email_verified_at", None),
        created_at=user.created_at,
        cloud_ai_ready=cloud_ai_ready,
        voice_cloning_ready=voice_cloning_ready,
    )


@router.post("/register", response_model=UserOut)
def register(req: RegisterRequest, response: Response, db: Session = Depends(get_db)) -> UserOut:
    email = normalize_gmail(req.email)
    if not is_verified_gmail(email):
        raise HTTPException(status_code=400, detail="Only @gmail.com email addresses are allowed.")
    username = req.username.strip()

    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=409, detail="Username is already taken.")

    is_first = db.query(User).count() == 0
    user = User(
        username=username,
        email=email,
        password_hash=hash_password(req.password),
        role="owner" if is_first else "member",
    )
    db.add(user)
    db.flush()

    db.add(UserIntegration(user_id=user.id))
    db.commit()
    db.refresh(user)

    token = create_access_token(user)
    set_session_cookie(response, token)
    return _user_out(user)


@router.post("/login", response_model=UserOut)
def login(req: LoginRequest, response: Response, db: Session = Depends(get_db)) -> UserOut:
    email = normalize_gmail(req.email)
    if not is_verified_gmail(email):
        raise HTTPException(status_code=400, detail="Only @gmail.com email addresses are allowed.")
    user = db.query(User).filter(User.email == email).first()
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_access_token(user)
    set_session_cookie(response, token)
    return _user_out(user)


@router.post("/logout")
def logout(response: Response) -> dict[str, bool]:
    clear_session_cookie(response)
    return {"logged_out": True}


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)) -> UserOut:
    return _user_out(current_user)


@router.post("/request-otp", response_model=OtpRequestOut)
def request_otp(
    req: OtpRequestIn = OtpRequestIn(),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> OtpRequestOut:
    otp, delivery_mode, dev_otp = request_email_otp(db, current_user, req.email)
    return OtpRequestOut(
        sent=True,
        email=otp.email,
        expires_in_seconds=OTP_TTL_SECONDS,
        delivery_mode=delivery_mode,
        dev_otp=dev_otp,
    )


@router.post("/verify-otp", response_model=UserOut)
def verify_otp(
    req: OtpVerifyIn,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> UserOut:
    user = verify_email_otp(db, current_user, req.code)
    return _user_out(user)
