"""Authentication schemas."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserOut(BaseModel):
    id: str
    username: str
    email: str
    role: str
    is_email_verified: bool = False
    requires_verification: bool = False
    email_verified_at: Optional[datetime] = None
    delivery_mode: Optional[str] = None
    dev_otp: Optional[str] = None
    created_at: datetime
    cloud_ai_ready: bool = False
    voice_cloning_ready: bool = False


class OtpRequestIn(BaseModel):
    email: Optional[EmailStr] = None


class OtpRequestOut(BaseModel):
    sent: bool
    email: str
    expires_in_seconds: int
    delivery_mode: str = "smtp"
    dev_otp: Optional[str] = None


class OtpVerifyIn(BaseModel):
    code: str = Field(..., min_length=6, max_length=6)
