"""Project & usage schemas (ready for Phase 4/5)."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class ProjectOut(BaseModel):
    id: str
    user_id: str
    type: str
    title: str
    source_file_url: Optional[str] = None
    status: str
    created_at: datetime


class UsageLogOut(BaseModel):
    id: str
    provider: str
    operation: str
    chars_or_seconds: float
    status: str
    created_at: datetime


class ProviderAggregateOut(BaseModel):
    provider: str
    total_calls: int
    total_chars_or_seconds: float


class UsageSummaryOut(BaseModel):
    logs: list[UsageLogOut]
    totals_by_provider: list[ProviderAggregateOut]
