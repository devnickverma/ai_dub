"""User usage logs and per-provider aggregation endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_verified_user
from app.models.entities import UsageLog, User
from app.schemas.projects import ProviderAggregateOut, UsageLogOut, UsageSummaryOut

router = APIRouter(prefix="/api/usage", tags=["usage"])


@router.get("", response_model=UsageSummaryOut)
def get_usage(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> UsageSummaryOut:
    logs = (
        db.query(UsageLog)
        .filter(UsageLog.user_id == current_user.id)
        .order_by(UsageLog.created_at.desc())
        .limit(100)
        .all()
    )

    agg_rows = (
        db.query(
            UsageLog.provider,
            func.count(UsageLog.id),
            func.coalesce(func.sum(UsageLog.chars_or_seconds), 0.0),
        )
        .filter(UsageLog.user_id == current_user.id)
        .group_by(UsageLog.provider)
        .all()
    )

    return UsageSummaryOut(
        logs=[
            UsageLogOut(
                id=str(row.id),
                provider=row.provider,
                operation=row.operation,
                chars_or_seconds=row.chars_or_seconds,
                status=row.status,
                created_at=row.created_at,
            )
            for row in logs
        ],
        totals_by_provider=[
            ProviderAggregateOut(
                provider=prov,
                total_calls=int(cnt),
                total_chars_or_seconds=float(total_val),
            )
            for prov, cnt, total_val in agg_rows
        ],
    )
