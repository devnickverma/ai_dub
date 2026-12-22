"""Project sharing endpoints gated by OTP email verification and @gmail.com recipients."""

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_verified_user, is_verified_gmail, normalize_gmail
from app.models.entities import Project, ProjectShare, User

router = APIRouter(prefix="/api/projects", tags=["projects"])


class ProjectShareRequest(BaseModel):
    recipient_email: EmailStr
    permission: Literal["viewer", "editor"] = "viewer"


class ProjectShareOut(BaseModel):
    id: str
    project_id: str
    recipient_email: str
    permission: str
    created_at: datetime


@router.post("/{project_id}/share", response_model=ProjectShareOut)
def share_project(
    project_id: str,
    req: ProjectShareRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> ProjectShareOut:
    if not current_user.is_email_verified:
        raise HTTPException(status_code=403, detail="Email OTP verification required before sharing.")

    recipient = normalize_gmail(req.recipient_email)
    if not is_verified_gmail(recipient):
        raise HTTPException(status_code=400, detail="Only @gmail.com recipient emails are allowed.")
    if recipient == normalize_gmail(current_user.email):
        raise HTTPException(status_code=400, detail="Cannot share a project with yourself.")

    project = (
        db.query(Project)
        .filter(Project.id == project_id, Project.user_id == current_user.id)
        .first()
    )
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    existing = (
        db.query(ProjectShare)
        .filter(ProjectShare.project_id == project.id, ProjectShare.recipient_email == recipient)
        .first()
    )
    if existing is not None:
        existing.permission = req.permission
        db.commit()
        db.refresh(existing)
        share = existing
    else:
        share = ProjectShare(
            project_id=project.id,
            owner_user_id=current_user.id,
            recipient_email=recipient,
            permission=req.permission,
        )
        db.add(share)
        db.commit()
        db.refresh(share)

    return ProjectShareOut(
        id=str(share.id),
        project_id=str(share.project_id),
        recipient_email=share.recipient_email,
        permission=share.permission,
        created_at=share.created_at,
    )


@router.get("/{project_id}/shares", response_model=list[ProjectShareOut])
def list_project_shares(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> list[ProjectShareOut]:
    project = (
        db.query(Project)
        .filter(Project.id == project_id, Project.user_id == current_user.id)
        .first()
    )
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    rows = (
        db.query(ProjectShare)
        .filter(ProjectShare.project_id == project.id)
        .order_by(ProjectShare.created_at.asc())
        .all()
    )
    return [
        ProjectShareOut(
            id=str(r.id),
            project_id=str(r.project_id),
            recipient_email=r.recipient_email,
            permission=r.permission,
            created_at=r.created_at,
        )
        for r in rows
    ]
