"""Authentication & RBAC User Management endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.security import (
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)
from backend.db.models import User
from backend.db.session import get_db
from backend.schemas.auth import (
    CreateUserRequest,
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UpdateUserRequest,
    UserOut,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


def _to_user_out(u: User) -> UserOut:
    return UserOut(
        id=u.id,
        username=u.username,
        full_name=u.full_name,
        email=u.email,
        role=u.role,
        is_active=u.is_active,
        created_at=u.created_at,
        last_login_at=u.last_login_at,
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.scalars(select(User).where(User.username == payload.username.strip())).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated. Contact an administrator.",
        )
    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user)
    token = create_access_token(username=user.username, role=user.role, user_id=user.id)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.auth_token_expire_minutes,
        user=_to_user_out(user),
    )


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register_viewer(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    uname = payload.username.strip()
    existing = db.scalars(select(User).where(User.username == uname)).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Username '{uname}' is already taken.")

    user = User(
        username=uname,
        full_name=payload.full_name.strip(),
        email=payload.email.strip() if payload.email else None,
        role="Viewer",
        password_hash=hash_password(payload.password),
        is_active=True,
        last_login_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(username=user.username, role=user.role, user_id=user.id)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.auth_token_expire_minutes,
        user=_to_user_out(user),
    )


@router.get("/me", response_model=UserOut)
def read_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return _to_user_out(current_user)


@router.get("/users", response_model=List[UserOut])
def list_users(
    _admin: User = Depends(require_roles("Admin")),
    db: Session = Depends(get_db),
) -> List[UserOut]:
    users = list(db.scalars(select(User).order_by(User.id)).all())
    return [_to_user_out(u) for u in users]


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def admin_create_user(
    payload: CreateUserRequest,
    _admin: User = Depends(require_roles("Admin")),
    db: Session = Depends(get_db),
) -> UserOut:
    uname = payload.username.strip()
    if db.scalars(select(User).where(User.username == uname)).first() is not None:
        raise HTTPException(status_code=409, detail=f"Username '{uname}' already exists.")
    user = User(
        username=uname,
        full_name=payload.full_name.strip(),
        email=payload.email.strip() if payload.email else None,
        role=payload.role,
        password_hash=hash_password(payload.password),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _to_user_out(user)


@router.patch("/users/{user_id}", response_model=UserOut)
def admin_update_user(
    user_id: int,
    payload: UpdateUserRequest,
    admin_user: User = Depends(require_roles("Admin")),
    db: Session = Depends(get_db),
) -> UserOut:
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")
    if target.id == getattr(admin_user, "id", None) and payload.is_active is False:
        raise HTTPException(status_code=400, detail="Cannot deactivate your own active Admin account.")
    if payload.role is not None:
        target.role = payload.role
    if payload.is_active is not None:
        target.is_active = payload.is_active
    db.commit()
    db.refresh(target)
    return _to_user_out(target)
