"""PBKDF2 password hashing, RFC-7519 HS256 JWT tokens, and FastAPI RBAC dependencies."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.db.models import User
from backend.db.session import get_db

bearer_scheme = HTTPBearer(auto_error=False)


def _get_jwt_secret() -> str:
    if settings.auth_secret_key:
        return settings.auth_secret_key
    secret_file = settings.data_dir / ".jwt_secret"
    if secret_file.exists():
        val = secret_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    settings.ensure_directories()
    generated = secrets.token_urlsafe(48)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


def hash_password(password: str) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 (120k iterations + random 16-byte salt)."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256$120000${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored PBKDF2 hash in constant time."""
    try:
        algo, iter_s, salt, hex_digest = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iter_s)
        )
        return hmac.compare_digest(dk.hex(), hex_digest)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def create_access_token(
    username: str,
    role: str,
    user_id: int,
    expires_minutes: Optional[int] = None,
) -> str:
    """Create a signed HS256 JWT access token."""
    ttl = (expires_minutes if expires_minutes is not None else settings.auth_token_expire_minutes) * 60
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": username,
        "uid": user_id,
        "role": role,
        "iat": now,
        "exp": now + max(60, ttl),
    }
    h_enc = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_enc = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_enc}.{p_enc}".encode("ascii")
    sig = hmac.new(_get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_enc}.{p_enc}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Dict[str, Any]:
    """Verify HS256 signature & expiration and return token claims."""
    try:
        h_enc, p_enc, s_enc = token.split(".", 2)
        signing_input = f"{h_enc}.{p_enc}".encode("ascii")
        expected_sig = hmac.new(
            _get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(s_enc)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64url_decode(p_enc).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def seed_default_users(db: Session) -> None:
    """Seed starter Admin, Operator, and Viewer accounts if users table is empty."""
    count = int(db.scalar(select(func.count()).select_from(User)) or 0)
    if count > 0:
        return
    defaults = [
        ("admin", "Facility Administrator", "admin@gridsense.local", "Admin", "GridSense@2026"),
        ("operator", "Grid Operations Engineer", "operator@gridsense.local", "Operator", "Operator@2026"),
        ("viewer", "Energy Analyst (Read-Only)", "viewer@gridsense.local", "Viewer", "Viewer@2026"),
    ]
    for uname, fname, email, role, pwd in defaults:
        db.add(
            User(
                username=uname,
                full_name=fname,
                email=email,
                role=role,
                password_hash=hash_password(pwd),
                is_active=True,
            )
        )
    db.commit()


def get_current_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Any:
    """Resolve authenticated user from Bearer token (or local Admin when auth_enabled=False)."""
    if not settings.auth_enabled:
        return SimpleNamespace(
            id=0,
            username="local_admin",
            full_name="Local Workstation",
            email="local@gridsense.local",
            role="Admin",
            is_active=True,
        )

    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    claims = decode_access_token(creds.credentials)
    username = str(claims.get("sub", ""))
    user = db.scalars(select(User).where(User.username == username)).first()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive or no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*allowed_roles: str) -> Callable:
    """FastAPI dependency enforcing role-based access control."""

    def _checker(current_user: Any = Depends(get_current_user)) -> Any:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role}' lacks permission. Required: {', '.join(allowed_roles)}.",
            )
        return current_user

    return _checker
