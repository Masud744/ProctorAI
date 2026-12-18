import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.database import supabase

_bearer = HTTPBearer(auto_error=False)
_DEFAULT_SALT = "proctorai-pseudonym-salt"


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: str
    role: str
    pseudonym_id: str


def _pseudonym_salt() -> bytes:
    secret = os.getenv("TELEMETRY_SALT") or os.getenv("SUPABASE_KEY") or _DEFAULT_SALT
    return secret.encode("utf-8")


def derive_pseudonym_id(user_id: str) -> str:
    """Derive a deterministic non-PII pseudonym from an immutable account ID."""
    digest = hmac.new(_pseudonym_salt(), user_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"stu_{digest[:12]}"


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> AuthenticatedUser:
    """Validate Supabase Bearer JWT and extract identity and role."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail="Authentication required")

    token = credentials.credentials
    try:
        response = supabase.auth.get_user(token)
        user = _extract_attr(response, "user")
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc

    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user_id = str(_extract_attr(user, "id", "") or "")
    email = str(_extract_attr(user, "email", "") or "")
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token claims")

    app_meta = _extract_attr(user, "app_metadata", {}) or {}
    user_meta = _extract_attr(user, "user_metadata", {}) or {}
    role = str(app_meta.get("role") or user_meta.get("role") or "student").lower()

    return AuthenticatedUser(
        user_id=user_id,
        email=email,
        role=role,
        pseudonym_id=derive_pseudonym_id(user_id),
    )


def require_teacher(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
    if user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher access required")
    return user

