import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import bcrypt
import jwt
from bson import ObjectId
from fastapi import Header, HTTPException

from db import db, to_object_id
from models import now_utc

JWT_SECRET = os.getenv("JWT_SECRET", "change-this-dev-secret-key-in-env-32bytes")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
VALID_ROLES = {"student", "teacher", "admin"}
ALL_GROUP_PERMISSIONS = {
    "manage_channels": True,
    "manage_roles": True,
    "manage_members": True,
    "delete_messages": True,
    "pin_messages": True,
    "post_in_readonly": True,
}


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_signup_input(
    email: str, password: str, full_name: str
) -> tuple[bool, Optional[str]]:
    """Check name, email format, and password strength (8+ chars, letters + numbers)."""
    if not full_name.strip():
        return False, "Full name is required."
    if not EMAIL_RE.match(normalize_email(email)):
        return False, "Invalid email address."
    has_digit = any(c.isdigit() for c in password)
    has_letter = any(c.isalpha() for c in password)
    if len(password) < 8 or not has_digit or not has_letter:
        return False, "Password must be 8+ characters with letters and numbers."
    return True, None


def hash_password(password: str) -> str:
    """Turn plain password into a safe bcrypt hash."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, stored_hash: str) -> bool:
    """Check if login password matches the saved hash."""
    if not stored_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user: dict[str, Any]) -> tuple[str, str, datetime]:
    """Create a JWT token and return (token, token_id, expiry_time)."""
    jti = secrets.token_urlsafe(24)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": str(user["_id"]),
        "role": user["role"],
        "college_id": str(user["college_id"]) if user.get("college_id") else None,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return token, jti, expires_at


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify JWT signature and expiry, then return payload data."""
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])


def verify_token_and_session(token: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify JWT token, check it was not logged out, and load the active user."""
    try:
        claims = decode_access_token(token)
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token.") from exc

    # Check MongoDB session so logged-out tokens stop working immediately
    session = db.sessions.find_one(
        {"token_id": claims.get("jti"), "is_revoked": False}
    )
    if not session:
        raise HTTPException(status_code=401, detail="Session expired or logged out.")
    expires_at = session["expires_at"]
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= now_utc():
        raise HTTPException(status_code=401, detail="Session expired or logged out.")

    user = db.users.find_one({"_id": to_object_id(claims.get("sub"), "user_id")})
    if not user or not user.get("is_active", True):
        raise HTTPException(status_code=401, detail="User account not found or inactive.")

    return user, claims


def get_current_user(authorization: str = Header(...)) -> dict[str, Any]:
    """Read 'Bearer <token>' from request header and return the logged-in user."""
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    user, claims = verify_token_and_session(token)
    # Save jti on user dict temporarily so /auth/logout knows which session to revoke
    user["_current_jti"] = claims.get("jti")
    return user


def authorize_action(
    user: dict[str, Any],
    allowed_roles: list[str],
    target_college_id: Any = None,
    is_group_member: bool = True,
) -> None:
    """Check role permission, same-college access, and group membership."""
    if not user.get("is_active", True):
        raise HTTPException(status_code=403, detail="Account is inactive.")

    role = user.get("role")
    if role not in allowed_roles:
        raise HTTPException(status_code=403, detail="Insufficient role permissions.")

    # Students and teachers can only access data inside their own college
    if (
        role != "admin"
        and target_college_id is not None
        and user.get("college_id") != target_college_id
    ):
        raise HTTPException(status_code=403, detail="Cross-college access denied.")

    # Block non-members from reading or posting in private groups/channels
    if role != "admin" and not is_group_member:
        raise HTTPException(
            status_code=403, detail="You are not a member of this group or channel."
        )


def get_member_permissions(
    group_id: ObjectId, user: dict[str, Any]
) -> dict[str, bool]:
    """Combine permissions from the user's global role and Discord-style group roles."""
    if user.get("role") == "admin":
        return dict(ALL_GROUP_PERMISSIONS)

    member = db.group_members.find_one({"group_id": group_id, "user_id": user["_id"]})
    if not member:
        return {key: False for key in ALL_GROUP_PERMISSIONS}

    if member.get("role") == "owner":
        return dict(ALL_GROUP_PERMISSIONS)

    perms = {key: False for key in ALL_GROUP_PERMISSIONS}
    # Teachers can always post in readonly channels inside groups they belong to
    if user.get("role") == "teacher":
        perms["post_in_readonly"] = True

    role_ids = member.get("role_ids") or []
    if role_ids:
        for role_doc in db.group_roles.find(
            {"_id": {"$in": role_ids}, "group_id": group_id}
        ):
            for perm_key, enabled in role_doc.get("permissions", {}).items():
                if enabled and perm_key in perms:
                    perms[perm_key] = True
    return perms


def require_group_permission(
    group_id: ObjectId, user: dict[str, Any], permission_key: str
) -> None:
    """Ensure the user holds a specific Discord permission inside the group."""
    perms = get_member_permissions(group_id, user)
    if not perms.get(permission_key, False):
        raise HTTPException(
            status_code=403,
            detail=f"Missing group permission: '{permission_key}'.",
        )
