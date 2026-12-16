from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from bson import ObjectId

# Default Discord-style role presets created for every new group/server
DEFAULT_GROUP_ROLE_FIXTURES: list[dict[str, Any]] = [
    {
        "name": "Owner",
        "color": "#F59E0B",
        "is_default": False,
        "permissions": {
            "manage_channels": True,
            "manage_roles": True,
            "manage_members": True,
            "delete_messages": True,
            "pin_messages": True,
            "post_in_readonly": True,
        },
    },
    {
        "name": "Moderator",
        "color": "#3B82F6",
        "is_default": False,
        "permissions": {
            "manage_channels": True,
            "manage_roles": False,
            "manage_members": True,
            "delete_messages": True,
            "pin_messages": True,
            "post_in_readonly": True,
        },
    },
    {
        "name": "Member",
        "color": "#6B7280",
        "is_default": True,
        "permissions": {
            "manage_channels": False,
            "manage_roles": False,
            "manage_members": False,
            "delete_messages": False,
            "pin_messages": False,
            "post_in_readonly": False,
        },
    },
]


def now_utc() -> datetime:
    """Return current UTC time."""
    return datetime.now(timezone.utc)


def _serialize_value(value: Any) -> Any:
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return serialize_doc(value)
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    return value


def serialize_doc(
    doc: Optional[dict[str, Any]], exclude_fields: Optional[set[str]] = None
) -> Optional[dict[str, Any]]:
    """Turn MongoDB ObjectIds and datetimes into JSON-safe strings."""
    if doc is None:
        return None
    hidden = exclude_fields or set()
    output: dict[str, Any] = {}
    for key, value in doc.items():
        if key in hidden:
            continue
        if key == "_id":
            output["id"] = str(value)
        else:
            output[key] = _serialize_value(value)
    return output


def serialize_docs(
    docs: Iterable[dict[str, Any]], exclude_fields: Optional[set[str]] = None
) -> list[dict[str, Any]]:
    """Convert a list or MongoDB cursor of documents to JSON-ready dicts."""
    return [
        item
        for doc in docs
        if (item := serialize_doc(doc, exclude_fields=exclude_fields)) is not None
    ]


# --- College Structure ---


def new_college_doc(name: str, code: str, address: str = "") -> dict[str, Any]:
    return {
        "name": name.strip(),
        "code": code.strip().upper(),
        "address": address.strip(),
        "created_at": now_utc(),
    }


def new_department_doc(
    college_id: ObjectId, name: str, code: str, hod_id: Optional[ObjectId] = None
) -> dict[str, Any]:
    return {
        "college_id": college_id,
        "name": name.strip(),
        "code": code.strip().upper(),
        "hod_id": hod_id,
        "created_at": now_utc(),
    }


def new_class_doc(
    college_id: ObjectId,
    department_id: ObjectId,
    name: str,
    semester: int,
    academic_year: str,
) -> dict[str, Any]:
    return {
        "college_id": college_id,
        "department_id": department_id,
        "name": name.strip(),
        "semester": semester,
        "academic_year": academic_year.strip(),
        "created_at": now_utc(),
    }


def new_subject_doc(
    college_id: ObjectId,
    department_id: ObjectId,
    class_id: ObjectId,
    name: str,
    code: str,
) -> dict[str, Any]:
    return {
        "college_id": college_id,
        "department_id": department_id,
        "class_id": class_id,
        "name": name.strip(),
        "code": code.strip().upper(),
        "created_at": now_utc(),
    }


# --- Users, Sessions & Invitations ---


def new_user_doc(
    full_name: str,
    email: str,
    password_hash: str,
    role: str,
    college_id: ObjectId,
    department_id: Optional[ObjectId] = None,
    class_id: Optional[ObjectId] = None,
) -> dict[str, Any]:
    return {
        "full_name": full_name.strip(),
        "email": email.strip().lower(),
        "password_hash": password_hash,
        "role": role,  # "student" | "teacher" | "admin"
        "college_id": college_id,
        "department_id": department_id,
        "class_id": class_id,
        "is_active": True,
        "created_at": now_utc(),
        "updated_at": now_utc(),
    }


def new_session_doc(
    user_id: ObjectId, token_id: str, expires_at: datetime
) -> dict[str, Any]:
    # Saves token_id (jti) so logout can block the token right away
    return {
        "user_id": user_id,
        "token_id": token_id,
        "is_revoked": False,
        "expires_at": expires_at,
        "created_at": now_utc(),
    }


def new_invitation_doc(
    email: str,
    role: str,
    college_id: ObjectId,
    invited_by: ObjectId,
    department_id: Optional[ObjectId] = None,
    class_id: Optional[ObjectId] = None,
) -> dict[str, Any]:
    return {
        "email": email.strip().lower(),
        "role": role,
        "college_id": college_id,
        "department_id": department_id,
        "class_id": class_id,
        "invited_by": invited_by,
        "status": "pending",  # "pending" | "accepted" | "revoked"
        "created_at": now_utc(),
    }


# --- Discord-Style Groups, Roles, Channels & Messages ---


def new_group_doc(
    group_type: str,
    college_id: ObjectId,
    created_by: ObjectId,
    name: Optional[str] = None,
    class_id: Optional[ObjectId] = None,
    subject_id: Optional[ObjectId] = None,
    direct_key: Optional[str] = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "type": group_type,  # "direct" | "group" | "class" | "subject"
        "name": name.strip() if name else None,
        "college_id": college_id,
        "class_id": class_id,
        "subject_id": subject_id,
        "created_by": created_by,
        "last_message": None,
        "created_at": now_utc(),
        "updated_at": now_utc(),
    }
    if direct_key is not None:
        doc["direct_key"] = direct_key
    return doc


def new_group_role_doc(
    group_id: ObjectId,
    name: str,
    permissions: dict[str, bool],
    color: str = "#6B7280",
    is_default: bool = False,
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "name": name.strip(),
        "color": color.strip(),
        "is_default": is_default,
        "permissions": permissions,
        "created_at": now_utc(),
    }


def new_group_member_doc(
    group_id: ObjectId,
    user_id: ObjectId,
    role: str = "member",
    role_ids: Optional[list[ObjectId]] = None,
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "user_id": user_id,
        "role": role,  # "owner" | "moderator" | "member"
        "role_ids": role_ids or [],
        "joined_at": now_utc(),
    }


def new_channel_doc(
    group_id: ObjectId,
    name: str,
    channel_type: str = "text",
    is_readonly: bool = False,
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "name": name.strip().lower(),
        "type": channel_type,  # "text" | "announcements" | "resources"
        "is_readonly": is_readonly,
        "created_at": now_utc(),
    }


def new_message_doc(
    channel_id: ObjectId,
    sender_id: ObjectId,
    content: str,
    reply_to_id: Optional[ObjectId] = None,
    attachment_ids: Optional[list[ObjectId]] = None,
    llm_generated: bool = False,
) -> dict[str, Any]:
    return {
        "channel_id": channel_id,
        "sender_id": sender_id,
        "content": content.strip(),
        "reply_to_id": reply_to_id,
        "attachment_ids": attachment_ids or [],
        "llm_generated": llm_generated,
        "is_pinned": False,
        "is_edited": False,
        "edited_at": None,
        "is_deleted": False,
        "deleted_at": None,
        "created_at": now_utc(),
    }


def new_message_reaction_doc(
    message_id: ObjectId, channel_id: ObjectId, user_id: ObjectId, emoji: str
) -> dict[str, Any]:
    return {
        "message_id": message_id,
        "channel_id": channel_id,
        "user_id": user_id,
        "emoji": emoji.strip(),
        "created_at": now_utc(),
    }


# --- Files, Announcements & Notifications ---


def new_file_doc(
    filename: str,
    original_name: str,
    file_type: str,
    mime_type: str,
    size_bytes: int,
    storage_key: str,
    uploaded_by: ObjectId,
    college_id: ObjectId,
    channel_id: Optional[ObjectId] = None,
    subject_id: Optional[ObjectId] = None,
) -> dict[str, Any]:
    return {
        "filename": filename,
        "original_name": original_name,
        "file_type": file_type,  # "pdf" | "docx" | "pptx"
        "mime_type": mime_type,
        "size_bytes": size_bytes,
        "storage_key": storage_key,
        "uploaded_by": uploaded_by,
        "college_id": college_id,
        "channel_id": channel_id,
        "subject_id": subject_id,
        "created_at": now_utc(),
    }


def new_announcement_doc(
    title: str,
    body: str,
    author_id: ObjectId,
    college_id: ObjectId,
    department_id: Optional[ObjectId] = None,
    class_id: Optional[ObjectId] = None,
) -> dict[str, Any]:
    return {
        "title": title.strip(),
        "body": body.strip(),
        "author_id": author_id,
        "college_id": college_id,
        "department_id": department_id,
        "class_id": class_id,
        "created_at": now_utc(),
    }


def new_notification_doc(
    user_id: ObjectId,
    notif_type: str,
    title: str,
    body: str,
    ref_type: Optional[str] = None,
    ref_id: Optional[ObjectId] = None,
) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "type": notif_type,  # "message" | "announcement"
        "title": title,
        "body": body,
        "ref_type": ref_type,
        "ref_id": ref_id,
        "is_read": False,
        "read_at": None,
        "created_at": now_utc(),
    }


def new_room_doc(
    name: str,
    college_id: ObjectId,
    created_by: ObjectId,
    channel_id: Optional[ObjectId] = None,
    room_type: str = "study",
    is_active: bool = True,
) -> dict[str, Any]:
    """Create a voice/video/study room document (backed by free Jitsi/JWT tokens)."""
    return {
        "name": name.strip(),
        "college_id": college_id,
        "channel_id": channel_id,
        "created_by": created_by,
        "room_type": room_type.strip().lower(),  # "study" | "lecture" | "group"
        "is_active": is_active,
        "created_at": now_utc(),
    }
