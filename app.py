import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
import uvicorn
from bson import ObjectId
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from auth import (
    ALL_GROUP_PERMISSIONS,
    JWT_ALGORITHM,
    JWT_SECRET,
    VALID_ROLES,
    authorize_action,
    create_access_token,
    get_current_user,
    get_member_permissions,
    hash_password,
    normalize_email,
    require_group_permission,
    validate_signup_input,
    verify_password,
    verify_token_and_session,
)
from db import DB_NAME, db, init_db, ping_db, require_doc, to_object_id
from models import (
    DEFAULT_GROUP_ROLE_FIXTURES,
    new_announcement_doc,
    new_channel_doc,
    new_class_doc,
    new_college_doc,
    new_department_doc,
    new_file_doc,
    new_group_doc,
    new_group_member_doc,
    new_group_role_doc,
    new_invitation_doc,
    new_message_doc,
    new_message_reaction_doc,
    new_room_doc,
    new_session_doc,
    new_subject_doc,
    new_user_doc,
    now_utc,
    serialize_doc,
    serialize_docs,
)
from services import (
    MAX_FILE_SIZE_BYTES,
    WebSocketRoomManager,
    call_ai_task,
    call_llm,
    create_notifications_for_users,
    delete_upload_from_disk,
    mark_notifications_read,
    resolve_upload_path,
    save_upload_to_disk,
    unread_notification_count,
    validate_upload,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Connect to MongoDB Atlas and create indexes when the server starts
    init_db()
    yield


app = FastAPI(
    title="Student Communication Platform Backend",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rooms = WebSocketRoomManager()


# --- Request Body Schemas ---


class CollegeCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=150)
    code: str = Field(..., min_length=2, max_length=20)
    address: str = Field(default="", max_length=300)


class CollegeUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=150)
    address: Optional[str] = Field(default=None, max_length=300)


class DepartmentCreateRequest(BaseModel):
    college_id: str
    name: str = Field(..., min_length=2, max_length=150)
    code: str = Field(..., min_length=2, max_length=20)
    hod_id: Optional[str] = None


class DepartmentUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=150)
    hod_id: Optional[str] = None


class ClassCreateRequest(BaseModel):
    college_id: str
    department_id: str
    name: str = Field(..., min_length=1, max_length=100)
    semester: int = Field(..., ge=1, le=12)
    academic_year: str = Field(..., min_length=4, max_length=20)


class ClassUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    semester: Optional[int] = Field(default=None, ge=1, le=12)
    academic_year: Optional[str] = Field(default=None, min_length=4, max_length=20)


class SubjectCreateRequest(BaseModel):
    college_id: str
    department_id: str
    class_id: str
    name: str = Field(..., min_length=2, max_length=150)
    code: str = Field(..., min_length=2, max_length=20)


class SubjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=150)


class InviteCreateRequest(BaseModel):
    email: str
    role: str = "student"  # "student" | "teacher" | "admin"
    department_id: Optional[str] = None
    class_id: Optional[str] = None


class SignupRequest(BaseModel):
    full_name: str
    email: str
    password: str
    college_id: str
    department_id: Optional[str] = None
    class_id: Optional[str] = None
    role: str = "student"


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)


class AdminUserUpdateRequest(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None
    department_id: Optional[str] = None
    class_id: Optional[str] = None


class GroupCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    group_type: str = "group"  # "group" | "class" | "subject"
    class_id: Optional[str] = None
    subject_id: Optional[str] = None
    member_ids: list[str] = []


class GroupUpdateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class GroupRoleCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    color: str = Field(default="#3B82F6", max_length=20)
    permissions: dict[str, bool] = Field(default_factory=dict)


class GroupRoleUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=40)
    color: Optional[str] = Field(default=None, max_length=20)
    permissions: Optional[dict[str, bool]] = None


class AddGroupMembersRequest(BaseModel):
    member_ids: list[str] = Field(..., min_length=1)


class AssignMemberRolesRequest(BaseModel):
    role_ids: list[str]


class DirectChatRequest(BaseModel):
    recipient_id: str


class ChannelCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    channel_type: str = "text"  # "text" | "announcements" | "resources"
    is_readonly: Optional[bool] = None


class ChannelUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=60)
    is_readonly: Optional[bool] = None


class MessageCreateRequest(BaseModel):
    channel_id: str
    content: str = Field(..., min_length=1, max_length=4000)
    reply_to_id: Optional[str] = None
    attachment_ids: list[str] = []


class MessageUpdateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)


class ReactionRequest(BaseModel):
    emoji: str = Field(..., min_length=1, max_length=16)


class AnnouncementCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    body: str = Field(..., min_length=2, max_length=4000)
    department_id: Optional[str] = None
    class_id: Optional[str] = None


class AnnouncementUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=2, max_length=200)
    body: Optional[str] = Field(default=None, min_length=2, max_length=4000)


class MarkReadRequest(BaseModel):
    notification_ids: Optional[list[str]] = None


class AskAIRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    save_to_channel: bool = True


# --- Shared Helpers ---


def _require_group_access(group_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Verify group exists and user belongs to it (and its college)."""
    group_oid = to_object_id(group_id, "group_id")
    group = require_doc(db.groups, group_oid, "Group")
    is_member = (
        db.group_members.find_one({"group_id": group["_id"], "user_id": user["_id"]})
        is not None
    )
    authorize_action(
        user,
        ["admin", "teacher", "student"],
        target_college_id=group["college_id"],
        is_group_member=is_member,
    )
    return group


def _require_channel_access(
    channel_id: str, user: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify channel exists and user has access to its parent group and college."""
    channel_oid = to_object_id(channel_id, "channel_id")
    channel = require_doc(db.channels, channel_oid, "Channel")
    group = require_doc(db.groups, channel["group_id"], "Group")

    is_member = (
        db.group_members.find_one({"group_id": group["_id"], "user_id": user["_id"]})
        is not None
    )
    authorize_action(
        user,
        ["admin", "teacher", "student"],
        target_college_id=group["college_id"],
        is_group_member=is_member,
    )
    return channel, group


def _create_default_group_roles(group_id: ObjectId) -> dict[str, ObjectId]:
    """Insert Owner, Moderator, and Member Discord role presets for a new group."""
    role_docs = [
        new_group_role_doc(
            group_id=group_id,
            name=preset["name"],
            permissions=dict(preset["permissions"]),
            color=preset["color"],
            is_default=preset["is_default"],
        )
        for preset in DEFAULT_GROUP_ROLE_FIXTURES
    ]
    result = db.group_roles.insert_many(role_docs)
    return {
        doc["name"]: inserted_id
        for doc, inserted_id in zip(role_docs, result.inserted_ids)
    }


def _delete_channel_files(channel_ids: list[ObjectId]) -> None:
    """Delete uploaded files from disk and MongoDB for the given channels."""
    if not channel_ids:
        return
    for file_doc in db.files.find({"channel_id": {"$in": channel_ids}}, {"storage_key": 1}):
        if file_doc.get("storage_key"):
            delete_upload_from_disk(file_doc["storage_key"])
    db.files.delete_many({"channel_id": {"$in": channel_ids}})


def _delete_channel_cascade(channel_id: ObjectId) -> None:
    """Remove a channel along with its messages, reactions, and files."""
    _delete_channel_files([channel_id])
    db.message_reactions.delete_many({"channel_id": channel_id})
    db.messages.delete_many({"channel_id": channel_id})
    db.channels.delete_one({"_id": channel_id})


def _delete_group_cascade(group_id: ObjectId) -> None:
    """Remove a group along with its channels, messages, reactions, files, roles, and members."""
    channel_ids = [
        c["_id"] for c in db.channels.find({"group_id": group_id}, {"_id": 1})
    ]
    if channel_ids:
        _delete_channel_files(channel_ids)
        db.message_reactions.delete_many({"channel_id": {"$in": channel_ids}})
        db.messages.delete_many({"channel_id": {"$in": channel_ids}})
    db.channels.delete_many({"group_id": group_id})
    db.group_members.delete_many({"group_id": group_id})
    db.group_roles.delete_many({"group_id": group_id})
    db.groups.delete_one({"_id": group_id})


def _validate_dept_and_class(
    college_oid: ObjectId,
    department_id: Optional[str],
    class_id: Optional[str],
) -> tuple[Optional[ObjectId], Optional[ObjectId]]:
    """Verify department and class belong to the college and match each other."""
    dept_oid = to_object_id(department_id, "department_id")
    if dept_oid:
        dept = require_doc(db.departments, dept_oid, "Department")
        if dept["college_id"] != college_oid:
            raise HTTPException(
                status_code=400, detail="Department does not belong to this college."
            )
    class_oid = to_object_id(class_id, "class_id")
    if class_oid:
        cls = require_doc(db.classes, class_oid, "Class")
        if cls["college_id"] != college_oid:
            raise HTTPException(
                status_code=400, detail="Class does not belong to this college."
            )
        if dept_oid and cls["department_id"] != dept_oid:
            raise HTTPException(
                status_code=400, detail="Class does not belong to this department."
            )
    return dept_oid, class_oid


def _validate_hod(college_oid: ObjectId, hod_id: Optional[str]) -> Optional[ObjectId]:
    """Verify department head is an active teacher or admin in the same college."""
    hod_oid = to_object_id(hod_id, "hod_id")
    if not hod_oid:
        return None
    hod = require_doc(db.users, hod_oid, "HOD user")
    if not hod.get("is_active", True):
        raise HTTPException(status_code=400, detail="HOD user is inactive.")
    if hod["college_id"] != college_oid:
        raise HTTPException(status_code=400, detail="HOD belongs to another college.")
    if hod.get("role") not in {"teacher", "admin"}:
        raise HTTPException(status_code=400, detail="HOD must be a teacher or admin.")
    return hod_oid


def _persist_and_notify_message(
    channel: dict[str, Any],
    sender_id: ObjectId,
    content: str,
    reply_to_id: Optional[ObjectId] = None,
    attachment_ids: Optional[list[ObjectId]] = None,
    llm_generated: bool = False,
) -> dict[str, Any]:
    """Save message, update group preview, and notify other group members."""
    cleaned = content.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Message content cannot be empty.")

    msg_doc = new_message_doc(
        channel_id=channel["_id"],
        sender_id=sender_id,
        content=cleaned,
        reply_to_id=reply_to_id,
        attachment_ids=attachment_ids,
        llm_generated=llm_generated,
    )
    msg_doc["_id"] = db.messages.insert_one(msg_doc).inserted_id

    db.groups.update_one(
        {"_id": channel["group_id"]},
        {
            "$set": {
                "last_message": {
                    "message_id": msg_doc["_id"],
                    "sender_id": sender_id,
                    "preview_text": cleaned[:120],
                    "sent_at": msg_doc["created_at"],
                },
                "updated_at": msg_doc["created_at"],
            }
        },
    )

    recipient_ids = [
        member["user_id"]
        for member in db.group_members.find({"group_id": channel["group_id"]})
        if member["user_id"] != sender_id
    ]
    create_notifications_for_users(
        db=db,
        user_ids=recipient_ids,
        notif_type="message",
        title=f"New message in #{channel['name']}",
        body=cleaned[:120],
        ref_type="message",
        ref_id=msg_doc["_id"],
    )
    serialized = serialize_doc(msg_doc) or {}
    sender = db.users.find_one({"_id": sender_id}, {"full_name": 1, "role": 1})
    serialized["sender"] = (
        {
            "id": str(sender["_id"]),
            "full_name": sender.get("full_name", "User"),
            "role": sender.get("role", "student"),
        }
        if sender
        else None
    )
    serialized["event"] = "message_created"
    return serialized


def _attach_senders(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach sender name and role onto serialized message dicts in one query."""
    if not messages:
        return messages
    sender_oids = list({ObjectId(m["sender_id"]) for m in messages if m.get("sender_id")})
    users_by_id = {
        str(u["_id"]): {
            "id": str(u["_id"]),
            "full_name": u.get("full_name", "User"),
            "role": u.get("role", "student"),
        }
        for u in db.users.find({"_id": {"$in": sender_oids}}, {"full_name": 1, "role": 1})
    }
    for msg in messages:
        msg["sender"] = users_by_id.get(msg.get("sender_id", ""))
    return messages


def _attach_reactions(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group emoji reaction counts onto serialized message dicts."""
    if not messages:
        return messages
    msg_oids = [ObjectId(m["id"]) for m in messages]
    grouped: dict[str, dict[str, list[str]]] = {}
    for rx in db.message_reactions.find({"message_id": {"$in": msg_oids}}):
        mid = str(rx["message_id"])
        emoji = rx["emoji"]
        grouped.setdefault(mid, {}).setdefault(emoji, []).append(str(rx["user_id"]))

    for msg in messages:
        emoji_map = grouped.get(msg["id"], {})
        msg["reactions"] = [
            {"emoji": emoji, "count": len(users), "user_ids": users}
            for emoji, users in emoji_map.items()
        ]
    return messages


def _resolve_target_college_id(
    current_user: dict[str, Any], college_id_str: Optional[str]
) -> ObjectId:
    """Admins can query any valid college; students and teachers stay in their own."""
    if current_user["role"] == "admin" and college_id_str:
        college_oid = to_object_id(college_id_str, "college_id")
        require_doc(db.colleges, college_oid, "College")
        return college_oid  # type: ignore[return-value]
    return current_user["college_id"]


# --- Health Check ---


@app.get("/health")
def health_check() -> dict[str, str]:
    try:
        ping_db()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unreachable.") from exc
    return {"status": "ok", "database": DB_NAME}


# --- 1. College Structure (Full CRUD) ---


@app.post("/colleges", status_code=201)
def create_college(
    payload: CollegeCreateRequest,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    # First college can be created without login; after any user exists, require admin
    if db.users.count_documents({}) > 0:
        if not authorization:
            raise HTTPException(status_code=401, detail="Admin login required.")
        user = get_current_user(authorization)
        authorize_action(user, ["admin"])

    doc = new_college_doc(payload.name, payload.code, payload.address)
    try:
        doc["_id"] = db.colleges.insert_one(doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(status_code=409, detail="College code already exists.") from exc
    return serialize_doc(doc) or {}


@app.get("/colleges")
def list_colleges() -> list[dict[str, Any]]:
    return serialize_docs(db.colleges.find().sort("created_at", -1))


@app.patch("/colleges/{college_id}")
def update_college(
    college_id: str,
    payload: CollegeUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    authorize_action(current_user, ["admin"])
    college_oid = to_object_id(college_id, "college_id")
    require_doc(db.colleges, college_oid, "College")

    updates: dict[str, Any] = {}
    if payload.name is not None:
        updates["name"] = payload.name.strip()
    if payload.address is not None:
        updates["address"] = payload.address.strip()
    if updates:
        db.colleges.update_one({"_id": college_oid}, {"$set": updates})
    return serialize_doc(db.colleges.find_one({"_id": college_oid})) or {}


@app.delete("/colleges/{college_id}")
def delete_college(
    college_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    authorize_action(current_user, ["admin"])
    college_oid = to_object_id(college_id, "college_id")
    require_doc(db.colleges, college_oid, "College")
    if db.users.count_documents({"college_id": college_oid}) > 0:
        raise HTTPException(
            status_code=409, detail="Cannot delete college that still has users."
        )
    if db.departments.count_documents({"college_id": college_oid}) > 0:
        raise HTTPException(
            status_code=409, detail="Delete departments in this college first."
        )
    if db.groups.count_documents({"college_id": college_oid}) > 0:
        raise HTTPException(
            status_code=409, detail="Delete groups in this college first."
        )
    db.colleges.delete_one({"_id": college_oid})
    return {"detail": "College deleted."}


@app.post("/departments", status_code=201)
def create_department(
    payload: DepartmentCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    college_oid = to_object_id(payload.college_id, "college_id")
    require_doc(db.colleges, college_oid, "College")
    authorize_action(current_user, ["admin"], target_college_id=college_oid)
    hod_oid = _validate_hod(college_oid, payload.hod_id)  # type: ignore[arg-type]

    doc = new_department_doc(college_oid, payload.name, payload.code, hod_id=hod_oid)  # type: ignore[arg-type]
    try:
        doc["_id"] = db.departments.insert_one(doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=409, detail="Department code already exists in this college."
        ) from exc
    return serialize_doc(doc) or {}


@app.get("/departments")
def list_departments(
    college_id: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    target_college = _resolve_target_college_id(current_user, college_id)
    return serialize_docs(
        db.departments.find({"college_id": target_college}).sort("name", 1)
    )


@app.patch("/departments/{department_id}")
def update_department(
    department_id: str,
    payload: DepartmentUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    dept_oid = to_object_id(department_id, "department_id")
    dept = require_doc(db.departments, dept_oid, "Department")
    authorize_action(current_user, ["admin"], target_college_id=dept["college_id"])
    updates: dict[str, Any] = {}
    if payload.name is not None:
        updates["name"] = payload.name.strip()
    if payload.hod_id is not None:
        updates["hod_id"] = _validate_hod(dept["college_id"], payload.hod_id)
    if updates:
        db.departments.update_one({"_id": dept_oid}, {"$set": updates})
    return serialize_doc(db.departments.find_one({"_id": dept_oid})) or {}


@app.delete("/departments/{department_id}")
def delete_department(
    department_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    dept_oid = to_object_id(department_id, "department_id")
    dept = require_doc(db.departments, dept_oid, "Department")
    authorize_action(current_user, ["admin"], target_college_id=dept["college_id"])
    if db.classes.count_documents({"department_id": dept_oid}) > 0:
        raise HTTPException(
            status_code=409, detail="Delete classes in this department first."
        )
    if db.users.count_documents({"department_id": dept_oid}) > 0:
        raise HTTPException(
            status_code=409, detail="Reassign users in this department first."
        )
    db.departments.delete_one({"_id": dept_oid})
    return {"detail": "Department deleted."}


@app.post("/classes", status_code=201)
def create_class(
    payload: ClassCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    college_oid = to_object_id(payload.college_id, "college_id")
    dept_oid = to_object_id(payload.department_id, "department_id")
    require_doc(db.colleges, college_oid, "College")
    dept = require_doc(db.departments, dept_oid, "Department")
    if dept["college_id"] != college_oid:
        raise HTTPException(
            status_code=400, detail="Department does not belong to this college."
        )
    authorize_action(current_user, ["admin", "teacher"], target_college_id=college_oid)

    doc = new_class_doc(
        college_oid, dept_oid, payload.name, payload.semester, payload.academic_year  # type: ignore[arg-type]
    )
    doc["_id"] = db.classes.insert_one(doc).inserted_id
    return serialize_doc(doc) or {}


@app.get("/classes")
def list_classes(
    college_id: Optional[str] = Query(default=None),
    department_id: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {
        "college_id": _resolve_target_college_id(current_user, college_id)
    }
    if department_id:
        query["department_id"] = to_object_id(department_id, "department_id")
    return serialize_docs(db.classes.find(query).sort("semester", 1))


@app.patch("/classes/{class_id}")
def update_class(
    class_id: str,
    payload: ClassUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    class_oid = to_object_id(class_id, "class_id")
    cls = require_doc(db.classes, class_oid, "Class")
    authorize_action(current_user, ["admin", "teacher"], target_college_id=cls["college_id"])

    updates: dict[str, Any] = {}
    if payload.name is not None:
        updates["name"] = payload.name.strip()
    if payload.semester is not None:
        updates["semester"] = payload.semester
    if payload.academic_year is not None:
        updates["academic_year"] = payload.academic_year.strip()
    if updates:
        db.classes.update_one({"_id": class_oid}, {"$set": updates})
    return serialize_doc(db.classes.find_one({"_id": class_oid})) or {}


@app.delete("/classes/{class_id}")
def delete_class(
    class_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    class_oid = to_object_id(class_id, "class_id")
    cls = require_doc(db.classes, class_oid, "Class")
    authorize_action(current_user, ["admin"], target_college_id=cls["college_id"])
    if db.subjects.count_documents({"class_id": class_oid}) > 0:
        raise HTTPException(status_code=409, detail="Delete subjects in this class first.")
    if db.groups.count_documents({"class_id": class_oid}) > 0:
        raise HTTPException(status_code=409, detail="Delete groups in this class first.")
    db.classes.delete_one({"_id": class_oid})
    return {"detail": "Class deleted."}


@app.post("/subjects", status_code=201)
def create_subject(
    payload: SubjectCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    college_oid = to_object_id(payload.college_id, "college_id")
    dept_oid = to_object_id(payload.department_id, "department_id")
    class_oid = to_object_id(payload.class_id, "class_id")
    require_doc(db.colleges, college_oid, "College")
    dept = require_doc(db.departments, dept_oid, "Department")
    cls = require_doc(db.classes, class_oid, "Class")
    if dept["college_id"] != college_oid or cls["department_id"] != dept_oid:
        raise HTTPException(
            status_code=400, detail="Class/department does not match the college."
        )
    authorize_action(current_user, ["admin", "teacher"], target_college_id=college_oid)

    doc = new_subject_doc(
        college_oid, dept_oid, class_oid, payload.name, payload.code  # type: ignore[arg-type]
    )
    try:
        doc["_id"] = db.subjects.insert_one(doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=409, detail="Subject code already exists in this class."
        ) from exc
    return serialize_doc(doc) or {}


@app.get("/subjects")
def list_subjects(
    college_id: Optional[str] = Query(default=None),
    class_id: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {
        "college_id": _resolve_target_college_id(current_user, college_id)
    }
    if class_id:
        query["class_id"] = to_object_id(class_id, "class_id")
    return serialize_docs(db.subjects.find(query).sort("name", 1))


@app.patch("/subjects/{subject_id}")
def update_subject(
    subject_id: str,
    payload: SubjectUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    subject_oid = to_object_id(subject_id, "subject_id")
    subj = require_doc(db.subjects, subject_oid, "Subject")
    authorize_action(current_user, ["admin", "teacher"], target_college_id=subj["college_id"])
    if payload.name is not None:
        db.subjects.update_one(
            {"_id": subject_oid}, {"$set": {"name": payload.name.strip()}}
        )
    return serialize_doc(db.subjects.find_one({"_id": subject_oid})) or {}


@app.delete("/subjects/{subject_id}")
def delete_subject(
    subject_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    subject_oid = to_object_id(subject_id, "subject_id")
    subj = require_doc(db.subjects, subject_oid, "Subject")
    authorize_action(current_user, ["admin", "teacher"], target_college_id=subj["college_id"])
    db.subjects.delete_one({"_id": subject_oid})
    return {"detail": "Subject deleted."}


# --- 2. Invitations, Authentication & User Management ---


@app.post("/invitations", status_code=201)
def create_invitation(
    payload: InviteCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    role = payload.role.strip().lower()
    if role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="Invalid role.")
    allowed_inviters = ["admin"] if role == "admin" else ["admin", "teacher"]
    authorize_action(current_user, allowed_inviters)

    college_oid = current_user["college_id"]
    dept_oid, class_oid = _validate_dept_and_class(
        college_oid, payload.department_id, payload.class_id
    )

    doc = new_invitation_doc(
        email=normalize_email(payload.email),
        role=role,
        college_id=college_oid,
        invited_by=current_user["_id"],
        department_id=dept_oid,
        class_id=class_oid,
    )
    try:
        doc["_id"] = db.invitations.insert_one(doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=409, detail="Pending invitation already exists for this email."
        ) from exc
    return serialize_doc(doc) or {}


@app.get("/invitations")
def list_invitations(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    authorize_action(current_user, ["admin", "teacher"])
    docs = db.invitations.find({"college_id": current_user["college_id"]}).sort(
        "created_at", -1
    )
    return serialize_docs(docs)


@app.delete("/invitations/{invitation_id}")
def revoke_invitation(
    invitation_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    inv_oid = to_object_id(invitation_id, "invitation_id")
    inv = require_doc(db.invitations, inv_oid, "Invitation")
    authorize_action(
        current_user, ["admin", "teacher"], target_college_id=inv["college_id"]
    )
    db.invitations.update_one({"_id": inv_oid}, {"$set": {"status": "revoked"}})
    return {"detail": "Invitation revoked."}


@app.post("/auth/signup", status_code=201)
def signup(payload: SignupRequest) -> dict[str, Any]:
    ok, err = validate_signup_input(payload.email, payload.password, payload.full_name)
    if not ok:
        raise HTTPException(status_code=400, detail=err)

    college_oid = to_object_id(payload.college_id, "college_id")
    require_doc(db.colleges, college_oid, "College")

    dept_oid, class_oid = _validate_dept_and_class(
        college_oid, payload.department_id, payload.class_id  # type: ignore[arg-type]
    )

    email = normalize_email(payload.email)
    requested_role = payload.role.strip().lower()
    if requested_role not in VALID_ROLES:
        raise HTTPException(
            status_code=400, detail="Role must be 'student', 'teacher', or 'admin'."
        )

    pending_invite = db.invitations.find_one(
        {"email": email, "college_id": college_oid, "status": "pending"}
    )
    if pending_invite:
        # Enforce the invited role and inherit department/class if not provided
        if requested_role != pending_invite["role"]:
            raise HTTPException(
                status_code=403, detail="Role does not match your invitation."
            )
        if not dept_oid:
            dept_oid = pending_invite.get("department_id")
        if not class_oid:
            class_oid = pending_invite.get("class_id")

    if requested_role == "admin":
        has_admin = db.users.count_documents({"role": "admin"}) > 0
        invited_as_admin = pending_invite and pending_invite.get("role") == "admin"
        if has_admin and not invited_as_admin:
            raise HTTPException(status_code=403, detail="Admin signup is restricted.")

    user_doc = new_user_doc(
        full_name=payload.full_name,
        email=email,
        password_hash=hash_password(payload.password),
        role=requested_role,
        college_id=college_oid,  # type: ignore[arg-type]
        department_id=dept_oid,
        class_id=class_oid,
    )
    try:
        user_doc["_id"] = db.users.insert_one(user_doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(status_code=409, detail="Email is already registered.") from exc

    if pending_invite:
        db.invitations.update_one(
            {"_id": pending_invite["_id"]}, {"$set": {"status": "accepted"}}
        )

    token, jti, expires_at = create_access_token(user_doc)
    db.sessions.insert_one(new_session_doc(user_doc["_id"], jti, expires_at))
    return {
        "user": serialize_doc(user_doc, exclude_fields={"password_hash"}),
        "access_token": token,
        "token_type": "bearer",
    }


@app.post("/auth/login")
def login(payload: LoginRequest) -> dict[str, Any]:
    user = db.users.find_one({"email": normalize_email(payload.email)})
    if not user or not verify_password(payload.password, user.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.get("is_active", True):
        raise HTTPException(status_code=403, detail="Account is disabled.")

    token, jti, expires_at = create_access_token(user)
    db.sessions.insert_one(new_session_doc(user["_id"], jti, expires_at))
    return {
        "user": serialize_doc(user, exclude_fields={"password_hash"}),
        "access_token": token,
        "token_type": "bearer",
    }


@app.post("/auth/logout")
def logout(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    db.sessions.update_one(
        {"token_id": current_user.get("_current_jti")},
        {"$set": {"is_revoked": True}},
    )
    return {"detail": "Logged out successfully."}


@app.get("/auth/me")
def get_me(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return (
        serialize_doc(current_user, exclude_fields={"password_hash", "_current_jti"})
        or {}
    )


@app.patch("/auth/me")
def update_me(
    payload: ProfileUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db.users.update_one(
        {"_id": current_user["_id"]},
        {"$set": {"full_name": payload.full_name.strip(), "updated_at": now_utc()}},
    )
    updated = db.users.find_one({"_id": current_user["_id"]})
    return serialize_doc(updated, exclude_fields={"password_hash"}) or {}


@app.get("/users")
def list_college_users(
    role: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """List users in the caller's college (for member directory and DM picker)."""
    query: dict[str, Any] = {"college_id": current_user["college_id"]}
    if role:
        query["role"] = role.strip().lower()
    return serialize_docs(
        db.users.find(query).sort("full_name", 1), exclude_fields={"password_hash"}
    )


@app.patch("/users/{user_id}")
def admin_update_user(
    user_id: str,
    payload: AdminUserUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Allow an admin to update a user's role, active status, department, or class."""
    target_oid = to_object_id(user_id, "user_id")
    target = require_doc(db.users, target_oid, "User")
    authorize_action(current_user, ["admin"], target_college_id=target["college_id"])

    updates: dict[str, Any] = {"updated_at": now_utc()}
    if payload.role is not None:
        role = payload.role.strip().lower()
        if role not in VALID_ROLES:
            raise HTTPException(status_code=400, detail="Invalid role.")
        updates["role"] = role
    if payload.is_active is not None:
        updates["is_active"] = payload.is_active
        if not payload.is_active:
            db.sessions.update_many(
                {"user_id": target_oid}, {"$set": {"is_revoked": True}}
            )
    if payload.department_id is not None or payload.class_id is not None:
        next_dept = (
            payload.department_id
            if payload.department_id is not None
            else (str(target["department_id"]) if target.get("department_id") else None)
        )
        next_class = (
            payload.class_id
            if payload.class_id is not None
            else (str(target["class_id"]) if target.get("class_id") else None)
        )
        dept_oid, class_oid = _validate_dept_and_class(
            target["college_id"], next_dept, next_class
        )
        if payload.department_id is not None:
            updates["department_id"] = dept_oid
        if payload.class_id is not None:
            updates["class_id"] = class_oid

    db.users.update_one({"_id": target_oid}, {"$set": updates})
    return (
        serialize_doc(
            db.users.find_one({"_id": target_oid}), exclude_fields={"password_hash"}
        )
        or {}
    )


# --- 3. Discord-Style Servers / Groups, Roles, Members & Channels ---


@app.post("/groups", status_code=201)
def create_group(
    payload: GroupCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    if payload.group_type not in {"group", "class", "subject"}:
        raise HTTPException(
            status_code=400, detail="group_type must be 'group', 'class', or 'subject'."
        )

    college_oid = current_user["college_id"]
    authorize_action(
        current_user, ["admin", "teacher", "student"], target_college_id=college_oid
    )

    class_oid = to_object_id(payload.class_id, "class_id")
    if class_oid:
        cls = require_doc(db.classes, class_oid, "Class")
        if cls["college_id"] != college_oid:
            raise HTTPException(status_code=400, detail="Class belongs to another college.")
    subject_oid = to_object_id(payload.subject_id, "subject_id")
    if subject_oid:
        subj = require_doc(db.subjects, subject_oid, "Subject")
        if subj["college_id"] != college_oid:
            raise HTTPException(status_code=400, detail="Subject belongs to another college.")
        if class_oid and subj["class_id"] != class_oid:
            raise HTTPException(status_code=400, detail="Subject does not belong to this class.")

    requested_oids = [
        oid
        for raw_id in payload.member_ids
        if (oid := to_object_id(raw_id, "member_id")) is not None
    ]
    member_oids: set[ObjectId] = {current_user["_id"]}
    if requested_oids:
        found_users = {
            u["_id"]: u for u in db.users.find({"_id": {"$in": list(set(requested_oids))}})
        }
        for member_oid in requested_oids:
            member_doc = found_users.get(member_oid)
            if not member_doc:
                raise HTTPException(status_code=404, detail="Member not found.")
            if not member_doc.get("is_active", True):
                raise HTTPException(status_code=400, detail="Cannot add an inactive user.")
            if member_doc["college_id"] != college_oid:
                raise HTTPException(
                    status_code=403, detail="Cannot add members from another college."
                )
            member_oids.add(member_oid)

    group_doc = new_group_doc(
        group_type=payload.group_type,
        college_id=college_oid,
        created_by=current_user["_id"],
        name=payload.name,
        class_id=class_oid,
        subject_id=subject_oid,
    )
    group_doc["_id"] = db.groups.insert_one(group_doc).inserted_id

    # Create default Discord role fixtures (Owner, Moderator, Member)
    role_map = _create_default_group_roles(group_doc["_id"])

    member_docs = [
        new_group_member_doc(
            group_doc["_id"],
            uid,
            role="owner" if uid == current_user["_id"] else "member",
            role_ids=[role_map["Owner"] if uid == current_user["_id"] else role_map["Member"]],
        )
        for uid in member_oids
    ]
    db.group_members.insert_many(member_docs)

    default_channel = new_channel_doc(group_doc["_id"], "general", "text")
    default_channel["_id"] = db.channels.insert_one(default_channel).inserted_id

    return {
        "group": serialize_doc(group_doc),
        "default_channel": serialize_doc(default_channel),
        "roles": serialize_docs(db.group_roles.find({"group_id": group_doc["_id"]})),
    }


@app.post("/chats/direct", status_code=201)
def get_or_create_direct_chat(
    payload: DirectChatRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    recipient_oid = to_object_id(payload.recipient_id, "recipient_id")
    recipient = require_doc(db.users, recipient_oid, "Recipient")
    if not recipient.get("is_active", True):
        raise HTTPException(status_code=400, detail="Recipient account is inactive.")
    if recipient["_id"] == current_user["_id"]:
        raise HTTPException(
            status_code=400, detail="Cannot start a direct chat with yourself."
        )

    authorize_action(
        current_user,
        ["admin", "teacher", "student"],
        target_college_id=recipient["college_id"],
    )

    pair = sorted([str(current_user["_id"]), str(recipient["_id"])])
    direct_key = f"{pair[0]}:{pair[1]}"

    existing_group = db.groups.find_one({"direct_key": direct_key})
    if existing_group:
        channel = db.channels.find_one({"group_id": existing_group["_id"]})
        return {
            "group": serialize_doc(existing_group),
            "channel": serialize_doc(channel),
        }

    group_doc = new_group_doc(
        group_type="direct",
        college_id=current_user["college_id"],
        created_by=current_user["_id"],
        name=recipient["full_name"],
        direct_key=direct_key,
    )
    group_doc["_id"] = db.groups.insert_one(group_doc).inserted_id
    db.group_members.insert_many(
        [
            new_group_member_doc(group_doc["_id"], current_user["_id"], "owner"),
            new_group_member_doc(group_doc["_id"], recipient["_id"], "member"),
        ]
    )
    channel_doc = new_channel_doc(group_doc["_id"], "direct", "text")
    channel_doc["_id"] = db.channels.insert_one(channel_doc).inserted_id

    return {
        "group": serialize_doc(group_doc),
        "channel": serialize_doc(channel_doc),
    }


@app.get("/groups")
def list_my_groups(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    memberships = db.group_members.find({"user_id": current_user["_id"]})
    group_ids = [m["group_id"] for m in memberships]
    if not group_ids:
        return []
    groups = list(db.groups.find({"_id": {"$in": group_ids}}).sort("updated_at", -1))
    direct_ids = [g["_id"] for g in groups if g.get("type") == "direct"]
    other_name_by_group: dict[ObjectId, str] = {}
    if direct_ids:
        # Resolve the other participant's name so each user sees the partner's name
        other_members = list(
            db.group_members.find(
                {"group_id": {"$in": direct_ids}, "user_id": {"$ne": current_user["_id"]}}
            )
        )
        other_uids = [m["user_id"] for m in other_members]
        users_by_id = {
            u["_id"]: u.get("full_name", "Direct Chat")
            for u in db.users.find({"_id": {"$in": other_uids}}, {"full_name": 1})
        }
        for m in other_members:
            if m["user_id"] in users_by_id:
                other_name_by_group[m["group_id"]] = users_by_id[m["user_id"]]

    result = serialize_docs(groups)
    for item, raw in zip(result, groups):
        if raw.get("type") == "direct" and raw["_id"] in other_name_by_group:
            item["name"] = other_name_by_group[raw["_id"]]
    return result


@app.get("/groups/{group_id}")
def get_group_detail(
    group_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    item = serialize_doc(group) or {}
    if group.get("type") == "direct":
        other = db.group_members.find_one(
            {"group_id": group["_id"], "user_id": {"$ne": current_user["_id"]}}
        )
        if other:
            partner = db.users.find_one({"_id": other["user_id"]}, {"full_name": 1})
            if partner:
                item["name"] = partner.get("full_name", item.get("name"))
    channels = serialize_docs(
        db.channels.find({"group_id": group["_id"]}).sort("created_at", 1)
    )
    member_count = db.group_members.count_documents({"group_id": group["_id"]})
    return {
        "group": item,
        "channels": channels,
        "member_count": member_count,
        "my_permissions": get_member_permissions(group["_id"], current_user),
    }


@app.patch("/groups/{group_id}")
def update_group(
    group_id: str,
    payload: GroupUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    if group.get("type") == "direct":
        raise HTTPException(status_code=400, detail="Cannot rename a direct chat.")
    require_group_permission(group["_id"], current_user, "manage_channels")
    db.groups.update_one(
        {"_id": group["_id"]},
        {"$set": {"name": payload.name.strip(), "updated_at": now_utc()}},
    )
    return serialize_doc(db.groups.find_one({"_id": group["_id"]})) or {}


@app.delete("/groups/{group_id}")
def delete_group(
    group_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    group = _require_group_access(group_id, current_user)
    member = db.group_members.find_one(
        {"group_id": group["_id"], "user_id": current_user["_id"]}
    )
    is_owner = member is not None and member.get("role") == "owner"
    if current_user["role"] != "admin" and not is_owner:
        raise HTTPException(
            status_code=403, detail="Only group owner or admin can delete this group."
        )
    _delete_group_cascade(group["_id"])
    return {"detail": "Group deleted."}


# --- Group Discord Roles CRUD ---


@app.get("/groups/{group_id}/roles")
def list_group_roles(
    group_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    group = _require_group_access(group_id, current_user)
    return serialize_docs(db.group_roles.find({"group_id": group["_id"]}).sort("created_at", 1))


@app.post("/groups/{group_id}/roles", status_code=201)
def create_group_role(
    group_id: str,
    payload: GroupRoleCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    require_group_permission(group["_id"], current_user, "manage_roles")

    perms = {
        key: bool(payload.permissions.get(key, False))
        for key in ALL_GROUP_PERMISSIONS
    }
    role_doc = new_group_role_doc(
        group_id=group["_id"],
        name=payload.name,
        permissions=perms,
        color=payload.color,
    )
    try:
        role_doc["_id"] = db.group_roles.insert_one(role_doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=409, detail="Role with this name already exists in the group."
        ) from exc
    return serialize_doc(role_doc) or {}


@app.patch("/groups/{group_id}/roles/{role_id}")
def update_group_role(
    group_id: str,
    role_id: str,
    payload: GroupRoleUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    require_group_permission(group["_id"], current_user, "manage_roles")

    role_oid = to_object_id(role_id, "role_id")
    role_doc = require_doc(db.group_roles, role_oid, "GroupRole")
    if role_doc["group_id"] != group["_id"]:
        raise HTTPException(status_code=400, detail="Role does not belong to this group.")

    updates: dict[str, Any] = {}
    if payload.name is not None:
        if role_doc["name"] in {"Owner", "Member"}:
            raise HTTPException(
                status_code=400, detail="Cannot rename built-in Owner or Member role."
            )
        updates["name"] = payload.name.strip()
    if payload.color is not None:
        updates["color"] = payload.color.strip()
    if payload.permissions is not None:
        merged = dict(role_doc.get("permissions", {}))
        for key in ALL_GROUP_PERMISSIONS:
            if key in payload.permissions:
                merged[key] = bool(payload.permissions[key])
        updates["permissions"] = merged

    if updates:
        try:
            db.group_roles.update_one({"_id": role_oid}, {"$set": updates})
        except DuplicateKeyError as exc:
            raise HTTPException(status_code=409, detail="Role name already exists.") from exc
    return serialize_doc(db.group_roles.find_one({"_id": role_oid})) or {}


@app.delete("/groups/{group_id}/roles/{role_id}")
def delete_group_role(
    group_id: str,
    role_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    group = _require_group_access(group_id, current_user)
    require_group_permission(group["_id"], current_user, "manage_roles")

    role_oid = to_object_id(role_id, "role_id")
    role_doc = require_doc(db.group_roles, role_oid, "GroupRole")
    if role_doc["group_id"] != group["_id"]:
        raise HTTPException(status_code=400, detail="Role does not belong to this group.")
    if role_doc["name"] in {"Owner", "Member"}:
        raise HTTPException(
            status_code=400, detail="Built-in Owner and Member roles cannot be deleted."
        )

    db.group_members.update_many(
        {"group_id": group["_id"]}, {"$pull": {"role_ids": role_oid}}
    )
    db.group_roles.delete_one({"_id": role_oid})
    return {"detail": "Role deleted."}


# --- Group Members Management ---


@app.get("/groups/{group_id}/members")
def list_group_members(
    group_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    group = _require_group_access(group_id, current_user)
    members = list(db.group_members.find({"group_id": group["_id"]}))
    user_ids = [m["user_id"] for m in members]
    users_by_id = {
        u["_id"]: u
        for u in db.users.find({"_id": {"$in": user_ids}}, {"password_hash": 0})
    }
    roles_by_id = {
        r["_id"]: r for r in db.group_roles.find({"group_id": group["_id"]})
    }

    output = []
    for member in members:
        item = serialize_doc(member) or {}
        item["user"] = serialize_doc(users_by_id.get(member["user_id"]))
        item["assigned_roles"] = [
            serialize_doc(roles_by_id[rid])
            for rid in member.get("role_ids", [])
            if rid in roles_by_id
        ]
        output.append(item)
    return output


@app.post("/groups/{group_id}/members", status_code=201)
def add_group_members(
    group_id: str,
    payload: AddGroupMembersRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    if group.get("type") == "direct":
        raise HTTPException(status_code=400, detail="Cannot add members to a direct chat.")
    require_group_permission(group["_id"], current_user, "manage_members")

    default_role = db.group_roles.find_one({"group_id": group["_id"], "is_default": True})
    default_role_ids = [default_role["_id"]] if default_role else []

    candidate_oids = list(
        {
            uid
            for raw_id in payload.member_ids
            if (uid := to_object_id(raw_id, "member_id")) is not None
        }
    )
    if not candidate_oids:
        return {"added": 0}

    users_by_id = {u["_id"]: u for u in db.users.find({"_id": {"$in": candidate_oids}})}
    existing_uids = {
        m["user_id"]
        for m in db.group_members.find(
            {"group_id": group["_id"], "user_id": {"$in": candidate_oids}},
            {"user_id": 1},
        )
    }

    to_insert: list[dict[str, Any]] = []
    for uid in candidate_oids:
        user_doc = users_by_id.get(uid)
        if not user_doc:
            raise HTTPException(status_code=404, detail="User not found.")
        if not user_doc.get("is_active", True):
            raise HTTPException(status_code=400, detail="Cannot add an inactive user.")
        if user_doc["college_id"] != group["college_id"]:
            raise HTTPException(
                status_code=403, detail="Cannot add members from another college."
            )
        if uid not in existing_uids:
            to_insert.append(
                new_group_member_doc(
                    group["_id"], uid, role="member", role_ids=default_role_ids
                )
            )

    if to_insert:
        db.group_members.insert_many(to_insert)
    return {"added": len(to_insert)}


@app.patch("/groups/{group_id}/members/{user_id}/roles")
def assign_member_roles(
    group_id: str,
    user_id: str,
    payload: AssignMemberRolesRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    if group.get("type") == "direct":
        raise HTTPException(status_code=400, detail="Direct chats do not use roles.")
    require_group_permission(group["_id"], current_user, "manage_roles")

    target_uid = to_object_id(user_id, "user_id")
    member = db.group_members.find_one({"group_id": group["_id"], "user_id": target_uid})
    if not member:
        raise HTTPException(status_code=404, detail="User is not a member of this group.")

    role_oids = [
        oid
        for raw_id in payload.role_ids
        if (oid := to_object_id(raw_id, "role_id")) is not None
    ]
    valid_roles = list(
        db.group_roles.find({"_id": {"$in": role_oids}, "group_id": group["_id"]})
    )
    if len(valid_roles) != len(set(role_oids)):
        raise HTTPException(
            status_code=400, detail="One or more role_ids do not belong to this group."
        )

    role_names = {r["name"] for r in valid_roles}
    tier = "owner" if "Owner" in role_names else ("moderator" if "Moderator" in role_names else "member")
    if member.get("role") == "owner" and tier != "owner":
        owner_count = db.group_members.count_documents(
            {"group_id": group["_id"], "role": "owner"}
        )
        if owner_count <= 1:
            raise HTTPException(
                status_code=400,
                detail="Cannot remove Owner role from the last owner.",
            )
    db.group_members.update_one(
        {"_id": member["_id"]},
        {"$set": {"role_ids": list(set(role_oids)), "role": tier}},
    )
    return serialize_doc(db.group_members.find_one({"_id": member["_id"]})) or {}


@app.delete("/groups/{group_id}/members/{user_id}")
def remove_group_member(
    group_id: str,
    user_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    group = _require_group_access(group_id, current_user)
    target_uid = to_object_id(user_id, "user_id")
    if target_uid != current_user["_id"]:
        require_group_permission(group["_id"], current_user, "manage_members")

    member = db.group_members.find_one({"group_id": group["_id"], "user_id": target_uid})
    if not member:
        raise HTTPException(status_code=404, detail="Member not found in group.")

    if member.get("role") == "owner":
        owner_count = db.group_members.count_documents(
            {"group_id": group["_id"], "role": "owner"}
        )
        if owner_count <= 1:
            raise HTTPException(
                status_code=400,
                detail="Cannot remove the last owner. Delete the group or assign another owner.",
            )

    db.group_members.delete_one({"_id": member["_id"]})
    return {"detail": "Member removed from group."}


# --- Channels CRUD ---


@app.post("/groups/{group_id}/channels", status_code=201)
def create_channel(
    group_id: str,
    payload: ChannelCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    group = _require_group_access(group_id, current_user)
    if group.get("type") == "direct":
        raise HTTPException(status_code=400, detail="Cannot add channels to a direct chat.")
    require_group_permission(group["_id"], current_user, "manage_channels")

    if payload.channel_type not in {"text", "announcements", "resources"}:
        raise HTTPException(
            status_code=400,
            detail="channel_type must be 'text', 'announcements', or 'resources'.",
        )

    readonly = (
        payload.is_readonly
        if payload.is_readonly is not None
        else payload.channel_type == "announcements"
    )
    channel_doc = new_channel_doc(
        group["_id"], payload.name, payload.channel_type, is_readonly=readonly
    )
    try:
        channel_doc["_id"] = db.channels.insert_one(channel_doc).inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=409, detail="Channel name already exists in this group."
        ) from exc
    return serialize_doc(channel_doc) or {}


@app.get("/groups/{group_id}/channels")
def list_group_channels(
    group_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    group = _require_group_access(group_id, current_user)
    return serialize_docs(db.channels.find({"group_id": group["_id"]}).sort("created_at", 1))


@app.patch("/channels/{channel_id}")
def update_channel(
    channel_id: str,
    payload: ChannelUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    channel, group = _require_channel_access(channel_id, current_user)
    require_group_permission(group["_id"], current_user, "manage_channels")

    updates: dict[str, Any] = {}
    if payload.name is not None:
        updates["name"] = payload.name.strip().lower()
    if payload.is_readonly is not None:
        updates["is_readonly"] = payload.is_readonly
    if updates:
        try:
            db.channels.update_one({"_id": channel["_id"]}, {"$set": updates})
        except DuplicateKeyError as exc:
            raise HTTPException(status_code=409, detail="Channel name already exists.") from exc
    return serialize_doc(db.channels.find_one({"_id": channel["_id"]})) or {}


@app.delete("/channels/{channel_id}")
def delete_channel(
    channel_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    channel, group = _require_channel_access(channel_id, current_user)
    require_group_permission(group["_id"], current_user, "manage_channels")
    if db.channels.count_documents({"group_id": group["_id"]}) <= 1:
        raise HTTPException(
            status_code=400, detail="Cannot delete the last channel in a group."
        )
    _delete_channel_cascade(channel["_id"])
    return {"detail": "Channel deleted."}


# --- Messages (Create, Read/Search, Edit, Delete, Pin, Reactions) & WebSocket ---


@app.post("/messages", status_code=201)
async def send_message(
    payload: MessageCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    channel, group = _require_channel_access(payload.channel_id, current_user)
    if channel.get("is_readonly"):
        require_group_permission(group["_id"], current_user, "post_in_readonly")

    reply_oid = to_object_id(payload.reply_to_id, "reply_to_id")
    if reply_oid:
        parent_msg = require_doc(db.messages, reply_oid, "Parent message")
        if parent_msg["channel_id"] != channel["_id"]:
            raise HTTPException(
                status_code=400, detail="Replied message must belong to the same channel."
            )

    attachment_oids: list[ObjectId] = []
    for raw_fid in payload.attachment_ids:
        f_oid = to_object_id(raw_fid, "attachment_id")
        if f_oid:
            file_doc = require_doc(db.files, f_oid, "Attachment file")
            if file_doc["college_id"] != group["college_id"]:
                raise HTTPException(status_code=403, detail="File belongs to another college.")
            if file_doc.get("channel_id") and file_doc["channel_id"] != channel["_id"]:
                raise HTTPException(
                    status_code=400, detail="File belongs to a different channel."
                )
            attachment_oids.append(f_oid)

    event = _persist_and_notify_message(
        channel=channel,
        sender_id=current_user["_id"],
        content=payload.content,
        reply_to_id=reply_oid,
        attachment_ids=attachment_oids,
    )
    event["reactions"] = []
    await rooms.broadcast(str(channel["_id"]), event)
    return event


@app.get("/channels/{channel_id}/messages")
def get_channel_messages(
    channel_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    before: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    channel, _ = _require_channel_access(channel_id, current_user)
    query: dict[str, Any] = {"channel_id": channel["_id"], "is_deleted": {"$ne": True}}
    if before:
        before_oid = to_object_id(before, "before")
        if before_oid:
            query["_id"] = {"$lt": before_oid}
    if q and q.strip():
        query["content"] = {"$regex": re.escape(q.strip()), "$options": "i"}

    docs = list(db.messages.find(query).sort("created_at", -1).limit(limit))
    docs.reverse()
    return _attach_reactions(_attach_senders(serialize_docs(docs)))


@app.get("/channels/{channel_id}/pins")
def list_pinned_messages(
    channel_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    channel, _ = _require_channel_access(channel_id, current_user)
    docs = db.messages.find(
        {"channel_id": channel["_id"], "is_pinned": True, "is_deleted": {"$ne": True}}
    ).sort("created_at", -1)
    return _attach_reactions(_attach_senders(serialize_docs(docs)))


@app.patch("/messages/{message_id}")
async def edit_message(
    message_id: str,
    payload: MessageUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    msg_oid = to_object_id(message_id, "message_id")
    msg = require_doc(db.messages, msg_oid, "Message")
    channel, _ = _require_channel_access(str(msg["channel_id"]), current_user)

    if msg.get("is_deleted"):
        raise HTTPException(status_code=400, detail="Cannot edit a deleted message.")
    if msg["sender_id"] != current_user["_id"]:
        raise HTTPException(status_code=403, detail="You can only edit your own messages.")

    cleaned = payload.content.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Message content cannot be empty.")

    db.messages.update_one(
        {"_id": msg_oid},
        {"$set": {"content": cleaned, "is_edited": True, "edited_at": now_utc()}},
    )
    # Keep group last_message preview in sync if this was the latest message
    db.groups.update_one(
        {"_id": channel["group_id"], "last_message.message_id": msg_oid},
        {"$set": {"last_message.preview_text": cleaned[:120]}},
    )
    updated = serialize_doc(db.messages.find_one({"_id": msg_oid})) or {}
    updated["event"] = "message_updated"
    await rooms.broadcast(str(channel["_id"]), updated)
    return updated


@app.delete("/messages/{message_id}")
async def delete_message(
    message_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    msg_oid = to_object_id(message_id, "message_id")
    msg = require_doc(db.messages, msg_oid, "Message")
    channel, group = _require_channel_access(str(msg["channel_id"]), current_user)

    if msg.get("is_deleted"):
        raise HTTPException(status_code=400, detail="Message is already deleted.")
    if msg["sender_id"] != current_user["_id"]:
        require_group_permission(group["_id"], current_user, "delete_messages")

    db.messages.update_one(
        {"_id": msg_oid},
        {
            "$set": {
                "is_deleted": True,
                "deleted_at": now_utc(),
                "content": "[Message deleted]",
                "is_pinned": False,
            }
        },
    )
    db.groups.update_one(
        {"_id": channel["group_id"], "last_message.message_id": msg_oid},
        {"$set": {"last_message.preview_text": "[Message deleted]"}},
    )
    event = {
        "event": "message_deleted",
        "message_id": str(msg_oid),
        "channel_id": str(channel["_id"]),
    }
    await rooms.broadcast(str(channel["_id"]), event)
    return event


@app.post("/messages/{message_id}/pin")
async def toggle_pin_message(
    message_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    msg_oid = to_object_id(message_id, "message_id")
    msg = require_doc(db.messages, msg_oid, "Message")
    if msg.get("is_deleted"):
        raise HTTPException(status_code=400, detail="Cannot pin a deleted message.")
    channel, group = _require_channel_access(str(msg["channel_id"]), current_user)
    require_group_permission(group["_id"], current_user, "pin_messages")

    new_pinned = not bool(msg.get("is_pinned", False))
    db.messages.update_one({"_id": msg_oid}, {"$set": {"is_pinned": new_pinned}})
    event = {
        "event": "message_pinned",
        "message_id": str(msg_oid),
        "channel_id": str(channel["_id"]),
        "is_pinned": new_pinned,
    }
    await rooms.broadcast(str(channel["_id"]), event)
    return event


@app.post("/messages/{message_id}/reactions")
async def toggle_reaction(
    message_id: str,
    payload: ReactionRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    msg_oid = to_object_id(message_id, "message_id")
    msg = require_doc(db.messages, msg_oid, "Message")
    if msg.get("is_deleted"):
        raise HTTPException(status_code=400, detail="Cannot react to a deleted message.")
    channel, _ = _require_channel_access(str(msg["channel_id"]), current_user)

    emoji = payload.emoji.strip()
    if not emoji:
        raise HTTPException(status_code=400, detail="Emoji cannot be empty.")

    existing = db.message_reactions.find_one(
        {"message_id": msg_oid, "user_id": current_user["_id"], "emoji": emoji}
    )
    if existing:
        db.message_reactions.delete_one({"_id": existing["_id"]})
        action = "removed"
    else:
        try:
            db.message_reactions.insert_one(
                new_message_reaction_doc(msg_oid, channel["_id"], current_user["_id"], emoji)
            )
            action = "added"
        except DuplicateKeyError:
            action = "added"

    event = {
        "event": "reaction_updated",
        "action": action,
        "message_id": str(msg_oid),
        "channel_id": str(channel["_id"]),
        "user_id": str(current_user["_id"]),
        "emoji": emoji,
    }
    await rooms.broadcast(str(channel["_id"]), event)
    return event


@app.websocket("/ws/channels/{channel_id}")
async def websocket_channel(
    websocket: WebSocket, channel_id: str, token: str = ""
) -> None:
    try:
        user, _ = verify_token_and_session(token)
        _require_channel_access(channel_id, user)
    except HTTPException:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    conn_id = f"{user['_id']}:{id(websocket)}"
    rooms.connect(channel_id, conn_id, websocket)
    try:
        while True:
            raw_text = await websocket.receive_text()
            # Re-check channel and membership on each message so permission changes take effect live
            try:
                fresh_channel, fresh_group = _require_channel_access(channel_id, user)
            except HTTPException as exc:
                await websocket.send_json({"event": "error", "detail": exc.detail})
                break

            if fresh_channel.get("is_readonly"):
                perms = get_member_permissions(fresh_group["_id"], user)
                if not perms.get("post_in_readonly", False):
                    await websocket.send_json(
                        {"event": "error", "detail": "This channel is read-only."}
                    )
                    continue

            reply_oid: Optional[ObjectId] = None
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    content = str(parsed.get("content", "")).strip()
                    if parsed.get("reply_to_id"):
                        reply_oid = to_object_id(str(parsed["reply_to_id"]), "reply_to_id")
                else:
                    content = str(parsed).strip()
            except (ValueError, HTTPException):
                content = raw_text.strip()

            if content:
                event = _persist_and_notify_message(
                    fresh_channel, user["_id"], content, reply_to_id=reply_oid
                )
                event["reactions"] = []
                await rooms.broadcast(channel_id, event)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        rooms.disconnect(channel_id, conn_id)


# --- 4. File Management (PDF, DOCX, PPTX Upload, List, Download & Delete) ---


@app.post("/files/upload", status_code=201)
async def upload_file(
    file: UploadFile = File(...),
    channel_id: Optional[str] = Form(default=None),
    subject_id: Optional[str] = Form(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    college_oid = current_user["college_id"]
    channel_oid: Optional[ObjectId] = None
    if channel_id:
        channel, group = _require_channel_access(channel_id, current_user)
        if channel.get("is_readonly"):
            require_group_permission(group["_id"], current_user, "post_in_readonly")
        channel_oid = channel["_id"]
    else:
        authorize_action(
            current_user, ["admin", "teacher", "student"], target_college_id=college_oid
        )

    subject_oid = to_object_id(subject_id, "subject_id")
    if subject_oid:
        subject = require_doc(db.subjects, subject_oid, "Subject")
        if subject["college_id"] != college_oid:
            raise HTTPException(
                status_code=403, detail="Subject does not belong to your college."
            )

    # Read in chunks up to 25 MB + 1 byte so huge uploads do not fill memory
    chunks: list[bytes] = []
    total_bytes = 0
    while chunk := await file.read(1024 * 1024):
        total_bytes += len(chunk)
        if total_bytes > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=400, detail="File size must be between 1 byte and 25 MB."
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    valid, ext, err = validate_upload(
        file.filename or "", file.content_type or "", len(data)
    )
    if not valid or not ext:
        raise HTTPException(status_code=400, detail=err)

    stored_name, storage_key = save_upload_to_disk(
        college_oid, file.filename or "file", data
    )
    doc = new_file_doc(
        filename=stored_name,
        original_name=file.filename or stored_name,
        file_type=ext,
        mime_type=file.content_type or "application/octet-stream",
        size_bytes=len(data),
        storage_key=storage_key,
        uploaded_by=current_user["_id"],
        college_id=college_oid,
        channel_id=channel_oid,
        subject_id=subject_oid,
    )
    doc["_id"] = db.files.insert_one(doc).inserted_id
    return serialize_doc(doc) or {}


@app.get("/files")
def list_files(
    channel_id: Optional[str] = Query(default=None),
    subject_id: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"college_id": current_user["college_id"]}
    if channel_id:
        channel, _ = _require_channel_access(channel_id, current_user)
        query["channel_id"] = channel["_id"]
    elif current_user["role"] != "admin":
        group_ids = [
            m["group_id"]
            for m in db.group_members.find({"user_id": current_user["_id"]}, {"group_id": 1})
        ]
        channel_ids = [
            c["_id"]
            for c in db.channels.find({"group_id": {"$in": group_ids}}, {"_id": 1})
        ]
        query["$or"] = [{"channel_id": None}, {"channel_id": {"$in": channel_ids}}]
    if subject_id:
        query["subject_id"] = to_object_id(subject_id, "subject_id")
    return serialize_docs(db.files.find(query).sort("created_at", -1))


@app.get("/files/{file_id}/download")
def download_file(
    file_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    file_oid = to_object_id(file_id, "file_id")
    file_doc = require_doc(db.files, file_oid, "File")

    if file_doc.get("channel_id"):
        _require_channel_access(str(file_doc["channel_id"]), current_user)
    else:
        authorize_action(
            current_user,
            ["admin", "teacher", "student"],
            target_college_id=file_doc["college_id"],
        )

    disk_path = resolve_upload_path(file_doc["storage_key"])
    if not disk_path:
        raise HTTPException(status_code=404, detail="Stored file missing from disk.")

    return FileResponse(
        path=disk_path,
        media_type=file_doc.get("mime_type", "application/octet-stream"),
        filename=file_doc.get("original_name", file_doc["filename"]),
    )


@app.delete("/files/{file_id}")
def delete_file(
    file_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    file_oid = to_object_id(file_id, "file_id")
    file_doc = require_doc(db.files, file_oid, "File")

    if file_doc.get("channel_id"):
        _, group = _require_channel_access(str(file_doc["channel_id"]), current_user)
        if file_doc["uploaded_by"] != current_user["_id"]:
            require_group_permission(group["_id"], current_user, "delete_messages")
    else:
        authorize_action(
            current_user,
            ["admin", "teacher", "student"],
            target_college_id=file_doc["college_id"],
        )
        if file_doc["uploaded_by"] != current_user["_id"] and current_user["role"] != "admin":
            raise HTTPException(status_code=403, detail="Only uploader or admin can delete.")

    delete_upload_from_disk(file_doc["storage_key"])
    db.files.delete_one({"_id": file_oid})
    return {"detail": "File deleted."}


# --- 5. Announcements & Notifications ---


@app.post("/announcements", status_code=201)
def create_announcement(
    payload: AnnouncementCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    college_oid = current_user["college_id"]
    authorize_action(current_user, ["admin", "teacher"], target_college_id=college_oid)

    dept_oid, class_oid = _validate_dept_and_class(
        college_oid, payload.department_id, payload.class_id
    )

    doc = new_announcement_doc(
        title=payload.title,
        body=payload.body,
        author_id=current_user["_id"],
        college_id=college_oid,
        department_id=dept_oid,
        class_id=class_oid,
    )
    doc["_id"] = db.announcements.insert_one(doc).inserted_id

    user_filter: dict[str, Any] = {"college_id": college_oid, "is_active": True}
    if dept_oid:
        user_filter["department_id"] = dept_oid
    if class_oid:
        user_filter["class_id"] = class_oid
    recipient_ids = [
        u["_id"]
        for u in db.users.find(user_filter, {"_id": 1})
        if u["_id"] != current_user["_id"]
    ]
    create_notifications_for_users(
        db=db,
        user_ids=recipient_ids,
        notif_type="announcement",
        title=payload.title.strip(),
        body=payload.body.strip()[:120],
        ref_type="announcement",
        ref_id=doc["_id"],
    )
    return serialize_doc(doc) or {}


@app.get("/announcements")
def list_announcements(
    department_id: Optional[str] = Query(default=None),
    class_id: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"college_id": current_user["college_id"]}
    if department_id:
        query["department_id"] = to_object_id(department_id, "department_id")
    if class_id:
        query["class_id"] = to_object_id(class_id, "class_id")
    docs = db.announcements.find(query).sort("created_at", -1)
    return serialize_docs(docs)


@app.patch("/announcements/{announcement_id}")
def update_announcement(
    announcement_id: str,
    payload: AnnouncementUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    ann_oid = to_object_id(announcement_id, "announcement_id")
    ann = require_doc(db.announcements, ann_oid, "Announcement")
    authorize_action(
        current_user, ["admin", "teacher"], target_college_id=ann["college_id"]
    )
    if ann["author_id"] != current_user["_id"] and current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only author or admin can edit.")
    updates: dict[str, Any] = {}
    if payload.title is not None:
        updates["title"] = payload.title.strip()
    if payload.body is not None:
        updates["body"] = payload.body.strip()
    if updates:
        db.announcements.update_one({"_id": ann_oid}, {"$set": updates})
    return serialize_doc(db.announcements.find_one({"_id": ann_oid})) or {}


@app.delete("/announcements/{announcement_id}")
def delete_announcement(
    announcement_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    ann_oid = to_object_id(announcement_id, "announcement_id")
    ann = require_doc(db.announcements, ann_oid, "Announcement")
    authorize_action(
        current_user, ["admin", "teacher"], target_college_id=ann["college_id"]
    )
    if ann["author_id"] != current_user["_id"] and current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only author or admin can delete.")
    db.announcements.delete_one({"_id": ann_oid})
    return {"detail": "Announcement deleted."}


@app.get("/notifications")
def list_notifications(
    unread_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"user_id": current_user["_id"]}
    if unread_only:
        query["is_read"] = False
    return serialize_docs(db.notifications.find(query).sort("created_at", -1).limit(limit))


@app.get("/notifications/unread-count")
def get_unread_count(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, int]:
    return {"unread_count": unread_notification_count(db, current_user["_id"])}


@app.post("/notifications/mark-read")
def mark_read(
    payload: Optional[MarkReadRequest] = Body(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, int]:
    notif_oids = (
        [
            oid
            for raw in payload.notification_ids
            if (oid := to_object_id(raw, "notification_id")) is not None
        ]
        if payload and payload.notification_ids
        else None
    )
    return {"marked_read": mark_notifications_read(db, current_user["_id"], notif_oids)}


# --- 6. LLM Integration ---


@app.post("/channels/{channel_id}/ask-ai")
async def ask_channel_ai(
    channel_id: str,
    payload: AskAIRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    channel, group = _require_channel_access(channel_id, current_user)
    if payload.save_to_channel and channel.get("is_readonly"):
        require_group_permission(group["_id"], current_user, "post_in_readonly")

    recent_msgs = list(
        db.messages.find({"channel_id": channel["_id"], "is_deleted": {"$ne": True}})
        .sort("created_at", -1)
        .limit(15)
    )
    recent_msgs.reverse()

    sender_ids = list({m["sender_id"] for m in recent_msgs})
    users_by_id = {
        u["_id"]: u.get("full_name", "User")
        for u in db.users.find({"_id": {"$in": sender_ids}}, {"full_name": 1})
    }
    enriched_msgs = [
        {
            "sender_name": users_by_id.get(m["sender_id"], "User"),
            "content": m.get("content", ""),
        }
        for m in recent_msgs
    ]

    channel_files = list(
        db.files.find({"channel_id": channel["_id"]}).sort("created_at", -1).limit(10)
    )
    answer, provider_mode = call_llm(payload.question, enriched_msgs, channel_files)

    saved_message = None
    if payload.save_to_channel:
        saved_message = _persist_and_notify_message(
            channel=channel,
            sender_id=current_user["_id"],
            content=answer,
            llm_generated=True,
        )
        saved_message["reactions"] = []
        await rooms.broadcast(str(channel["_id"]), saved_message)

    return {
        "answer": answer,
        "provider": provider_mode,
        "saved_message": saved_message,
    }


# --- 7. Baseline Endpoints (#5 Messages through #10 AI, reusing existing logic) ---


class ConversationCreateRequest(BaseModel):
    type: str = "direct"  # "direct" | "group"
    recipient_id: Optional[str] = None
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    member_ids: list[str] = Field(default_factory=list)


class ConversationMessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)
    reply_to_id: Optional[str] = None


class RoomCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    room_type: str = "study"  # "study" | "lecture" | "group"
    channel_id: Optional[str] = None


class AssistantTopicRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=1000)
    extra: str = Field(default="", max_length=2000)


class AssistantSummarizeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=8000)


@app.get("/conversations")
def list_conversations(
    limit: int = Query(default=30, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return list_my_groups(current_user)[skip : skip + limit]


@app.post("/conversations", status_code=201)
def create_conversation(
    payload: ConversationCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    conv_type = payload.type.strip().lower()
    if conv_type == "direct":
        if not payload.recipient_id:
            raise HTTPException(status_code=422, detail="recipient_id is required.")
        return get_or_create_direct_chat(
            DirectChatRequest(recipient_id=payload.recipient_id), current_user
        )["group"]
    if conv_type == "group":
        if not payload.name:
            raise HTTPException(status_code=422, detail="name is required.")
        return create_group(
            GroupCreateRequest(
                name=payload.name, group_type="group", member_ids=payload.member_ids
            ),
            current_user,
        )["group"]
    raise HTTPException(status_code=422, detail="type must be 'direct' or 'group'.")


def _primary_channel_id(conversation_id: str, user: dict[str, Any]) -> str:
    group = _require_group_access(conversation_id, user)
    channel = db.channels.find_one({"group_id": group["_id"]})
    if not channel:
        raise HTTPException(status_code=404, detail="Conversation channel not found.")
    return str(channel["_id"])


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    before: Optional[str] = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    ch_id = _primary_channel_id(conversation_id, current_user)
    return get_channel_messages(ch_id, limit=limit, before=before, q=None, current_user=current_user)


@app.post("/conversations/{conversation_id}/messages", status_code=201)
async def post_conversation_message(
    conversation_id: str,
    payload: ConversationMessageRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    ch_id = _primary_channel_id(conversation_id, current_user)
    return await send_message(
        MessageCreateRequest(
            channel_id=ch_id, content=payload.content, reply_to_id=payload.reply_to_id
        ),
        current_user,
    )


@app.post("/files", status_code=201)
async def create_file_endpoint(
    file: UploadFile = File(...),
    channel_id: Optional[str] = Form(default=None),
    subject_id: Optional[str] = Form(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    return await upload_file(file=file, channel_id=channel_id, subject_id=subject_id, current_user=current_user)


@app.get("/files/{file_id}")
def get_file_endpoint(
    file_id: str,
    download: bool = Query(default=False),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> Any:
    if download:
        return download_file(file_id=file_id, current_user=current_user)
    file_oid = to_object_id(file_id, "file_id")
    file_doc = require_doc(db.files, file_oid, "File")
    if file_doc.get("channel_id"):
        _require_channel_access(str(file_doc["channel_id"]), current_user)
    else:
        authorize_action(
            current_user, ["admin", "teacher", "student"], target_college_id=file_doc["college_id"]
        )
    return serialize_doc(file_doc) or {}


@app.patch("/notifications/{notification_id}/read")
def mark_single_notification_read(
    notification_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    notif_oid = to_object_id(notification_id, "notification_id")
    notif = require_doc(db.notifications, notif_oid, "Notification")
    if notif["user_id"] != current_user["_id"]:
        raise HTTPException(status_code=403, detail="Access denied.")
    mark_notifications_read(db, current_user["_id"], [notif_oid])  # type: ignore[list-item]
    return serialize_doc(db.notifications.find_one({"_id": notif_oid})) or {}


@app.get("/rooms")
def list_rooms(
    limit: int = Query(default=30, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    docs = (
        db.rooms.find({"college_id": current_user["college_id"], "is_active": True})
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )
    return serialize_docs(docs)


@app.post("/rooms", status_code=201)
def create_room(
    payload: RoomCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    room_type = payload.room_type.strip().lower()
    if room_type not in {"study", "lecture", "group"}:
        raise HTTPException(status_code=422, detail="room_type must be 'study', 'lecture', or 'group'.")
    channel_oid = to_object_id(payload.channel_id, "channel_id")
    if channel_oid:
        _require_channel_access(str(channel_oid), current_user)
    room_doc = new_room_doc(
        name=payload.name,
        college_id=current_user["college_id"],
        created_by=current_user["_id"],
        channel_id=channel_oid,
        room_type=room_type,
    )
    room_doc["_id"] = db.rooms.insert_one(room_doc).inserted_id
    return serialize_doc(room_doc) or {}


@app.post("/rooms/{room_id}/join-token")
def issue_room_join_token(
    room_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    room_oid = to_object_id(room_id, "room_id")
    room = require_doc(db.rooms, room_oid, "Room")
    if not room.get("is_active", True):
        raise HTTPException(status_code=400, detail="Room is closed.")
    if room.get("channel_id"):
        _require_channel_access(str(room["channel_id"]), current_user)
    else:
        authorize_action(current_user, ["admin", "teacher", "student"], target_college_id=room["college_id"])

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=2)
    jitsi_base = os.getenv("JITSI_BASE_URL", "https://meet.jit.si").rstrip("/")
    room_slug = f"campus-{room['college_id']}-{room['_id']}"
    token = jwt.encode(
        {
            "sub": str(current_user["_id"]),
            "name": current_user.get("full_name", "User"),
            "role": current_user.get("role", "student"),
            "room": room_slug,
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
        },
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )
    return {
        "room_id": str(room["_id"]),
        "room_slug": room_slug,
        "provider": "jitsi-open-source",
        "join_url": f"{jitsi_base}/{room_slug}",
        "join_token": token,
        "expires_at": expires_at.isoformat(),
    }


@app.post("/assistant/explain")
def assistant_explain(
    payload: AssistantTopicRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    authorize_action(current_user, ["admin", "teacher", "student"])
    answer, provider = call_ai_task("explain", payload.topic, payload.extra)
    return {"task": "explain", "answer": answer, "provider": provider}


@app.post("/assistant/summarize")
def assistant_summarize(
    payload: AssistantSummarizeRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    authorize_action(current_user, ["admin", "teacher", "student"])
    answer, provider = call_ai_task("summarize", payload.text)
    return {"task": "summarize", "answer": answer, "provider": provider}


@app.post("/assistant/quiz")
def assistant_quiz(
    payload: AssistantTopicRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    authorize_action(current_user, ["admin", "teacher", "student"])
    answer, provider = call_ai_task("quiz", payload.topic, payload.extra)
    return {"task": "quiz", "answer": answer, "provider": provider}


@app.post("/assistant/project-ideas")
def assistant_project_ideas(
    payload: AssistantTopicRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    authorize_action(current_user, ["admin", "teacher", "student"])
    answer, provider = call_ai_task("project-ideas", payload.topic, payload.extra)
    return {"task": "project-ideas", "answer": answer, "provider": provider}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
