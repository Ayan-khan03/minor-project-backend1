import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from bson import ObjectId

from models import new_notification_doc, now_utc

UPLOAD_ROOT = Path(__file__).resolve().parent / "uploads"
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB max
ALLOWED_FILE_TYPES: dict[str, set[str]] = {
    "pdf": {"application/pdf"},
    "docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    },
    "pptx": {
        "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    },
}


# --- WebSocket Room Manager ---


class WebSocketRoomManager:
    """Keep track of live WebSocket users in each channel."""

    def __init__(self) -> None:
        self.rooms: dict[str, dict[str, Any]] = {}

    def connect(self, channel_id: str, connection_id: str, socket: Any) -> None:
        self.rooms.setdefault(channel_id, {})[connection_id] = socket

    def disconnect(self, channel_id: str, connection_id: str) -> None:
        room = self.rooms.get(channel_id)
        if room and connection_id in room:
            del room[connection_id]
            if not room:
                del self.rooms[channel_id]

    async def broadcast(self, channel_id: str, payload: dict[str, Any]) -> None:
        """Send message to all online users in a channel and drop broken sockets."""
        room = self.rooms.get(channel_id, {})
        for conn_id, socket in list(room.items()):
            try:
                await socket.send_json(payload)
            except Exception:
                self.disconnect(channel_id, conn_id)


# --- File Upload & Download ---


def validate_upload(
    original_name: str, mime_type: str, size_bytes: int
) -> tuple[bool, Optional[str], Optional[str]]:
    """Allow only PDF, DOCX, and PPTX files up to 25 MB."""
    if "." not in original_name:
        return False, None, "File must have an extension (.pdf, .docx, or .pptx)."
    ext = original_name.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_FILE_TYPES:
        return False, None, "Only PDF, DOCX, and PPTX files are allowed."
    if mime_type not in ALLOWED_FILE_TYPES[ext]:
        return False, None, f"Invalid MIME type '{mime_type}' for .{ext} file."
    if size_bytes <= 0 or size_bytes > MAX_FILE_SIZE_BYTES:
        return False, None, "File size must be between 1 byte and 25 MB."
    return True, ext, None


def sanitize_filename(filename: str) -> str:
    """Remove folder paths and special symbols from uploaded filenames."""
    base_name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    return cleaned or "file"


def save_upload_to_disk(
    college_id: ObjectId, original_name: str, content: bytes
) -> tuple[str, str]:
    """Save uploaded file under uploads/<college_id>/ and return (name, relative_key)."""
    timestamp = now_utc().strftime("%Y%m%d%H%M%S%f")
    safe_name = sanitize_filename(original_name)
    stored_name = f"{timestamp}_{safe_name}"
    relative_key = f"{college_id}/{stored_name}"

    target_dir = (UPLOAD_ROOT / str(college_id)).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / stored_name).resolve().write_bytes(content)
    return stored_name, relative_key


def resolve_upload_path(storage_key: str) -> Optional[Path]:
    """Return file path only if it stays safely inside uploads/ folder."""
    candidate = (UPLOAD_ROOT / storage_key).resolve()
    try:
        candidate.relative_to(UPLOAD_ROOT)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def delete_upload_from_disk(storage_key: str) -> None:
    """Delete an uploaded file from disk safely."""
    path = resolve_upload_path(storage_key)
    if path and path.exists():
        path.unlink()
        try:
            path.parent.rmdir()
        except OSError:
            pass


# --- Notifications ---


def create_notifications_for_users(
    db: Any,
    user_ids: list[ObjectId],
    notif_type: str,
    title: str,
    body: str,
    ref_type: Optional[str] = None,
    ref_id: Optional[ObjectId] = None,
) -> int:
    """Create unread notifications for a list of users."""
    if not user_ids:
        return 0
    docs = [
        new_notification_doc(
            user_id=uid,
            notif_type=notif_type,
            title=title,
            body=body,
            ref_type=ref_type,
            ref_id=ref_id,
        )
        for uid in user_ids
    ]
    result = db.notifications.insert_many(docs)
    return len(result.inserted_ids)


def unread_notification_count(db: Any, user_id: ObjectId) -> int:
    return db.notifications.count_documents({"user_id": user_id, "is_read": False})


def mark_notifications_read(
    db: Any, user_id: ObjectId, notification_ids: Optional[list[ObjectId]] = None
) -> int:
    """Mark chosen notifications (or all unread ones) as read."""
    query: dict[str, Any] = {"user_id": user_id, "is_read": False}
    if notification_ids:
        query["_id"] = {"$in": notification_ids}
    result = db.notifications.update_many(
        query, {"$set": {"is_read": True, "read_at": datetime.now(timezone.utc)}}
    )
    return int(result.modified_count)


# --- LLM Integration ---


def build_llm_prompt(
    question: str,
    recent_messages: list[dict[str, Any]],
    file_records: list[dict[str, Any]],
) -> str:
    """Build a prompt using recent channel messages and shared files."""
    msg_lines = [
        f"- {m.get('sender_name', 'User')}: {m.get('content', '')}"
        for m in recent_messages
        if not m.get("is_deleted")
    ]
    file_lines = [
        f"- {f.get('original_name')} ({f.get('file_type', '').upper()})"
        for f in file_records
    ]
    messages_block = "\n".join(msg_lines) if msg_lines else "No recent messages."
    files_block = "\n".join(file_lines) if file_lines else "No attached files."

    return (
        "You are an academic assistant for a Student Communication Platform. "
        "Answer clearly using the channel context below.\n\n"
        f"Recent Channel Messages:\n{messages_block}\n\n"
        f"Shared Course Files:\n{files_block}\n\n"
        f"Question: {question.strip()}"
    )


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llm(
    question: str,
    recent_messages: list[dict[str, Any]],
    file_records: list[dict[str, Any]],
) -> tuple[str, str]:
    """Call Gemini or OpenAI using keys from .env; return a fallback reply if no key is set."""
    prompt = build_llm_prompt(question, recent_messages, file_records)

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={gemini_key}"
        )
        try:
            data = _post_json(
                url,
                {"contents": [{"parts": [{"text": prompt}]}]},
                headers={},
            )
            answer = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return answer, f"gemini:{model}"
        except (urllib.error.URLError, KeyError, IndexError, ValueError):
            pass

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        try:
            data = _post_json(
                "https://api.openai.com/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={"Authorization": f"Bearer {openai_key}"},
            )
            answer = data["choices"][0]["message"]["content"].strip()
            return answer, f"openai:{model}"
        except (urllib.error.URLError, KeyError, IndexError, ValueError):
            pass

    # Safe fallback so /ask-ai still works during testing without an API key
    fallback = (
        f"[Offline AI Fallback] Question: '{question.strip()}'. "
        f"Used {len(recent_messages)} message(s) and {len(file_records)} file(s) as context. "
        f"Add GEMINI_API_KEY or OPENAI_API_KEY in .env for live AI answers."
    )
    return fallback, "fallback"
