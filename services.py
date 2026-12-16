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


def _offline_context_fallback(
    question: str,
    recent_messages: list[dict[str, Any]],
    file_records: list[dict[str, Any]],
) -> str:
    """Build a helpful local summary from channel context when no LLM API is configured."""
    keywords = {
        word.lower()
        for word in re.findall(r"[A-Za-z0-9]{3,}", question)
    }
    matching_msgs = [
        f"{m.get('sender_name', 'User')}: {m.get('content', '').strip()}"
        for m in recent_messages
        if not m.get("is_deleted")
        and any(kw in m.get("content", "").lower() for kw in keywords)
    ]
    lines = [
        f"[Local Academic Assistant] Summary for: '{question.strip()}'",
        f"Context checked: {len(recent_messages)} message(s) and {len(file_records)} file(s).",
    ]
    if matching_msgs:
        lines.append("Relevant messages:")
        lines.extend(f"- {item[:160]}" for item in matching_msgs[-3:])
    if file_records:
        file_names = ", ".join(f.get("original_name", "file") for f in file_records[:3])
        lines.append(f"Shared files: {file_names}")
    lines.append(
        "Tip: Set OLLAMA_MODEL (free/local), GEMINI_API_KEY, or GROQ_API_KEY in .env for full AI answers."
    )
    return "\n".join(lines)


def _run_free_llm_prompt(prompt: str) -> Optional[tuple[str, str]]:
    """Try free/open-source LLM providers in order; return None if none are configured."""
    # 1. Local open-source Ollama server (100% free)
    ollama_model = os.getenv("OLLAMA_MODEL")
    if ollama_model:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        try:
            data = _post_json(
                f"{ollama_url}/api/generate",
                {"model": ollama_model, "prompt": prompt, "stream": False},
                headers={},
            )
            answer = str(data.get("response", "")).strip()
            if answer:
                return answer, f"ollama:{ollama_model}"
        except (urllib.error.URLError, KeyError, ValueError):
            pass

    # 2. Google Gemini free tier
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

    # 3. Groq free tier (open-source Llama / Mixtral models)
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        try:
            data = _post_json(
                "https://api.groq.com/openai/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers={"Authorization": f"Bearer {groq_key}"},
            )
            answer = data["choices"][0]["message"]["content"].strip()
            return answer, f"groq:{model}"
        except (urllib.error.URLError, KeyError, IndexError, ValueError):
            pass

    return None


def call_llm(
    question: str,
    recent_messages: list[dict[str, Any]],
    file_records: list[dict[str, Any]],
) -> tuple[str, str]:
    """Call free/open-source AI (Ollama, Gemini free tier, or Groq free tier) with local fallback."""
    prompt = build_llm_prompt(question, recent_messages, file_records)
    live = _run_free_llm_prompt(prompt)
    if live:
        return live
    return _offline_context_fallback(question, recent_messages, file_records), "fallback"


def call_ai_task(task_type: str, content: str, extra: str = "") -> tuple[str, str]:
    """Run a structured student-assistant task (explain, summarize, quiz, project-ideas)."""
    prompts = {
        "explain": (
            "Explain the following academic topic clearly in simple English with a short example.\n\n"
            f"Topic: {content.strip()}\n{extra}"
        ),
        "summarize": (
            "Summarize the following study notes or messages into clear bullet points.\n\n"
            f"Text:\n{content.strip()}"
        ),
        "quiz": (
            "Create 3 short multiple-choice practice questions with answers based on this topic.\n\n"
            f"Topic: {content.strip()}\n{extra}"
        ),
        "project-ideas": (
            "Suggest 3 practical student project ideas using free/open-source tools for this subject.\n\n"
            f"Subject/Interest: {content.strip()}\n{extra}"
        ),
    }
    prompt = prompts.get(task_type, f"{task_type}: {content.strip()}")
    live = _run_free_llm_prompt(prompt)
    if live:
        return live

    # Free offline fallback so all /assistant/* routes work without API keys
    cleaned = content.strip()
    if task_type == "summarize":
        sentences = [s.strip() for s in re.split(r"[.!?\n]+", cleaned) if s.strip()]
        bullets = "\n".join(f"- {s[:140]}" for s in sentences[:4]) or f"- {cleaned[:140]}"
        return f"[Local Summary]\n{bullets}", "fallback"
    if task_type == "quiz":
        return (
            f"[Local Practice Quiz on '{cleaned[:60]}']\n"
            f"1. What is the core purpose of {cleaned[:40]}? (A) Concept review (B) Implementation (C) Both\n"
            f"2. Which open-source tool works best with {cleaned[:40]}? (A) Python/MongoDB (B) Paid proprietary only\n"
            "Set OLLAMA_MODEL, GEMINI_API_KEY, or GROQ_API_KEY in .env for custom AI quizzes.",
            "fallback",
        )
    if task_type == "project-ideas":
        return (
            f"[Local Project Ideas for '{cleaned[:60]}']\n"
            f"1. Open-source {cleaned[:35]} Tracker (FastAPI + MongoDB)\n"
            f"2. Real-time Study Group Tool for {cleaned[:35]} (WebSockets)\n"
            f"3. Automated Quiz & Notes Helper for {cleaned[:35]}",
            "fallback",
        )
    return (
        f"[Local Explanation for '{cleaned[:80]}']\n"
        f"{cleaned[:80]} is an important concept. Break it into inputs, core rules, and outputs to study it step by step. "
        "Set OLLAMA_MODEL, GEMINI_API_KEY, or GROQ_API_KEY in .env for full AI explanations.",
        "fallback",
    )
