import os
from typing import Any, Optional

from bson import ObjectId
from dotenv import load_dotenv
from fastapi import HTTPException
from pymongo import ASCENDING, DESCENDING, MongoClient

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "Student_Communication_Platform")

if not MONGO_URI:
    raise ValueError("MONGO_URI is missing. Create a .env file and add MONGO_URI.")

# tz_aware=True keeps all MongoDB dates in UTC so date comparisons do not crash
client = MongoClient(MONGO_URI, tz_aware=True, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]


def to_object_id(value: Optional[str], field_name: str = "id") -> Optional[ObjectId]:
    """Convert an ID string into MongoDB ObjectId, or raise 400 if invalid."""
    if value is None or value == "":
        return None
    try:
        return ObjectId(value)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid ObjectId for '{field_name}'."
        ) from exc


def require_doc(
    collection: Any, doc_id: Optional[ObjectId], label: str
) -> dict[str, Any]:
    """Check that a referenced document exists (works like a foreign key check)."""
    if doc_id is None:
        raise HTTPException(status_code=400, detail=f"{label} id is required.")
    doc = collection.find_one({"_id": doc_id})
    if not doc:
        raise HTTPException(status_code=404, detail=f"{label} not found.")
    return doc


def ping_db() -> bool:
    """Test if MongoDB Atlas is reachable."""
    client.admin.command("ping")
    return True


def init_db() -> None:
    """Check Atlas connection and create indexes for all 16 collections."""
    ping_db()

    # 1-4. College structure
    db.colleges.create_index([("code", ASCENDING)], unique=True)
    db.departments.create_index(
        [("college_id", ASCENDING), ("code", ASCENDING)], unique=True
    )
    db.classes.create_index([("college_id", ASCENDING), ("department_id", ASCENDING)])
    db.subjects.create_index(
        [("college_id", ASCENDING), ("class_id", ASCENDING), ("code", ASCENDING)],
        unique=True,
    )

    # 5-7. Users, login sessions, and invitations
    db.users.create_index([("email", ASCENDING)], unique=True)
    db.users.create_index([("college_id", ASCENDING), ("role", ASCENDING)])
    db.users.create_index(
        [("college_id", ASCENDING), ("department_id", ASCENDING), ("class_id", ASCENDING)]
    )
    db.sessions.create_index([("token_id", ASCENDING)], unique=True)
    db.sessions.create_index([("user_id", ASCENDING), ("expires_at", DESCENDING)])
    # Automatically remove expired sessions from MongoDB
    db.sessions.create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)
    db.invitations.create_index([("email", ASCENDING), ("status", ASCENDING)])
    # Stop duplicate pending invites for the same email in the same college
    db.invitations.create_index(
        [("college_id", ASCENDING), ("email", ASCENDING)],
        unique=True,
        partialFilterExpression={"status": "pending"},
    )

    # 8-13. Discord-style groups/servers, roles, members, channels, messages, and reactions
    db.groups.create_index([("college_id", ASCENDING), ("type", ASCENDING)])
    # Only direct chats have direct_key, so this stops duplicate 1-on-1 chats
    db.groups.create_index(
        [("direct_key", ASCENDING)],
        unique=True,
        partialFilterExpression={"direct_key": {"$type": "string"}},
    )
    db.group_roles.create_index(
        [("group_id", ASCENDING), ("name", ASCENDING)], unique=True
    )
    db.group_members.create_index(
        [("group_id", ASCENDING), ("user_id", ASCENDING)], unique=True
    )
    db.group_members.create_index([("user_id", ASCENDING)])
    db.channels.create_index([("group_id", ASCENDING), ("name", ASCENDING)], unique=True)
    db.messages.create_index([("channel_id", ASCENDING), ("created_at", DESCENDING)])
    db.messages.create_index(
        [("channel_id", ASCENDING), ("is_deleted", ASCENDING), ("created_at", DESCENDING)]
    )
    db.messages.create_index([("channel_id", ASCENDING), ("is_pinned", ASCENDING)])
    db.message_reactions.create_index(
        [("message_id", ASCENDING), ("user_id", ASCENDING), ("emoji", ASCENDING)],
        unique=True,
    )
    db.message_reactions.create_index([("channel_id", ASCENDING)])

    # 14-16. Files, announcements, and notifications
    db.files.create_index([("college_id", ASCENDING), ("channel_id", ASCENDING)])
    db.files.create_index([("uploaded_by", ASCENDING), ("created_at", DESCENDING)])
    db.announcements.create_index([("college_id", ASCENDING), ("created_at", DESCENDING)])
    db.announcements.create_index(
        [
            ("college_id", ASCENDING),
            ("department_id", ASCENDING),
            ("class_id", ASCENDING),
            ("created_at", DESCENDING),
        ]
    )
    db.notifications.create_index(
        [("user_id", ASCENDING), ("is_read", ASCENDING), ("created_at", DESCENDING)]
    )

    # 17. Voice/video/study rooms
    db.rooms.create_index([("college_id", ASCENDING), ("is_active", ASCENDING), ("created_at", DESCENDING)])
    db.rooms.create_index([("channel_id", ASCENDING)])

    # Remove unused collections from earlier schema if present
    existing = set(db.list_collection_names())
    for unused_col in ("audit_logs", "channel_read_states"):
        if unused_col in existing:
            db.drop_collection(unused_col)


if __name__ == "__main__":
    init_db()
    print(f"Connected to MongoDB Atlas and set up all 17 collections in '{DB_NAME}'.")
