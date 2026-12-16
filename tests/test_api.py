import asyncio
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

# Add project root to sys.path before importing app modules
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("MONGO_URI", "mongodb://localhost:27017")
os.environ.setdefault("DB_NAME", "test_student_platform")
os.environ.setdefault("JWT_SECRET", "test-secret-key-for-unit-tests-32bytes")


# --- Lightweight In-Memory MongoDB Mock for Offline Testing ---


def _get_nested(doc: dict[str, Any], key: str) -> Any:
    current: Any = doc
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _set_nested(doc: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    current = doc
    for part in parts[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


def _match_query(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, expected in query.items():
        if key == "$or":
            if not any(_match_query(doc, branch) for branch in expected):
                return False
            continue
        actual = _get_nested(doc, key)
        if isinstance(expected, dict):
            for op, val in expected.items():
                if op == "$in":
                    if isinstance(actual, list):
                        if not any(item in val for item in actual):
                            return False
                    elif actual not in val:
                        return False
                elif op == "$ne":
                    if actual == val:
                        return False
                elif op == "$lt":
                    if actual is None or not (actual < val):
                        return False
                elif op == "$regex":
                    flags = re.IGNORECASE if "i" in expected.get("$options", "") else 0
                    if not isinstance(actual, str) or not re.search(val, actual, flags):
                        return False
                elif op == "$options":
                    continue
                elif op == "$type":
                    if val == "string" and not isinstance(actual, str):
                        return False
        else:
            if actual != expected:
                return False
    return True


class FakeInsertOneResult:
    def __init__(self, inserted_id: ObjectId) -> None:
        self.inserted_id = inserted_id


class FakeInsertManyResult:
    def __init__(self, inserted_ids: list[ObjectId]) -> None:
        self.inserted_ids = inserted_ids


class FakeUpdateResult:
    def __init__(self, modified_count: int) -> None:
        self.modified_count = modified_count


class FakeCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key: str, direction: int) -> "FakeCursor":
        self._docs.sort(
            key=lambda d: (_get_nested(d, key) is None, _get_nested(d, key)),
            reverse=(direction < 0),
        )
        return self

    def skip(self, offset: int) -> "FakeCursor":
        self._docs = self._docs[offset:]
        return self

    def limit(self, count: int) -> "FakeCursor":
        self._docs = self._docs[:count]
        return self

    def __iter__(self):
        return iter(self._docs)


class FakeCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.unique_indexes: list[tuple[list[str], Optional[dict[str, Any]]]] = []

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> None:
        if kwargs.get("unique"):
            self.unique_indexes.append(
                ([k for k, _ in keys], kwargs.get("partialFilterExpression"))
            )

    def _check_unique(self, doc: dict[str, Any]) -> None:
        for fields, partial in self.unique_indexes:
            if partial and not _match_query(doc, partial):
                continue
            for existing in self.docs:
                if existing.get("_id") == doc.get("_id"):
                    continue
                if partial and not _match_query(existing, partial):
                    continue
                if all(_get_nested(existing, f) == _get_nested(doc, f) for f in fields):
                    raise DuplicateKeyError("Duplicate key error in FakeCollection")

    def insert_one(self, doc: dict[str, Any]) -> FakeInsertOneResult:
        copy = deepcopy(doc)
        copy.setdefault("_id", ObjectId())
        self._check_unique(copy)
        self.docs.append(copy)
        return FakeInsertOneResult(copy["_id"])

    def insert_many(self, docs: list[dict[str, Any]]) -> FakeInsertManyResult:
        ids: list[ObjectId] = []
        for doc in docs:
            ids.append(self.insert_one(doc).inserted_id)
        return FakeInsertManyResult(ids)

    def find_one(
        self, query: Optional[dict[str, Any]] = None, projection: Optional[dict[str, int]] = None
    ) -> Optional[dict[str, Any]]:
        q = query or {}
        for doc in self.docs:
            if _match_query(doc, q):
                return self._project(deepcopy(doc), projection)
        return None

    def find(
        self, query: Optional[dict[str, Any]] = None, projection: Optional[dict[str, int]] = None
    ) -> FakeCursor:
        q = query or {}
        matched = [
            self._project(deepcopy(d), projection) for d in self.docs if _match_query(d, q)
        ]
        return FakeCursor(matched)

    def _project(
        self, doc: dict[str, Any], projection: Optional[dict[str, int]]
    ) -> dict[str, Any]:
        if not projection:
            return doc
        excludes = {k for k, v in projection.items() if v == 0}
        includes = {k for k, v in projection.items() if v == 1}
        if includes:
            out = {"_id": doc["_id"]}
            for k in includes:
                if k in doc:
                    out[k] = doc[k]
            return out
        for k in excludes:
            doc.pop(k, None)
        return doc

    def count_documents(self, query: Optional[dict[str, Any]] = None) -> int:
        q = query or {}
        return sum(1 for d in self.docs if _match_query(d, q))

    def update_one(self, query: dict[str, Any], update: dict[str, Any]) -> FakeUpdateResult:
        for doc in self.docs:
            if _match_query(doc, query):
                self._apply_update(doc, update)
                return FakeUpdateResult(1)
        return FakeUpdateResult(0)

    def update_many(self, query: dict[str, Any], update: dict[str, Any]) -> FakeUpdateResult:
        count = 0
        for doc in self.docs:
            if _match_query(doc, query):
                self._apply_update(doc, update)
                count += 1
        return FakeUpdateResult(count)

    def _apply_update(self, doc: dict[str, Any], update: dict[str, Any]) -> None:
        if "$set" in update:
            for k, v in update["$set"].items():
                _set_nested(doc, k, deepcopy(v))
        if "$pull" in update:
            for k, v in update["$pull"].items():
                arr = _get_nested(doc, k)
                if isinstance(arr, list):
                    _set_nested(doc, k, [x for x in arr if x != v])

    def delete_one(self, query: dict[str, Any]) -> None:
        for i, doc in enumerate(self.docs):
            if _match_query(doc, query):
                del self.docs[i]
                return

    def delete_many(self, query: dict[str, Any]) -> None:
        self.docs = [d for d in self.docs if not _match_query(d, query)]


class FakeDB:
    def __init__(self) -> None:
        self._cols: dict[str, FakeCollection] = {}

    def __getattr__(self, name: str) -> FakeCollection:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._cols.setdefault(name, FakeCollection())

    def list_collection_names(self) -> list[str]:
        return list(self._cols.keys())

    def drop_collection(self, name: str) -> None:
        self._cols.pop(name, None)

    def reset(self) -> None:
        self._cols.clear()


class FakeAdmin:
    def command(self, name: str) -> dict[str, int]:
        return {"ok": 1}


class FakeMongoClient:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.admin = FakeAdmin()
        self._dbs: dict[str, FakeDB] = {}

    def __getitem__(self, name: str) -> FakeDB:
        return self._dbs.setdefault(name, FakeDB())


# Patch pymongo.MongoClient before importing db/app
import pymongo  # noqa: E402

pymongo.MongoClient = FakeMongoClient  # type: ignore[misc]

import app as backend_app  # noqa: E402
import db as backend_db  # noqa: E402
import services as backend_services  # noqa: E402


# --- Minimal ASGI Test Client (No external httpx dependency required) ---


def asgi_request(
    method: str,
    path: str,
    json_body: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    query: Optional[dict[str, Any]] = None,
    multipart: Optional[dict[str, Any]] = None,
) -> tuple[int, bytes, dict[str, str]]:
    """Call FastAPI ASGI app directly and return (status_code, body_bytes, headers)."""
    req_headers: list[tuple[bytes, bytes]] = []
    if headers:
        for k, v in headers.items():
            req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    body = b""
    if json_body is not None:
        body = json.dumps(json_body).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
    elif multipart is not None:
        boundary = "----TestBoundary12345"
        parts: list[bytes] = []
        for field_name, value in multipart.items():
            if isinstance(value, tuple):
                filename, file_bytes, mime = value
                parts.append(
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                    f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
                    + file_bytes
                    + b"\r\n"
                )
            else:
                parts.append(
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                    f"{value}\r\n".encode("utf-8")
                )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        req_headers.append(
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode("latin-1"))
        )

    req_headers.append((b"content-length", str(len(body)).encode("latin-1")))
    qs = urlencode({k: v for k, v in (query or {}).items() if v is not None}).encode("utf-8")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": qs,
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    resp_chunks: list[bytes] = []
    done_event: Optional[asyncio.Event] = None

    async def receive() -> dict[str, Any]:
        nonlocal sent_body, done_event
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        if done_event is None:
            done_event = asyncio.Event()
        await done_event.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers.update(
                {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            )
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))
            if not message.get("more_body", False) and done_event is not None:
                done_event.set()

    asyncio.run(backend_app.app(scope, receive, send))
    return status_code, b"".join(resp_chunks), resp_headers


def api_json(
    method: str,
    path: str,
    json_body: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
    query: Optional[dict[str, Any]] = None,
    multipart: Optional[dict[str, Any]] = None,
) -> tuple[int, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else None
    status, raw, _ = asgi_request(
        method, path, json_body=json_body, headers=headers, query=query, multipart=multipart
    )
    return status, json.loads(raw.decode("utf-8")) if raw else None


class StudentPlatformTests(unittest.TestCase):
    def setUp(self) -> None:
        backend_db.db.reset()
        backend_db.init_db()
        backend_app.rooms.rooms.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        backend_services.UPLOAD_ROOT = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _bootstrap_college_and_users(self) -> dict[str, Any]:
        # 1. Create college (first college allowed without auth)
        status, college = api_json(
            "POST",
            "/colleges",
            {"name": "Tech Institute", "code": "TI01", "address": "Main Campus"},
        )
        self.assertEqual(status, 201)

        # 2. Signup first admin
        status, admin_res = api_json(
            "POST",
            "/auth/signup",
            {
                "full_name": "Admin User",
                "email": "admin@ti.edu",
                "password": "Password1",
                "college_id": college["id"],
                "role": "admin",
            },
        )
        self.assertEqual(status, 201)
        admin_token = admin_res["access_token"]

        # 3. Create department, class, subject
        status, dept = api_json(
            "POST",
            "/departments",
            {"college_id": college["id"], "name": "Computer Science", "code": "CS"},
            token=admin_token,
        )
        self.assertEqual(status, 201)

        status, cls = api_json(
            "POST",
            "/classes",
            {
                "college_id": college["id"],
                "department_id": dept["id"],
                "name": "CS-A",
                "semester": 3,
                "academic_year": "2026-27",
            },
            token=admin_token,
        )
        self.assertEqual(status, 201)

        status, subj = api_json(
            "POST",
            "/subjects",
            {
                "college_id": college["id"],
                "department_id": dept["id"],
                "class_id": cls["id"],
                "name": "Data Structures",
                "code": "CS201",
            },
            token=admin_token,
        )
        self.assertEqual(status, 201)

        # 4. Invite and signup teacher & two students
        status, _ = api_json(
            "POST",
            "/invitations",
            {
                "email": "prof@ti.edu",
                "role": "teacher",
                "department_id": dept["id"],
            },
            token=admin_token,
        )
        self.assertEqual(status, 201)

        # Teacher tries to sign up with wrong role -> rejected
        status, _ = api_json(
            "POST",
            "/auth/signup",
            {
                "full_name": "Prof Ada",
                "email": "prof@ti.edu",
                "password": "Password1",
                "college_id": college["id"],
                "role": "student",
            },
        )
        self.assertEqual(status, 403)

        # Teacher signs up with matching role and inherits department_id from invite
        status, teacher_res = api_json(
            "POST",
            "/auth/signup",
            {
                "full_name": "Prof Ada",
                "email": "prof@ti.edu",
                "password": "Password1",
                "college_id": college["id"],
                "role": "teacher",
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(teacher_res["user"]["department_id"], dept["id"])

        # Assign Prof Ada as HOD of CS department
        status, dept_updated = api_json(
            "PATCH",
            f"/departments/{dept['id']}",
            {"hod_id": teacher_res["user"]["id"]},
            token=admin_token,
        )
        self.assertEqual(status, 200)
        self.assertEqual(dept_updated["hod_id"], teacher_res["user"]["id"])

        status, alice_res = api_json(
            "POST",
            "/auth/signup",
            {
                "full_name": "Alice Student",
                "email": "alice@ti.edu",
                "password": "Password1",
                "college_id": college["id"],
                "department_id": dept["id"],
                "class_id": cls["id"],
                "role": "student",
            },
        )
        self.assertEqual(status, 201)

        status, bob_res = api_json(
            "POST",
            "/auth/signup",
            {
                "full_name": "Bob Student",
                "email": "bob@ti.edu",
                "password": "Password1",
                "college_id": college["id"],
                "department_id": dept["id"],
                "class_id": cls["id"],
                "role": "student",
            },
        )
        self.assertEqual(status, 201)

        return {
            "college": college,
            "dept": dept,
            "cls": cls,
            "subj": subj,
            "admin": admin_res,
            "teacher": teacher_res,
            "alice": alice_res,
            "bob": bob_res,
        }

    def test_health_and_auth_lifecycle(self) -> None:
        status, health = api_json("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        ctx = self._bootstrap_college_and_users()
        alice_token = ctx["alice"]["access_token"]

        # /auth/me & update
        status, me = api_json("GET", "/auth/me", token=alice_token)
        self.assertEqual(status, 200)
        self.assertEqual(me["email"], "alice@ti.edu")

        status, updated = api_json(
            "PATCH", "/auth/me", {"full_name": "Alice M."}, token=alice_token
        )
        self.assertEqual(status, 200)
        self.assertEqual(updated["full_name"], "Alice M.")

        # Logout revokes token immediately
        status, _ = api_json("POST", "/auth/logout", token=alice_token)
        self.assertEqual(status, 200)
        status, _ = api_json("GET", "/auth/me", token=alice_token)
        self.assertEqual(status, 401)

        # Login issues fresh token
        status, login_res = api_json(
            "POST",
            "/auth/login",
            {"email": "alice@ti.edu", "password": "Password1"},
        )
        self.assertEqual(status, 200)
        self.assertIn("access_token", login_res)

    def test_groups_direct_chats_messages_and_ai(self) -> None:
        ctx = self._bootstrap_college_and_users()
        alice_tok = ctx["alice"]["access_token"]
        bob_tok = ctx["bob"]["access_token"]
        teacher_tok = ctx["teacher"]["access_token"]
        alice_id = ctx["alice"]["user"]["id"]
        bob_id = ctx["bob"]["user"]["id"]

        # Direct chat: Alice starts DM with Bob -> Bob should see Alice's name
        status, dm = api_json(
            "POST", "/chats/direct", {"recipient_id": bob_id}, token=alice_tok
        )
        self.assertEqual(status, 201)
        dm_group_id = dm["group"]["id"]

        status, bob_groups = api_json("GET", "/groups", token=bob_tok)
        self.assertEqual(status, 200)
        self.assertEqual(bob_groups[0]["name"], "Alice Student")

        # Cannot add extra channel to direct chat
        status, _ = api_json(
            "POST",
            f"/groups/{dm_group_id}/channels",
            {"name": "extra", "channel_type": "text"},
            token=alice_tok,
        )
        self.assertEqual(status, 400)

        # Create subject group with Bob
        status, grp = api_json(
            "POST",
            "/groups",
            {
                "name": "CS201 Study Group",
                "group_type": "subject",
                "class_id": ctx["cls"]["id"],
                "subject_id": ctx["subj"]["id"],
                "member_ids": [bob_id],
            },
            token=teacher_tok,
        )
        self.assertEqual(status, 201)
        group_id = grp["group"]["id"]
        channel_id = grp["default_channel"]["id"]

        # GET /groups/{group_id} detail
        status, detail = api_json("GET", f"/groups/{group_id}", token=bob_tok)
        self.assertEqual(status, 200)
        self.assertEqual(detail["member_count"], 2)

        # Send messages, edit, pin, react, search, paginate, delete
        status, m1 = api_json(
            "POST",
            "/messages",
            {"channel_id": channel_id, "content": "Exam is on Monday"},
            token=teacher_tok,
        )
        self.assertEqual(status, 201)
        self.assertEqual(m1["sender"]["full_name"], "Prof Ada")

        status, m2 = api_json(
            "POST",
            "/messages",
            {"channel_id": channel_id, "content": "Thanks prof!", "reply_to_id": m1["id"]},
            token=bob_tok,
        )
        self.assertEqual(status, 201)

        # Search and cursor pagination
        status, searched = api_json(
            "GET", f"/channels/{channel_id}/messages", token=bob_tok, query={"q": "Monday"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(searched), 1)

        status, paged = api_json(
            "GET",
            f"/channels/{channel_id}/messages",
            token=bob_tok,
            query={"before": m2["id"]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(paged), 1)
        self.assertEqual(paged[0]["id"], m1["id"])

        # Edit latest message updates group last_message
        status, _ = api_json(
            "PATCH",
            f"/messages/{m2['id']}",
            {"content": "Thank you professor!"},
            token=bob_tok,
        )
        self.assertEqual(status, 200)
        status, grp_detail = api_json("GET", f"/groups/{group_id}", token=bob_tok)
        self.assertEqual(grp_detail["group"]["last_message"]["preview_text"], "Thank you professor!")

        # Pin + Reaction
        status, pin_res = api_json("POST", f"/messages/{m1['id']}/pin", token=teacher_tok)
        self.assertEqual(status, 200)
        self.assertTrue(pin_res["is_pinned"])

        status, rx_res = api_json(
            "POST", f"/messages/{m1['id']}/reactions", {"emoji": "👍"}, token=bob_tok
        )
        self.assertEqual(status, 200)
        self.assertEqual(rx_res["action"], "added")

        # Ask AI (free local fallback)
        status, ai_res = api_json(
            "POST",
            f"/channels/{channel_id}/ask-ai",
            {"question": "When is the exam?", "save_to_channel": True},
            token=bob_tok,
        )
        self.assertEqual(status, 200)
        self.assertEqual(ai_res["provider"], "fallback")
        self.assertIn("Monday", ai_res["answer"])

        # Delete message syncs last_message
        status, _ = api_json("DELETE", f"/messages/{m1['id']}", token=teacher_tok)
        self.assertEqual(status, 200)
        # Cannot pin deleted message
        status, _ = api_json("POST", f"/messages/{m1['id']}/pin", token=teacher_tok)
        self.assertEqual(status, 400)

        # Notifications for Bob (received m1 and AI message)
        status, unread = api_json("GET", "/notifications/unread-count", token=bob_tok)
        self.assertEqual(status, 200)
        self.assertGreaterEqual(unread["unread_count"], 1)

        status, marked = api_json("POST", "/notifications/mark-read", token=bob_tok)
        self.assertEqual(status, 200)
        self.assertGreaterEqual(marked["marked_read"], 1)

    def test_files_announcements_and_cascade_delete(self) -> None:
        ctx = self._bootstrap_college_and_users()
        teacher_tok = ctx["teacher"]["access_token"]
        alice_tok = ctx["alice"]["access_token"]

        # Create group & channel
        status, grp = api_json(
            "POST",
            "/groups",
            {"name": "Notes Server", "member_ids": [ctx["alice"]["user"]["id"]]},
            token=teacher_tok,
        )
        self.assertEqual(status, 201)
        group_id = grp["group"]["id"]
        channel_id = grp["default_channel"]["id"]

        # Upload PDF
        status, file_doc = api_json(
            "POST",
            "/files/upload",
            token=teacher_tok,
            multipart={
                "file": ("lecture1.pdf", b"%PDF-1.4 sample content", "application/pdf"),
                "channel_id": channel_id,
                "subject_id": ctx["subj"]["id"],
            },
        )
        self.assertEqual(status, 201)
        file_id = file_doc["id"]

        # Reject invalid extension
        status, _ = api_json(
            "POST",
            "/files/upload",
            token=teacher_tok,
            multipart={
                "file": ("virus.exe", b"MZ...", "application/octet-stream"),
                "channel_id": channel_id,
            },
        )
        self.assertEqual(status, 400)

        # Download file
        dl_status, dl_bytes, _ = asgi_request(
            "GET",
            f"/files/{file_id}/download",
            headers={"Authorization": f"Bearer {alice_tok}"},
        )
        self.assertEqual(dl_status, 200)
        self.assertEqual(dl_bytes, b"%PDF-1.4 sample content")

        # Delete group cascades to files on disk and in DB
        status, _ = api_json("DELETE", f"/groups/{group_id}", token=teacher_tok)
        self.assertEqual(status, 200)
        self.assertEqual(backend_db.db.files.count_documents({"_id": ObjectId(file_id)}), 0)

        # Announcements CRUD + department-targeted notifications
        status, ann = api_json(
            "POST",
            "/announcements",
            {
                "title": "CS Dept Seminar",
                "body": "Tomorrow at 10 AM",
                "department_id": ctx["dept"]["id"],
            },
            token=teacher_tok,
        )
        self.assertEqual(status, 201)

        status, ann_upd = api_json(
            "PATCH",
            f"/announcements/{ann['id']}",
            {"title": "CS Dept Seminar (Updated)"},
            token=teacher_tok,
        )
        self.assertEqual(status, 200)
        self.assertEqual(ann_upd["title"], "CS Dept Seminar (Updated)")

        status, anns = api_json(
            "GET",
            "/announcements",
            token=alice_tok,
            query={"department_id": ctx["dept"]["id"]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(anns), 1)

    def test_websocket_channel_and_readonly(self) -> None:
        from fastapi import WebSocketDisconnect

        ctx = self._bootstrap_college_and_users()
        teacher_tok = ctx["teacher"]["access_token"]
        alice_tok = ctx["alice"]["access_token"]

        status, grp = api_json(
            "POST",
            "/groups",
            {"name": "Live Room", "member_ids": [ctx["alice"]["user"]["id"]]},
            token=teacher_tok,
        )
        self.assertEqual(status, 201)
        group_id = grp["group"]["id"]

        # Create a read-only announcements channel
        status, ro_chan = api_json(
            "POST",
            f"/groups/{group_id}/channels",
            {"name": "notices", "channel_type": "announcements", "is_readonly": True},
            token=teacher_tok,
        )
        self.assertEqual(status, 201)
        ro_channel_id = ro_chan["id"]

        class FakeWebSocket:
            def __init__(self, incoming: list[str]) -> None:
                self._incoming = list(incoming)
                self.accepted = False
                self.closed_code: Optional[int] = None
                self.sent: list[dict[str, Any]] = []

            async def accept(self) -> None:
                self.accepted = True

            async def close(self, code: int = 1000) -> None:
                self.closed_code = code

            async def receive_text(self) -> str:
                if not self._incoming:
                    raise WebSocketDisconnect(code=1000)
                return self._incoming.pop(0)

            async def send_json(self, data: dict[str, Any]) -> None:
                self.sent.append(data)

        # Student cannot post in read-only channel over WebSocket
        ws_alice = FakeWebSocket(['{"content": "Hello from student"}'])
        asyncio.run(backend_app.websocket_channel(ws_alice, ro_channel_id, token=alice_tok))
        self.assertTrue(ws_alice.accepted)
        self.assertEqual(ws_alice.sent[0]["event"], "error")
        self.assertEqual(backend_app.rooms.rooms, {})

        # Teacher can post in read-only channel over WebSocket
        ws_teacher = FakeWebSocket(['{"content": "Class starts at 9"}'])
        asyncio.run(backend_app.websocket_channel(ws_teacher, ro_channel_id, token=teacher_tok))
        self.assertTrue(ws_teacher.accepted)
        self.assertEqual(ws_teacher.sent[0]["event"], "message_created")
        self.assertEqual(ws_teacher.sent[0]["content"], "Class starts at 9")
        self.assertEqual(backend_app.rooms.rooms, {})

    def test_baseline_plan_messages_through_ai(self) -> None:
        ctx = self._bootstrap_college_and_users()
        alice_tok = ctx["alice"]["access_token"]
        bob_tok = ctx["bob"]["access_token"]
        teacher_tok = ctx["teacher"]["access_token"]
        bob_id = ctx["bob"]["user"]["id"]

        # 5. Messages: /conversations
        status, conv = api_json(
            "POST",
            "/conversations",
            {"type": "direct", "recipient_id": bob_id},
            token=alice_tok,
        )
        self.assertEqual(status, 201)
        conv_id = conv["id"]

        status, convs = api_json("GET", "/conversations", token=bob_tok)
        self.assertEqual(status, 200)
        self.assertEqual(convs[0]["name"], "Alice Student")

        status, sent_msg = api_json(
            "POST",
            f"/conversations/{conv_id}/messages",
            {"content": "Hey Bob, ready for OS lab?"},
            token=alice_tok,
        )
        self.assertEqual(status, 201)
        self.assertEqual(sent_msg["content"], "Hey Bob, ready for OS lab?")

        status, history = api_json(
            "GET", f"/conversations/{conv_id}/messages", token=bob_tok
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(history), 1)

        # 6. Files: POST /files & GET /files/{id}
        status, fdoc = api_json(
            "POST",
            "/files",
            token=teacher_tok,
            multipart={
                "file": ("notes.pdf", b"%PDF-1.4 notes", "application/pdf"),
            },
        )
        self.assertEqual(status, 201)
        status, meta = api_json("GET", f"/files/{fdoc['id']}", token=alice_tok)
        self.assertEqual(status, 200)
        self.assertEqual(meta["original_name"], "notes.pdf")

        # 8. Notifications: PATCH /notifications/{id}/read
        status, notifs = api_json("GET", "/notifications", token=bob_tok)
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(notifs), 1)
        status, read_notif = api_json(
            "PATCH", f"/notifications/{notifs[0]['id']}/read", token=bob_tok
        )
        self.assertEqual(status, 200)
        self.assertTrue(read_notif["is_read"])

        # 9. Rooms: POST /rooms, GET /rooms, POST /rooms/{id}/join-token
        status, room = api_json(
            "POST",
            "/rooms",
            {"name": "OS Doubt Clearing", "room_type": "study"},
            token=teacher_tok,
        )
        self.assertEqual(status, 201)
        status, rooms_list = api_json("GET", "/rooms", token=alice_tok)
        self.assertEqual(status, 200)
        self.assertEqual(len(rooms_list), 1)

        status, join_res = api_json(
            "POST", f"/rooms/{room['id']}/join-token", token=alice_tok
        )
        self.assertEqual(status, 200)
        self.assertEqual(join_res["provider"], "jitsi-open-source")
        self.assertIn("join_token", join_res)

        # 10. AI Assistant (free local fallback)
        for endpoint, body in [
            ("/assistant/explain", {"topic": "Binary Search Trees"}),
            ("/assistant/summarize", {"text": "First point is arrays. Second point is trees."}),
            ("/assistant/quiz", {"topic": "Operating Systems"}),
            ("/assistant/project-ideas", {"topic": "DBMS"}),
        ]:
            status, ai_out = api_json("POST", endpoint, body, token=alice_tok)
            self.assertEqual(status, 200)
            self.assertEqual(ai_out["provider"], "fallback")
            self.assertTrue(len(ai_out["answer"]) > 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
