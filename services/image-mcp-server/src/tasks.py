from __future__ import annotations

import json
import hashlib
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TaskNotFound(Exception):
    pass


class TaskConflict(Exception):
    pass


class TaskAdmissionClosed(ValueError):
    def __init__(self):
        super().__init__("image_upgrade_draining")


class TaskStillExecuting(Exception):
    pass


UPGRADE_DRAIN_TIMEOUT_SECONDS = 120
MAX_SQLITE_INT = (1 << 63) - 1


def parse_sort_cursor(raw: str) -> tuple[str, int]:
    if not isinstance(raw, str) or not raw or len(raw) > 256:
        raise ValueError("invalid_cursor")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("invalid_cursor")
    rowid_part, sep, created_part = raw.partition(":")
    if (
        not sep
        or not rowid_part
        or len(rowid_part) > 19
        or not rowid_part.isascii()
        or not rowid_part.isdigit()
        or rowid_part.startswith("0")
        or not created_part
        or created_part != created_part.strip()
    ):
        raise ValueError("invalid_cursor")
    rowid = int(rowid_part)
    if rowid <= 0 or rowid > MAX_SQLITE_INT:
        raise ValueError("invalid_cursor")
    try:
        datetime.fromisoformat(created_part.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid_cursor") from exc
    return created_part, rowid


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


@dataclass
class TaskRecord:
    task_id: str
    project_id: str
    idempotency_key: str
    engine: str
    status: str  # queued, running, completed, failed, canceled
    created_at: str
    updated_at: str
    duration_seconds: float = 0.0
    model: str | None = None
    prompt_preview: str | None = None
    request_params: dict[str, Any] = field(default_factory=dict)
    artifact_id: str | None = None
    error: str | None = None
    phase: str | None = None
    execution_started_at: str | None = field(default=None, repr=False, compare=False)
    order_id: str | None = None
    sort_rowid: int | None = field(default=None, repr=False, compare=False)

    @property
    def sort_cursor(self) -> str | None:
        if self.sort_rowid is not None and self.created_at:
            return f"{self.sort_rowid}:{self.created_at}"
        return None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("sort_rowid", None)
        if self.engine == "midjourney":
            data["metadata"] = self.request_params.get("metadata", {})
        custom_title = (self.request_params or {}).get("title")
        data["title"] = str(custom_title).strip() if custom_title else (self.prompt_preview or "")
        return data

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> TaskRecord:
        params_str = row["request_params"] or "{}"
        try:
            params = json.loads(params_str)
        except Exception:
            params = {}
        row_keys = row.keys()
        raw_rowid = row["_rowid"] if "_rowid" in row_keys else None

        return cls(
            task_id=row["task_id"],
            project_id=row["project_id"],
            idempotency_key=row["idempotency_key"],
            engine=row["engine"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            duration_seconds=float(row["duration_seconds"] or 0.0),
            model=row["model"],
            prompt_preview=row["prompt_preview"],
            request_params=params,
            artifact_id=row["artifact_id"],
            error=row["error"],
            phase=row["phase"] if "phase" in row_keys else None,
            execution_started_at=row["execution_started_at"] if "execution_started_at" in row_keys else None,
            order_id=row["order_id"] if "order_id" in row_keys else None,
            sort_rowid=int(raw_rowid) if raw_rowid is not None else None,
        )


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS image_original_cache (
    task_id TEXT NOT NULL, idx INTEGER NOT NULL, call_id TEXT NOT NULL,
    sha256 TEXT NOT NULL, mime TEXT NOT NULL, total INTEGER NOT NULL,
    PRIMARY KEY(task_id, idx)
);

CREATE TABLE IF NOT EXISTS comfyui_originals (
    task_id TEXT PRIMARY KEY, remote_task_id TEXT NOT NULL, sha256 TEXT NOT NULL,
    store_id TEXT NOT NULL, artifact_id TEXT NOT NULL, version_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS image_originals (
    task_id TEXT NOT NULL, idx INTEGER NOT NULL, sha256 TEXT NOT NULL,
    write_id TEXT NOT NULL, upload_id TEXT, put_started INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(task_id, idx)
);

CREATE TABLE IF NOT EXISTS image_corrections (
    task_id TEXT NOT NULL, idx INTEGER NOT NULL, operation_id TEXT NOT NULL,
    project_id TEXT NOT NULL, organization_id TEXT NOT NULL, user_id TEXT NOT NULL,
    source_id TEXT NOT NULL, source_sha256 TEXT NOT NULL, method TEXT NOT NULL,
    sha256 TEXT NOT NULL, write_id TEXT NOT NULL, upload_id TEXT, put_started INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(task_id, idx), UNIQUE(task_id, operation_id)
);

CREATE TABLE IF NOT EXISTS image_order_sets (
    project_id TEXT NOT NULL, request_key TEXT NOT NULL, order_id TEXT UNIQUE NOT NULL,
    digest TEXT NOT NULL, session_id TEXT NOT NULL, total INTEGER NOT NULL,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (project_id, request_key)
);
CREATE TABLE IF NOT EXISTS image_order_checks (
    task_id TEXT NOT NULL, output_index INTEGER NOT NULL, digest TEXT NOT NULL,
    operation_id TEXT NOT NULL, event TEXT NOT NULL,
    PRIMARY KEY (task_id, operation_id)
);

CREATE TABLE IF NOT EXISTS image_order_actions (
    task_id TEXT NOT NULL, operation_id TEXT NOT NULL, kind TEXT NOT NULL,
    PRIMARY KEY (task_id, operation_id)
);

CREATE TABLE IF NOT EXISTS task_outputs (
    task_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    output_index INTEGER NOT NULL CHECK(output_index >= 0),
    artifact_id TEXT NOT NULL,
    channel_call_id TEXT,
    sha256 TEXT NOT NULL DEFAULT '',
    media_type TEXT NOT NULL DEFAULT '',
    width INTEGER,
    height INTEGER,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'committed' CHECK(state IN ('pending', 'committed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(task_id, output_index),
    UNIQUE(artifact_id)
);
CREATE INDEX IF NOT EXISTS idx_task_outputs_artifact ON task_outputs(artifact_id);
CREATE INDEX IF NOT EXISTS idx_task_outputs_project ON task_outputs(project_id);
CREATE TABLE IF NOT EXISTS moss_video_archives (
    organization_id TEXT NOT NULL, user_id TEXT NOT NULL, project_id TEXT NOT NULL,
    task_id TEXT NOT NULL, artifact_id TEXT NOT NULL, sha256 TEXT NOT NULL,
    write_id TEXT NOT NULL UNIQUE, content_ref TEXT,
    PRIMARY KEY(organization_id, user_id, project_id, task_id)
);
CREATE TABLE IF NOT EXISTS muse_image_specs (
    task_id TEXT NOT NULL, output_index INTEGER NOT NULL,
    sha256 TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    orientation INTEGER NOT NULL CHECK(orientation BETWEEN 1 AND 8),
    aspect_ratio TEXT NOT NULL, PRIMARY KEY(task_id, output_index)
);
CREATE TABLE IF NOT EXISTS image_station_outputs (
    task_id TEXT NOT NULL, idx INTEGER NOT NULL, project_id TEXT NOT NULL,
    organization_id TEXT NOT NULL, user_id TEXT NOT NULL,
    sha256 TEXT NOT NULL, size INTEGER NOT NULL, mime TEXT NOT NULL,
    content_ref TEXT NOT NULL, filename TEXT NOT NULL, PRIMARY KEY(task_id, idx)
);
CREATE TABLE IF NOT EXISTS moss_upload_attempts (
    write_id TEXT PRIMARY KEY, upload_id TEXT NOT NULL, artifact_id TEXT NOT NULL, version_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS channel_output_receipts (
    task_id TEXT NOT NULL,
    candidate_index INTEGER NOT NULL CHECK(candidate_index BETWEEN 0 AND 3),
    channel_call_id TEXT NOT NULL,
    channel_index INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    mime TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    write_id TEXT NOT NULL UNIQUE,
    upload_id TEXT,
    artifact_id TEXT,
    content_ref TEXT,
    state TEXT NOT NULL CHECK(state IN ('pending','uploaded','committed')),
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(task_id, candidate_index)
);
CREATE TABLE IF NOT EXISTS validation_quota (
    config_digest TEXT NOT NULL,
    capability_id TEXT NOT NULL,
    used INTEGER NOT NULL,
    max_calls INTEGER NOT NULL,
    PRIMARY KEY(config_digest, capability_id)
);
CREATE TABLE IF NOT EXISTS validation_admissions (
    task_id TEXT PRIMARY KEY,
    config_digest TEXT NOT NULL,
    capability_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    engine TEXT NOT NULL,
    model TEXT,
    prompt_preview TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    duration_seconds REAL DEFAULT 0.0,
    request_params TEXT NOT NULL,
    artifact_id TEXT,
    error TEXT,
    UNIQUE(project_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_tasks_project ON tasks(project_id);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_tasks_engine ON tasks(engine);
CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at DESC);
CREATE TABLE IF NOT EXISTS upgrade_admission (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    operation_id TEXT NOT NULL,
    phase TEXT NOT NULL CHECK (phase IN ('draining', 'held', 'expired')),
    deadline REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS upgrade_admission_outcomes (
    operation_id TEXT PRIMARY KEY,
    phase TEXT NOT NULL CHECK (phase IN ('released', 'expired'))
);
CREATE TABLE IF NOT EXISTS image_execution_activity (
    activity_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('batch', 'faceswap', 'worker')),
    task_id TEXT,
    owner TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_image_execution_task ON image_execution_activity(task_id);
CREATE TABLE IF NOT EXISTS face_request_recovery (
    request_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    request_data TEXT NOT NULL,
    owner TEXT NOT NULL,
    binding TEXT NOT NULL DEFAULT '',
    recoverable INTEGER NOT NULL DEFAULT 0,
    result TEXT
);
"""


_INIT_LOCKS_GUARD = threading.Lock()
_INIT_LOCKS: dict[str, threading.RLock] = {}
_READY_DB_PATHS: set[str] = set()
_DDL_INIT_COUNT = 0
_ACTIVITY_OWNER = uuid.uuid4().hex


def _init_lock_for(db_path: Path) -> threading.RLock:
    key = str(db_path.resolve())
    with _INIT_LOCKS_GUARD:
        lock = _INIT_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _INIT_LOCKS[key] = lock
        return lock


def reset_ready_cache(db_path: Path | None = None) -> None:
    with _INIT_LOCKS_GUARD:
        if db_path is None:
            _READY_DB_PATHS.clear()
        else:
            _READY_DB_PATHS.discard(str(db_path.resolve()))


_RETAINED_FAILED_ORDER_PHASES = frozenset({
    "collection_failed",
    "collecting",
    "submitting",
    "submission_unknown",
})


def is_generation_order_retained(
    *,
    order_id: str | None,
    status: str | None,
    phase: str | None = None,
    error: str | None = None,
    artifact_id: str | None = None,
    request_params: dict[str, Any] | None = None,
    has_outputs: bool = False,
    has_receipts: bool = False,
) -> bool:
    """Return True when an image task's generation order must be retained against deletion.

    Midjourney returns a receipt before channel admission. Even a rejection
    needs its original row for lookup and idempotent replay.
    """
    if not order_id:
        return False
    if status != "failed":
        return True
    if artifact_id or has_outputs or has_receipts:
        return True
    if phase in _RETAINED_FAILED_ORDER_PHASES:
        return True
    err = str(error or "")
    if err.startswith("artifact_partial:") or err == "partial_persistence":
        return True
    if isinstance(request_params, dict) and (
        request_params.get("order_set") or request_params.get("channel_runtime") == "midjourney-channel-v1"
    ):
        return True
    return False


class TaskStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._waiters_lock = threading.Lock()
        self._channel_lock = threading.RLock()
        self._channel_users = 0
        self._idle_connection: sqlite3.Connection | None = None
        self._waiters: dict[str, list[tuple[Any, Any]]] = {}
        self._any_waiters: list[tuple[Any, Any]] = []

    def subscribe(self, task_id: str, loop: Any, event: Any) -> None:
        with self._waiters_lock:
            self._waiters.setdefault(task_id, []).append((loop, event))

    def unsubscribe(self, task_id: str, event: Any) -> None:
        with self._waiters_lock:
            waiters = self._waiters.get(task_id)
            if not waiters:
                return
            remaining = [(lp, ev) for lp, ev in waiters if ev is not event]
            if remaining:
                self._waiters[task_id] = remaining
            else:
                self._waiters.pop(task_id, None)

    def subscribe_any(self, loop: Any, event: Any) -> None:
        with self._waiters_lock:
            self._any_waiters.append((loop, event))

    def unsubscribe_any(self, event: Any) -> None:
        with self._waiters_lock:
            self._any_waiters = [(lp, ev) for lp, ev in self._any_waiters if ev is not event]

    def notify_task_updated(self, task_id: str) -> None:
        with self._waiters_lock:
            waiters = list(self._waiters.get(task_id, ())) + list(self._any_waiters)
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass

    @classmethod
    def from_environment(cls) -> TaskStore:
        root = Path(os.environ.get("IMAGE_ARTIFACT_ROOT", "/data/projects"))
        return cls(db_path=root / "tasks.db")

    def _get_conn(self) -> sqlite3.Connection:
        return self._open_connection(ClosingConnection)

    def _open_connection(self, factory) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            factory=factory,
        )
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def channel_session(self):
        """Retain at most one idle connection while channel jobs overlap."""
        with self._channel_lock:
            self._channel_users += 1
        try:
            yield
        finally:
            with self._channel_lock:
                self._channel_users -= 1
                if not self._channel_users and self._idle_connection is not None:
                    conn, self._idle_connection = self._idle_connection, None
                    conn.close()

    @contextmanager
    def short_transaction(self):
        """Only for short SQL operations. Never hold across provider or file I/O."""
        with self._channel_lock:
            if self._channel_users:
                conn, self._idle_connection = self._idle_connection, None
                if conn is None:
                    conn = self._open_connection(sqlite3.Connection)
                try:
                    with conn:
                        yield conn
                    # Nested operations borrow a separate connection.
                    if self._idle_connection is None and not conn.in_transaction:
                        self._idle_connection = conn
                        conn = None
                finally:
                    if conn is not None:
                        conn.close()
                return
        with self._get_conn() as conn:
            yield conn

    def ensure_ready(self) -> None:
        global _DDL_INIT_COUNT
        key = str(self.db_path.resolve())
        if key in _READY_DB_PATHS and self.db_path.exists():
            return
        from .content_rating import CONTENT_RATING_SCHEMA_SQL
        with _init_lock_for(self.db_path):
            if key in _READY_DB_PATHS and self.db_path.exists():
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._get_conn()
            try:
                conn.isolation_level = None
                conn.execute("PRAGMA busy_timeout=30000;")
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.executescript(SCHEMA_SQL)
                conn.execute("""CREATE TABLE IF NOT EXISTS flow_results (
                    task_id TEXT PRIMARY KEY, call_id TEXT NOT NULL, sha256 TEXT,
                    write_id TEXT, upload_id TEXT)""")
                conn.executescript(CONTENT_RATING_SCHEMA_SQL)
                columns = {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
                required = ("phase", "execution_started_at", "order_id", "order_digest")
                if not set(required).issubset(columns):
                    conn.execute("BEGIN IMMEDIATE")
                    # Recheck after acquiring the lock: another initializer may
                    # have migrated already. Ordinary reads need no write lock.
                    columns = {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
                    for column in required:
                        if column not in columns:
                            conn.execute(f"ALTER TABLE tasks ADD COLUMN {column} TEXT")
                    conn.commit()
                conn.execute("CREATE INDEX IF NOT EXISTS tasks_order ON tasks(project_id, order_id)")
                with _INIT_LOCKS_GUARD:
                    _READY_DB_PATHS.add(key)
                    _DDL_INIT_COUNT += 1
            finally:
                conn.close()

    @staticmethod
    def _check_admission(conn: sqlite3.Connection, batch_id: str | None = None) -> None:
        if batch_id is not None:
            if conn.execute(
                "SELECT 1 FROM image_execution_activity WHERE activity_id = ? AND kind = 'batch'", (batch_id,)
            ).fetchone():
                return
            raise TaskAdmissionClosed()
        if conn.execute(
            "SELECT 1 FROM upgrade_admission WHERE phase = 'held' OR (phase = 'draining' AND deadline > ?)",
            (time.time(),),
        ).fetchone():
            raise TaskAdmissionClosed()

    def begin_activity(self, kind: str, *, track_face_request: bool = False) -> str:
        self.ensure_ready()
        activity_id = uuid.uuid4().hex
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_admission(conn)
            conn.execute("INSERT INTO image_execution_activity VALUES (?, ?, NULL, ?)",
                         (activity_id, kind, _ACTIVITY_OWNER))
            if track_face_request:
                conn.execute("INSERT INTO face_request_recovery (request_id,project_id,request_data,owner) "
                             "VALUES (?, '', '{}', ?)", (activity_id, _ACTIVITY_OWNER))
        return activity_id

    def begin_named_face_request(self, request_id: str, project_id: str, binding: str) -> bool:
        self.ensure_ready()
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute("SELECT project_id,binding FROM face_request_recovery WHERE request_id=?",
                                    (request_id,)).fetchone()
            if previous:
                if previous["binding"] != binding or previous["project_id"] != project_id:
                    raise TaskConflict("facefusion_request_conflict")
                return False
            self._check_admission(conn)
            conn.execute("INSERT INTO image_execution_activity VALUES (?, 'faceswap', NULL, ?)",
                         (request_id, _ACTIVITY_OWNER))
            conn.execute("INSERT INTO face_request_recovery (request_id,project_id,request_data,owner,binding) "
                         "VALUES (?, ?, '{}', ?, ?)", (request_id, project_id, _ACTIVITY_OWNER, binding))
        return True

    @contextmanager
    def execution_owner(self):
        self.ensure_ready()
        with self.db_path.with_name("image-execution.lock").open("a") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self._get_conn() as conn:
                conn.execute("""
                    DELETE FROM image_execution_activity WHERE owner != ? AND (
                        kind = 'batch' OR (kind = 'worker' AND EXISTS (
                            SELECT 1 FROM tasks
                            WHERE tasks.task_id = image_execution_activity.task_id AND status = 'completed'
                        ))
                    )
                """, (_ACTIVITY_OWNER,))
                conn.execute("UPDATE face_request_recovery SET recoverable=1 WHERE owner!=? AND result IS NULL",
                             (_ACTIVITY_OWNER,))
                conn.execute("""
                    DELETE FROM image_execution_activity WHERE activity_id IN (
                        SELECT request_id FROM face_request_recovery WHERE owner!=? AND request_data='{}'
                    )
                """, (_ACTIVITY_OWNER,))
                conn.execute("DELETE FROM face_request_recovery WHERE owner!=? AND request_data='{}' AND binding=''",
                             (_ACTIVITY_OWNER,))
                conn.execute("""UPDATE face_request_recovery
                    SET result=json_object('request_id',request_id,'status','failed','error','request_not_accepted')
                    WHERE owner!=? AND request_data='{}' AND result IS NULL""", (_ACTIVITY_OWNER,))
            yield

    def finish_activity(self, activity_id: str) -> None:
        with self.short_transaction() as conn:
            conn.execute("DELETE FROM image_execution_activity WHERE activity_id = ?", (activity_id,))

    def record_face_request(self, request_id: str, project_id: str, data: dict) -> None:
        with self._get_conn() as conn:
            updated = conn.execute(
                "UPDATE face_request_recovery SET project_id=?,request_data=? "
                "WHERE request_id=? AND request_data='{}' AND owner=? AND project_id IN ('',?)",
                (project_id, json.dumps(data), request_id, _ACTIVITY_OWNER, project_id),
            )
            if updated.rowcount != 1:
                raise ValueError("facefusion_request_state_changed")

    def discard_unsubmitted_face(self, request_id: str) -> None:
        with self._get_conn() as conn:
            deleted = conn.execute(
                "DELETE FROM face_request_recovery WHERE request_id=? AND request_data='{}'", (request_id,),
            )
            if deleted.rowcount == 1:
                conn.execute("DELETE FROM image_execution_activity WHERE activity_id=?", (request_id,))

    def enable_face_recovery(self, request_id: str) -> None:
        with self._get_conn() as conn:
            conn.execute("UPDATE face_request_recovery SET recoverable=1 WHERE request_id=?", (request_id,))

    def get_face_request(self, request_id: str) -> dict | None:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM face_request_recovery WHERE request_id=?", (request_id,)).fetchone()
        if not row:
            return None
        return {"request_id": request_id, "project_id": row["project_id"],
                "request_data": json.loads(row["request_data"]),
                "recoverable": bool(row["recoverable"]),
                "result": json.loads(row["result"]) if row["result"] else None}

    def pending_face_requests(self) -> list[str]:
        with self._get_conn() as conn:
            return [row[0] for row in conn.execute(
                "SELECT request_id FROM face_request_recovery WHERE result IS NULL AND recoverable=1 ORDER BY rowid",
            )]

    def settle_face_request(self, request_id: str, result: dict, *, local_actor=None) -> dict:
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if local_actor:
                context = {"artifact_id": result["artifact"]["artifact_id"], "actor": local_actor}
                change = conn.execute(
                    "UPDATE face_request_recovery SET project_id=?,request_data=? "
                    "WHERE request_id=? AND request_data='{}' AND owner=? AND result IS NULL",
                    (result["project_id"], json.dumps(context), request_id, _ACTIVITY_OWNER))
                if change.rowcount != 1:
                    raise ValueError("facefusion_request_state_changed")
            conn.execute("UPDATE face_request_recovery SET result=? WHERE request_id=? AND result IS NULL",
                         (json.dumps(result), request_id))
            row = conn.execute("SELECT result FROM face_request_recovery WHERE request_id=?", (request_id,)).fetchone()
            conn.execute("DELETE FROM image_execution_activity WHERE activity_id=?", (request_id,))
        return json.loads(row[0]) if row else result

    def finish_task_recovery(self, activity_id: str, task_id: str) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM image_execution_activity WHERE activity_id = ?", (activity_id,))
            conn.execute("""
                DELETE FROM image_execution_activity WHERE kind='worker' AND owner != ? AND task_id=? AND EXISTS (
                    SELECT 1 FROM tasks WHERE task_id=? AND status IN ('completed', 'failed', 'canceled')
                )
            """, (_ACTIVITY_OWNER, task_id, task_id))

    def begin_task_recovery(self, task_id: str) -> str | None:
        activity_id = uuid.uuid4().hex
        with self._get_conn() as conn:
            result = conn.execute(
                "INSERT INTO image_execution_activity SELECT ?, 'worker', task_id, ? FROM tasks "
                "WHERE task_id=? AND status='running' AND NOT EXISTS "
                "(SELECT 1 FROM upgrade_admission WHERE phase='held')",
                (activity_id, _ACTIVITY_OWNER, task_id),
            )
        return activity_id if result.rowcount else None

    def upgrade_admission(self, operation_id: str, *, release: bool = False) -> dict[str, Any]:
        self.ensure_ready()
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            owner = conn.execute("SELECT operation_id, phase, deadline FROM upgrade_admission WHERE singleton = 1").fetchone()
            outcome = conn.execute("SELECT phase FROM upgrade_admission_outcomes WHERE operation_id = ?", (operation_id,)).fetchone()
            if release:
                if outcome is not None and outcome["phase"] == "released":
                    return {"phase": "open"}
                if owner is None or owner["operation_id"] != operation_id or owner["phase"] != "held":
                    return {"phase": "conflict"}
                conn.execute("DELETE FROM upgrade_admission WHERE singleton = 1")
                conn.execute("INSERT INTO upgrade_admission_outcomes VALUES (?, 'released')", (operation_id,))
                return {"phase": "open"}

            if outcome is not None:
                return {"phase": outcome["phase"]}
            if owner is not None and owner["phase"] == "draining" and owner["deadline"] <= now:
                conn.execute("INSERT INTO upgrade_admission_outcomes VALUES (?, 'expired')", (owner["operation_id"],))
                conn.execute("UPDATE upgrade_admission SET phase = 'expired' WHERE singleton = 1")
                owner = dict(owner, phase="expired")
            if owner is not None and owner["operation_id"] == operation_id and owner["phase"] == "expired":
                return {"phase": "expired"}
            if owner is None or owner["phase"] == "expired":
                conn.execute("INSERT OR REPLACE INTO upgrade_admission VALUES (1, ?, 'draining', ?)",
                             (operation_id, now + UPGRADE_DRAIN_TIMEOUT_SECONDS))
            elif owner["operation_id"] != operation_id:
                return {"phase": "conflict"}

            counts = dict(conn.execute("SELECT status, COUNT(*) FROM tasks WHERE status IN ('queued', 'running') GROUP BY status"))
            queued, running = counts.get("queued", 0), counts.get("running", 0)
            running += conn.execute("""
                SELECT COUNT(*) FROM image_execution_activity AS activity
                WHERE NOT EXISTS (
                    SELECT 1 FROM tasks WHERE task_id = activity.task_id AND status = 'running'
                )
            """).fetchone()[0]
            if queued or running:
                return {"phase": "draining", "queued": queued, "running": running}
            conn.execute("UPDATE upgrade_admission SET phase = 'held' WHERE singleton = 1")
            return {"phase": "held", "queued": 0, "running": 0}

    def open_set(self, project_id, key, intent, batch):
        from .project_paths import validate_project_id
        validate_project_id(project_id)
        self.ensure_ready()
        digest = self._intent_digest(intent)
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_admission(conn, batch)
            row = conn.execute("SELECT * FROM image_order_sets WHERE project_id=? AND request_key=?",
                               (project_id, key)).fetchone()
            if row:
                if row["digest"] != digest:
                    # Old sets stored only a digest. Use the original first turn as evidence.
                    first = conn.execute(
                        "SELECT request_params FROM tasks WHERE project_id=? AND order_id=? AND idempotency_key=?",
                        (project_id, row["order_id"], f"{key}-01")).fetchone()
                    saved = json.loads(first["request_params"]) if first else {}
                    prior = dict(intent, budget_limit=saved.get("budget_limit"), budget_unit=saved.get("budget_unit"))
                    if ("budget_limit" not in saved or row["digest"] != self._intent_digest(prior)
                            or "budget_limit" in intent or "budget_unit" in intent):
                        raise TaskConflict("idempotency_conflict")
                    return dict(row, historical=True)
                return dict(row)
            if conn.execute("SELECT 1 FROM tasks WHERE project_id=? AND idempotency_key=?", (project_id, key)).fetchone():
                raise TaskConflict("idempotency_conflict")
            total = len(intent["prompts"])
            for idx in range(1, total + 1):
                if conn.execute("SELECT 1 FROM tasks WHERE project_id=? AND idempotency_key=?",
                                (project_id, f"{key}-{idx:02d}")).fetchone():
                    raise TaskConflict("idempotency_conflict")
            order = "image_order_" + uuid.uuid4().hex
            session = intent.get("session_id") or "set-" + uuid.uuid4().hex
            conn.execute("INSERT INTO image_order_sets(project_id,request_key,order_id,digest,session_id,total) "
                         "VALUES(?,?,?,?,?,?)", (project_id, key, order, digest, session, total))
            return dict(order_id=order, session_id=session, total=total, cancel_requested=0)

    def has_order_turn(self, project_id, order_id, key):
        with self._get_conn() as conn:
            return bool(conn.execute("SELECT 1 FROM tasks WHERE project_id=? AND order_id=? AND idempotency_key=?",
                                     (project_id, order_id, key)).fetchone())

    def order_members(self, record):
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM tasks WHERE project_id=? AND order_id=?",
                                (record.project_id, record.order_id)).fetchall()
            return [TaskRecord.from_row(row) for row in rows]

    def cancel_order(self, record):
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            key = (record.project_id, record.order_id)
            conn.execute("UPDATE image_order_sets SET cancel_requested=1 WHERE project_id=? AND order_id=?", key)
            canceled = conn.execute("UPDATE tasks SET status='canceled', phase='canceled', updated_at=? "
                                    "WHERE project_id=? AND order_id=? AND status='queued' AND phase IS NULL "
                                    "RETURNING task_id", (datetime.now(timezone.utc).isoformat(), *key)).fetchall()
        for row in canceled:
            self.notify_task_updated(row["task_id"])
        return self.get(record.task_id)

    def set_canceled(self, order_id):
        with self._get_conn() as conn:
            return bool(conn.execute("SELECT 1 FROM image_order_sets WHERE order_id=? AND cancel_requested=1",
                                     (order_id,)).fetchone())

    def start_collection_recovery(self, task_id, operation_id):
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_admission(conn)
            prior = conn.execute("SELECT kind FROM image_order_actions WHERE task_id=? AND operation_id=?",
                                 (task_id, operation_id)).fetchone()
            if prior:
                if prior["kind"] != "recover":
                    raise TaskConflict("operation_conflict")
                return False
            changed = conn.execute("UPDATE tasks SET phase='collecting',status='running',error=NULL "
                                   "WHERE task_id=? AND order_id IS NOT NULL AND phase='collection_failed'",
                                   (task_id,))
            if not changed.rowcount:
                raise TaskConflict("recovery_unavailable")
            conn.execute("INSERT INTO image_order_actions VALUES(?,?, 'recover')", (task_id, operation_id))
            return True

    def create(
        self,
        project_id: str,
        idempotency_key: str,
        engine: str,
        request_params: dict[str, Any],
        model: str | None = None,
        *,
        batch_id: str | None = None,
    ) -> TaskRecord:
        from .project_paths import validate_project_id
        validate_project_id(project_id)
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        if engine == "grok":
            if not idempotency_key or len(idempotency_key) > 128:
                raise ValueError("idempotency_key_required")
            request_params = dict(request_params)
            request_params["input_digest"] = hashlib.sha256(json.dumps(request_params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        prompt = request_params.get("prompt", "")
        prompt_preview = prompt[:120].strip() if isinstance(prompt, str) else ""

        with self.short_transaction() as conn:
            # Existing idempotency keys can be read while admission is closed.
            # New inserts and the drain snapshot share the same writer lock.
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE project_id = ? AND idempotency_key = ?",
                (project_id, idempotency_key),
            )
            existing = cur.fetchone()
            if existing:
                self._check_request_conflict(existing, engine, request_params, model)
                return TaskRecord.from_row(existing)
            self._check_admission(conn, batch_id)

            parent_key, _, suffix = idempotency_key.rpartition("-")
            if conn.execute("SELECT 1 FROM image_order_sets WHERE project_id=? AND request_key=?",
                            (project_id, idempotency_key)).fetchone():
                raise TaskConflict("idempotency_conflict")
            if parent_key and suffix.isascii() and len(suffix) == 2 and suffix.isdigit():
                parent = conn.execute("SELECT * FROM image_order_sets WHERE project_id=? AND request_key=?",
                                      (project_id, parent_key)).fetchone()
                if parent and 1 <= int(suffix) <= parent["total"] and not request_params.get("order_set"):
                    raise TaskConflict("idempotency_conflict")
            task_id = f"imgtask-{uuid.uuid4().hex[:16]}"
            params_json = json.dumps(request_params, ensure_ascii=False)
            order_id = order_digest = None
            if request_params.get("channel_runtime"):
                if not isinstance(idempotency_key, str) or not idempotency_key.strip():
                    raise ValueError("idempotency_key_required")
                group = request_params.get("order_set")
                if group:
                    saved = conn.execute("SELECT * FROM image_order_sets WHERE project_id=? AND order_id=?",
                                         (project_id, group["order_id"])).fetchone()
                    if (not saved or saved["cancel_requested"] or not 1 <= group["index"] <= saved["total"]
                            or idempotency_key != f"{saved['request_key']}-{group['index']:02d}"
                            or saved["session_id"] != request_params["session_id"]):
                        raise TaskConflict("group_not_admissible")
                    order_id = saved["order_id"]
                else:
                    order_id = "image_order_" + uuid.uuid4().hex
                order_digest = self._intent_digest(request_params)
            try:
                conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, project_id, idempotency_key, engine, model,
                        prompt_preview, status, created_at, updated_at,
                        duration_seconds, request_params, artifact_id, error, order_id, order_digest
                    ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, 0.0, ?, NULL, NULL, ?, ?)
                    """,
                    (
                        task_id,
                        project_id,
                        idempotency_key,
                        engine,
                        model or request_params.get("model"),
                        prompt_preview,
                        now,
                        now,
                        params_json, order_id, order_digest,
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError:
                # 并发冲突时重新查询
                cur = conn.execute(
                    "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE project_id = ? AND idempotency_key = ?",
                    (project_id, idempotency_key),
                )
                row = cur.fetchone()
                if row:
                    self._check_request_conflict(row, engine, request_params, model)
                    return TaskRecord.from_row(row)
                raise

        return self.get(task_id)

    @staticmethod
    def _intent_digest(params):
        raw = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    @staticmethod
    def _check_request_conflict(row, engine, params, model):
        # Runtime metadata and user-edited titles must not change the original intent.
        same = (row["order_digest"] == TaskStore._intent_digest(params) if row["order_digest"]
                else json.loads(row["request_params"]) == params)
        if not same and "budget_limit" not in params and "budget_unit" not in params:
            saved = json.loads(row["request_params"])
            prior = {k: saved[k] for k in ("budget_limit", "budget_unit") if k in saved}
            if prior:
                original = {**params, **prior}
                if engine == "grok":
                    original.pop("input_digest", None)
                    raw = json.dumps(original, sort_keys=True, ensure_ascii=False)
                    original["input_digest"] = hashlib.sha256(raw.encode()).hexdigest()
                same = (row["order_digest"] == TaskStore._intent_digest(original) if row["order_digest"]
                        else saved == original)
        if (engine != row["engine"] or not same
                or row["model"] != (model or params.get("model"))):
            raise TaskConflict("idempotency_conflict")

    def try_claim_task(
        self,
        task_id: str,
        *,
        activity_id: str | None = None,
        engine: str | None = None,
        max_inflight: int | None = None,
    ) -> str:
        """Atomically claim a queued task, enforcing optional per-engine inflight cap.

        Returns:
            "claimed": task transitioned queued -> running.
            "capacity_full": engine already has >= max_inflight active running tasks; task stays queued.
            "skipped": task does not exist or is no longer queued.
        """
        with self.short_transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, engine FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if not row or row["engine"] == "muse" or row["status"] != "queued":
                return "skipped"
            if max_inflight is not None:
                target_engine = (engine or row["engine"] or "").lower()
                active = conn.execute(
                    "SELECT COUNT(*) FROM tasks WHERE LOWER(engine) = ? AND status = 'running' "
                    "AND COALESCE(phase, '') != 'submission_unknown'",
                    (target_engine,),
                ).fetchone()[0]
                if active >= max(1, int(max_inflight)):
                    return "capacity_full"
            now = datetime.now(timezone.utc).isoformat()
            changed = conn.execute(
                "UPDATE tasks SET status='running', phase=CASE WHEN engine='grok' "
                "AND COALESCE(json_extract(request_params, '$.channel_runtime'), '') != 'grok-channel-v1' "
                "THEN 'submitting' ELSE phase END, updated_at=?, "
                "execution_started_at=COALESCE(execution_started_at, ?) "
                "WHERE task_id=? AND status='queued'",
                (now, now, task_id),
            )
            if changed.rowcount != 1:
                return "skipped"
            if activity_id is not None:
                conn.execute("INSERT INTO image_execution_activity VALUES (?, 'worker', ?, ?)",
                             (activity_id, task_id, _ACTIVITY_OWNER))
            return "claimed"

    def claim_task(self, task_id: str, *, activity_id: str | None = None) -> bool:
        """Only one worker may execute a queued task, across every engine."""
        return self.try_claim_task(task_id, activity_id=activity_id) == "claimed"

    def cancel_unstarted_task(self, task_id: str) -> TaskRecord:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE tasks SET status='canceled', phase='canceled', error='canceled_by_caller', updated_at=? "
                "WHERE task_id=? AND status='queued'",
                (datetime.now(timezone.utc).isoformat(), task_id),
            )
        self.notify_task_updated(task_id)
        return self.get(task_id)

    def channel_intent(self, task_id):
        """Fence concurrent workers before the first outbound generation POST."""
        with self.short_transaction() as conn:
            return conn.execute("UPDATE tasks SET phase='submitting' WHERE task_id=? "
                                "AND status='running' AND phase IS NULL",
                                (task_id,)).rowcount == 1

    def flow_intent(self, task_id):
        with self._get_conn() as conn:
            return conn.execute("UPDATE tasks SET phase='submitting' WHERE task_id=? "
                                "AND status='running' AND phase IS NULL AND engine='google-flow'",
                                (task_id,)).rowcount == 1

    def midjourney_intent(self, task_id, params):
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            changed = conn.execute("UPDATE tasks SET phase='submitting' WHERE task_id=? AND engine='midjourney' AND status='running' AND phase IS NULL", (task_id,))
            if changed.rowcount != 1:
                return False
            if params.get("validation_run"):
                digest, cap, limit = (params[k] for k in ("first_validation_digest", "capability_id", "validation_max_calls"))
                conn.execute("INSERT OR IGNORE INTO validation_quota VALUES (?,?,0,?)", (digest, cap, limit))
                if conn.execute("UPDATE validation_quota SET used=used+1 WHERE config_digest=? AND capability_id=? AND used<max_calls", (digest, cap)).rowcount != 1:
                    raise ValueError("capability_not_supported")
                conn.execute("INSERT INTO validation_admissions VALUES (?,?,?)", (task_id, digest, cap))
            conn.execute("UPDATE tasks SET request_params=? WHERE task_id=?", (json.dumps(params), task_id))
            return True

    def midjourney_rejected(self, task_id):
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM validation_admissions WHERE task_id=?", (task_id,)).fetchone()
            if row:
                conn.execute("UPDATE validation_quota SET used=used-1 WHERE config_digest=? AND capability_id=? AND used>0", (row["config_digest"], row["capability_id"]))
                conn.execute("DELETE FROM validation_admissions WHERE task_id=?", (task_id,))

    def midjourney_account(self, task_id, account_id, locked=False):
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT request_params FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            params = json.loads(row[0])
            if params.get("account_locked") and params.get("account_id") != account_id:
                raise ValueError("channel_account_mismatch")
            params["account_id"] = account_id
            params["account_locked"] = bool(params.get("account_locked") or locked)
            conn.execute("UPDATE tasks SET request_params=? WHERE task_id=?", (json.dumps(params), task_id))

    def pin_station_output(self, task, actor, index, digest, size, mime, ref, filename=""):
        from .providers.comfyui import is_uuid7
        if (set(ref) != {"store_id", "artifact_id", "version_id"}
                or not all(is_uuid7(value) and value == value.strip() for value in ref.values())):
            raise ValueError("artifact_receipt_mismatch")
        encoded = json.dumps(ref, sort_keys=True, separators=(",", ":"))
        values = (task.task_id, index, task.project_id, actor["organization_id"], actor["user_id"],
                  digest, size, mime, encoded, filename)
        with self.short_transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO image_station_outputs VALUES(?,?,?,?,?,?,?,?,?,?)", values)
            row = db.execute("SELECT * FROM image_station_outputs WHERE task_id=? AND idx=?",
                             values[:2]).fetchone()
            if not row or tuple(row) != values:
                raise ValueError("image_archive_mismatch")

    def output_is_archived(self, task, artifact):
        """An existing receipt retires raw legacy reads, regardless of the current caller."""
        self.ensure_ready()
        with self.short_transaction() as db:
            return db.execute(
                "SELECT 1 FROM image_station_outputs WHERE task_id=? AND project_id=? AND sha256=? "
                "UNION ALL SELECT 1 FROM moss_video_archives WHERE task_id=? AND project_id=? "
                "AND artifact_id=? AND content_ref IS NOT NULL LIMIT 1",
                (task.task_id, task.project_id, artifact.sha256,
                 task.task_id, task.project_id, artifact.artifact_id),
            ).fetchone() is not None

    def station_output(self, task, actor, index, *, dashboard_read=False):
        self.ensure_ready()
        with self.short_transaction() as db:
            row = db.execute("SELECT * FROM image_station_outputs WHERE task_id=? AND idx=?",
                             (task.task_id, index)).fetchone()
        if not row:
            return None
        # Only the already-authorized dashboard can read a peer's pinned slot.
        # Upload, recovery and order operations still match the current actor.
        issuer = (task.request_params or {}).get("channel_authority") or {}
        shared = (dashboard_read and task.status == "completed"
                  and issuer.get("organization_id") == row["organization_id"]
                  and issuer.get("user_id") == row["user_id"])
        if (row["project_id"] != task.project_id or row["organization_id"] != actor["organization_id"]
                or not actor.get("user_id") or (row["user_id"] != actor["user_id"] and not shared)):
            raise ValueError("project_access_denied")
        return dict(sha256=row["sha256"], size=row["size"], mime=row["mime"], filename=row["filename"],
                    content_ref=json.loads(row["content_ref"]))

    def mark_moss_attempt(self, write_id, upload_id, artifact_id, version_id):
        values = (write_id, upload_id, artifact_id, version_id)
        with self._get_conn() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute("INSERT OR IGNORE INTO moss_upload_attempts VALUES(?,?,?,?)", values)
            row = db.execute("SELECT * FROM moss_upload_attempts WHERE write_id=?", (write_id,)).fetchone()
            if not row or tuple(row) != values:
                raise ValueError("image_archive_mismatch")
            return changed.rowcount == 1

    def moss_archive_write_id(self, actor, task, sha256):
        # Station deduplicates writes by tenant, subject and write_id.
        from .providers.comfyui import new_uuid7
        self.ensure_ready()
        key = (actor["organization_id"], actor["user_id"], task.project_id, task.task_id)
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT OR IGNORE INTO moss_video_archives VALUES (?,?,?,?,?,?,?,NULL)",
                         (*key, task.artifact_id, sha256, new_uuid7()))
            row = conn.execute("SELECT * FROM moss_video_archives WHERE organization_id=? "
                               "AND user_id=? AND project_id=? AND task_id=?", key).fetchone()
            if not row or row["artifact_id"] != task.artifact_id or row["sha256"] != sha256:
                raise ValueError("image_archive_mismatch")
            return row["write_id"]

    def committed_moss_digest(self, actor, task):
        self.ensure_ready()
        with self._get_conn() as db:
            row = db.execute("SELECT sha256 FROM moss_video_archives WHERE organization_id=? AND user_id=? "
                             "AND project_id=? AND task_id=? AND artifact_id=? AND content_ref IS NOT NULL",
                             (actor["organization_id"], actor["user_id"], task.project_id,
                              task.task_id, task.artifact_id)).fetchone()
        return row["sha256"] if row else None

    def archived_moss_ref(self, actor, task, sha256, *, dashboard_read=False):
        self.ensure_ready()
        issuer = (task.request_params or {}).get("channel_authority") or {}
        user = actor["user_id"]
        if (dashboard_read and user and task.status == "completed"
                and issuer.get("organization_id") == actor["organization_id"] and issuer.get("user_id")):
            user = issuer["user_id"]
        with self._get_conn() as conn:
            row = conn.execute("SELECT content_ref FROM moss_video_archives WHERE organization_id=? "
                               "AND user_id=? AND project_id=? AND task_id=? AND artifact_id=? AND sha256=?",
                               (actor["organization_id"], user, task.project_id,
                                task.task_id, task.artifact_id, sha256)).fetchone()
        return json.loads(row["content_ref"]) if row and row["content_ref"] else None

    def commit_moss_archive(self, write_id, ref):
        # Commit can succeed even when its response is lost. A later response
        # must still resolve to the same immutable version.
        encoded = json.dumps(ref, sort_keys=True, separators=(",", ":"))
        with self._get_conn() as conn:
            updated = conn.execute("UPDATE moss_video_archives SET content_ref=? WHERE write_id=? "
                                   "AND (content_ref IS NULL OR content_ref=?)", (encoded, write_id, encoded))
            if updated.rowcount != 1:
                raise ValueError("image_archive_mismatch")

    def channel_outputs_prepare(self, task_id, call_id, outputs):
        from .providers.comfyui import new_uuid7
        self.ensure_ready()
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT DISTINCT channel_call_id FROM channel_output_receipts WHERE task_id=?", (task_id,)).fetchall()
            if any(row[0] != call_id for row in existing):
                raise ValueError("artifact_identity_mismatch")
            for output in outputs:
                index = output["index"] - 1
                if type(index) is not int or not 0 <= index <= 3:
                    raise ValueError("artifact_identity_mismatch")
                identity = (call_id, index + 1, output["sha256"], output["mime"], output["width"], output["height"])
                conn.execute("INSERT OR IGNORE INTO channel_output_receipts (task_id,candidate_index,channel_call_id,channel_index,sha256,mime,width,height,write_id,state,updated_at) VALUES (?,?,?,?,?,?,?,?,?,'pending',?)", (task_id, index, *identity, new_uuid7(), datetime.now(timezone.utc).isoformat()))
                row = conn.execute("SELECT * FROM channel_output_receipts WHERE task_id=? AND candidate_index=?", (task_id, index)).fetchone()
                if tuple(row[k] for k in ("channel_call_id", "channel_index", "sha256", "mime", "width", "height")) != identity:
                    raise ValueError("artifact_identity_mismatch")

    def channel_output_prepare(self, task_id, call_id, index, output):
        if type(index) is not int or output["index"] != index + 1:
            raise ValueError("artifact_identity_mismatch")
        self.channel_outputs_prepare(task_id, call_id, [output])
        return next(row for row in self.channel_outputs(task_id) if row["candidate_index"] == index)

    def channel_outputs(self, task_id):
        self.ensure_ready()
        with self._get_conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM channel_output_receipts WHERE task_id=? ORDER BY candidate_index", (task_id,))]

    def channel_output_uploaded(self, task_id, index, upload_id):
        with self._get_conn() as conn:
            conn.execute("UPDATE channel_output_receipts SET upload_id=?,state='uploaded',updated_at=CURRENT_TIMESTAMP WHERE task_id=? AND candidate_index=? AND state!='committed'", (upload_id, task_id, index))

    def channel_output_commit(self, task_id, index, artifact_id, content_ref):
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM channel_output_receipts WHERE task_id=? AND candidate_index=?", (task_id, index)).fetchone()
            if not row or (row["state"] == "committed" and (row["artifact_id"] != artifact_id or json.loads(row["content_ref"]) != content_ref)):
                raise ValueError("artifact_identity_mismatch")
            conn.execute("UPDATE channel_output_receipts SET state='committed',artifact_id=?,content_ref=?,updated_at=CURRENT_TIMESTAMP WHERE task_id=? AND candidate_index=? AND state!='committed'", (artifact_id, json.dumps(content_ref), task_id, index))

    def channel_outputs_complete(self, task_id, expected):
        now = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT * FROM channel_output_receipts WHERE task_id=? ORDER BY candidate_index", (task_id,)).fetchall()
            if len(rows) != expected or any(r["state"] != "committed" or r["candidate_index"] != i for i, r in enumerate(rows)):
                raise ValueError("artifact_partial")
            task_row = conn.execute(
                "SELECT request_params, duration_seconds, execution_started_at FROM tasks WHERE task_id=?",
                (task_id,),
            ).fetchone()
            params = json.loads(task_row["request_params"])
            params["metadata"] = dict(extra_artifact_ids=[r["artifact_id"] for r in rows[1:]], candidates=[{k: r[k] for k in ("candidate_index", "artifact_id", "sha256", "width", "height")} for r in rows])
            current_dur = float(task_row["duration_seconds"] or 0.0)
            if not current_dur:
                try:
                    started = datetime.fromisoformat(task_row["execution_started_at"])
                    ended = datetime.fromisoformat(now)
                    if started.utcoffset() is not None and ended >= started:
                        current_dur = (ended - started).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    pass
            conn.execute(
                "UPDATE tasks SET artifact_id=?,status='completed',phase='completed',error='',duration_seconds=?,request_params=?,updated_at=? WHERE task_id=? AND status='running'",
                (rows[0]["artifact_id"], current_dur, json.dumps(params), now, task_id),
            )
        self.notify_task_updated(task_id)

    def record_task_output(
        self,
        *,
        task_id: str,
        project_id: str,
        output_index: int,
        artifact_id: str,
        channel_call_id: str | None = None,
        sha256: str = "",
        media_type: str = "",
        width: int | None = None,
        height: int | None = None,
        size_bytes: int = 0,
        state: str = "committed",
    ) -> bool:
        """Persist one stably indexed output for a running task.

        Returns False without modifying state if the task was deleted or already terminal-frozen.
        """
        if type(output_index) is not int or output_index < 0:
            raise ValueError("invalid_output_index")
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        with self.short_transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            task_row = conn.execute(
                "SELECT status, project_id FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if not task_row:
                return False
            if task_row["status"] in ("completed", "failed", "canceled"):
                return False
            if task_row["project_id"] != project_id:
                raise ValueError("output_project_mismatch")
            conn.execute(
                """
                INSERT INTO task_outputs (
                    task_id, project_id, output_index, artifact_id, channel_call_id,
                    sha256, media_type, width, height, size_bytes, state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, output_index) DO UPDATE SET
                    artifact_id = excluded.artifact_id,
                    channel_call_id = COALESCE(excluded.channel_call_id, task_outputs.channel_call_id),
                    sha256 = excluded.sha256,
                    media_type = excluded.media_type,
                    width = excluded.width,
                    height = excluded.height,
                    size_bytes = excluded.size_bytes,
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (
                    task_id,
                    project_id,
                    output_index,
                    artifact_id,
                    channel_call_id,
                    sha256,
                    media_type,
                    width,
                    height,
                    int(size_bytes or 0),
                    state,
                    now,
                    now,
                ),
            )
            conn.commit()
        return True

    def list_task_outputs(self, task_id: str) -> list[dict[str, Any]]:
        self.ensure_ready()
        with self.short_transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM task_outputs WHERE task_id = ? ORDER BY output_index ASC",
                (task_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_channel_call_meta(self, task_id: str, channel_meta: dict[str, Any]) -> bool:
        """Persist channel call correlation metadata while task is still non-terminal."""
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        with self.short_transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, request_params FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row or row["status"] in ("completed", "failed", "canceled"):
                return False
            try:
                params = json.loads(row["request_params"] or "{}")
            except Exception:
                params = {}
            existing = params.get("channel_result_meta") if isinstance(params.get("channel_result_meta"), dict) else {}
            if (existing.get("channel_call_id") and channel_meta.get("channel_call_id")
                    and existing["channel_call_id"] != channel_meta["channel_call_id"]):
                raise ValueError("channel_call_mismatch")
            merged = dict(existing)
            for k, v in channel_meta.items():
                if v is not None:
                    merged[k] = v
            params["channel_result_meta"] = merged
            conn.execute(
                "UPDATE tasks SET request_params = ?, updated_at = ? WHERE task_id = ? AND status NOT IN ('completed', 'failed', 'canceled')",
                (json.dumps(params, ensure_ascii=False), now, task_id),
            )
            conn.commit()
        return True

    def record_late_diagnostic(self, task_id: str, event: dict[str, Any]) -> bool:
        """Record a bounded diagnostic on an already terminal-frozen task without altering its result."""
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, request_params FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row or row["status"] not in ("completed", "failed", "canceled"):
                return False
            try:
                params = json.loads(row["request_params"] or "{}")
            except Exception:
                params = {}
            diags = params.get("late_diagnostics") if isinstance(params.get("late_diagnostics"), list) else []
            diags.append({**event, "recorded_at": now})
            params["late_diagnostics"] = diags[-20:]
            conn.execute(
                "UPDATE tasks SET request_params = ? WHERE task_id = ?",
                (json.dumps(params, ensure_ascii=False), task_id),
            )
            conn.commit()
        return True

    def complete_channel_task(
        self,
        *,
        task_id: str,
        primary_artifact_id: str,
        extra_artifact_ids: list[str],
        channel_meta: dict[str, Any] | None = None,
    ) -> tuple[str, TaskRecord | None]:
        """Atomically publish a completed multi/single-output channel task.

        Protects against concurrent task deletion and terminal-state mutation:
        - Returns `('deleted', None)` if the task was deleted concurrently.
        - Returns `('frozen', TaskRecord)` after logging a late diagnostic if already terminal.
        - Returns `('completed', TaskRecord)` when transitioned cleanly from running.
        """
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        meta_in = channel_meta if isinstance(channel_meta, dict) else {}
        with self.short_transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row:
                return "deleted", None
            if row["status"] in ("completed", "failed", "canceled"):
                try:
                    params = json.loads(row["request_params"] or "{}")
                except Exception:
                    params = {}
                diags = params.get("late_diagnostics") if isinstance(params.get("late_diagnostics"), list) else []
                diags.append(
                    {
                        "event": "late_completion_ignored",
                        "channel_call_id": meta_in.get("channel_call_id"),
                        "attempted_primary_artifact_id": primary_artifact_id,
                        "recorded_at": now,
                    }
                )
                params["late_diagnostics"] = diags[-20:]
                conn.execute(
                    "UPDATE tasks SET request_params = ? WHERE task_id = ?",
                    (json.dumps(params, ensure_ascii=False), task_id),
                )
                conn.commit()
                frozen_row = conn.execute(
                    "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                return "frozen", TaskRecord.from_row(frozen_row)

            try:
                params = json.loads(row["request_params"] or "{}")
            except Exception:
                params = {}
            existing_ch = params.get("channel_result_meta") if isinstance(params.get("channel_result_meta"), dict) else {}
            merged_ch = dict(existing_ch)
            for k, v in meta_in.items():
                if v is not None:
                    merged_ch[k] = v
            if merged_ch:
                params["channel_result_meta"] = merged_ch
            req_meta = params.get("metadata") if isinstance(params.get("metadata"), dict) else {}
            req_meta = dict(req_meta)
            if extra_artifact_ids:
                req_meta["extra_artifact_ids"] = list(extra_artifact_ids)
            if req_meta:
                params["metadata"] = req_meta
            params.pop("error_code", None)

            current_dur = float(row["duration_seconds"] or 0.0)
            if not current_dur:
                try:
                    started = datetime.fromisoformat(row["execution_started_at"])
                    ended = datetime.fromisoformat(now)
                    if started.utcoffset() is not None and ended >= started:
                        current_dur = (ended - started).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    pass

            conn.execute(
                """
                UPDATE tasks
                SET status = 'completed', phase = 'completed', artifact_id = ?, error = '',
                    duration_seconds = ?, request_params = ?, updated_at = ?
                WHERE task_id = ? AND status = 'running'
                """,
                (
                    primary_artifact_id,
                    current_dur,
                    json.dumps(params, ensure_ascii=False),
                    now,
                    task_id,
                ),
            )
            conn.commit()
            updated_row = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            updated = TaskRecord.from_row(updated_row) if updated_row else None
        if updated is not None:
            self.notify_task_updated(task_id)
        return "completed", updated

    def fail_partial_persistence(
        self,
        *,
        task_id: str,
        channel_meta: dict[str, Any] | None = None,
        detail: str = "",
    ) -> tuple[str, TaskRecord | None]:
        """Mark a running task failed with `error.code=partial_persistence`, keeping committed outputs readable."""
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        meta_in = channel_meta if isinstance(channel_meta, dict) else {}
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row:
                return "deleted", None
            if row["status"] in ("completed", "failed", "canceled"):
                try:
                    params = json.loads(row["request_params"] or "{}")
                except Exception:
                    params = {}
                diags = params.get("late_diagnostics") if isinstance(params.get("late_diagnostics"), list) else []
                diags.append(
                    {
                        "event": "late_partial_failure_ignored",
                        "channel_call_id": meta_in.get("channel_call_id"),
                        "detail": detail[:200],
                        "recorded_at": now,
                    }
                )
                params["late_diagnostics"] = diags[-20:]
                conn.execute(
                    "UPDATE tasks SET request_params = ? WHERE task_id = ?",
                    (json.dumps(params, ensure_ascii=False), task_id),
                )
                conn.commit()
                frozen_row = conn.execute(
                    "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                return "frozen", TaskRecord.from_row(frozen_row)

            try:
                params = json.loads(row["request_params"] or "{}")
            except Exception:
                params = {}
            existing_ch = params.get("channel_result_meta") if isinstance(params.get("channel_result_meta"), dict) else {}
            merged_ch = dict(existing_ch)
            for k, v in meta_in.items():
                if v is not None:
                    merged_ch[k] = v
            if merged_ch:
                params["channel_result_meta"] = merged_ch
            params["error_code"] = "partial_persistence"
            if detail:
                params["partial_persistence_detail"] = detail[:500]

            first_out = conn.execute(
                "SELECT artifact_id FROM task_outputs WHERE task_id = ? AND state = 'committed' ORDER BY output_index ASC LIMIT 1",
                (task_id,),
            ).fetchone()
            keep_artifact = row["artifact_id"] or (first_out["artifact_id"] if first_out else None)

            current_dur = float(row["duration_seconds"] or 0.0)
            if not current_dur:
                try:
                    started = datetime.fromisoformat(row["execution_started_at"])
                    ended = datetime.fromisoformat(now)
                    if started.utcoffset() is not None and ended >= started:
                        current_dur = (ended - started).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    pass

            conn.execute(
                """
                UPDATE tasks
                SET status = 'failed', phase = 'failed', artifact_id = ?, error = 'partial_persistence',
                    duration_seconds = ?, request_params = ?, updated_at = ?
                WHERE task_id = ? AND status = 'running'
                """,
                (
                    keep_artifact,
                    current_dur,
                    json.dumps(params, ensure_ascii=False),
                    now,
                    task_id,
                ),
            )
            conn.commit()
            updated_row = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            updated = TaskRecord.from_row(updated_row) if updated_row else None
        if updated is not None:
            self.notify_task_updated(task_id)
        return "failed", updated

    def flow_call(self, task_id, call_id):
        with self._get_conn() as conn:
            conn.execute("INSERT OR IGNORE INTO flow_results(task_id,call_id) VALUES (?,?)",
                         (task_id, call_id))
            if conn.execute("SELECT call_id FROM flow_results WHERE task_id=?", (task_id,)).fetchone()[0] != call_id:
                raise ValueError("channel_call_mismatch")

    def flow_upload(self, task_id, call_id, digest, upload_id=None):
        from .providers.comfyui import new_uuid7
        with self._get_conn() as conn:
            conn.execute("UPDATE flow_results SET sha256=?,write_id=? WHERE task_id=? AND call_id=? "
                         "AND sha256 IS NULL", (digest, new_uuid7(), task_id, call_id))
            row = conn.execute("SELECT * FROM flow_results WHERE task_id=?", (task_id,)).fetchone()
            if not row or row["call_id"] != call_id or row["sha256"] != digest:
                raise ValueError("artifact_identity_mismatch")
            if upload_id and row["upload_id"] not in (None, upload_id):
                raise ValueError("upload_identity_mismatch")
            if upload_id:
                conn.execute("UPDATE flow_results SET upload_id=? WHERE task_id=?", (upload_id, task_id))
            return row["write_id"], upload_id or row["upload_id"]

    def claim_grok(self, task_id: str) -> bool:
        with self._get_conn() as conn:
            now = datetime.now(timezone.utc).isoformat()
            changed = conn.execute(
                "UPDATE tasks SET status='running', phase='submitting', updated_at=?, "
                "execution_started_at=COALESCE(execution_started_at, ?) "
                "WHERE task_id=? AND status='queued' AND engine='grok'", (now, now, task_id))
            return changed.rowcount == 1

    def get(self, task_id: str) -> TaskRecord:
        self.ensure_ready()
        with self.short_transaction() as conn:
            cur = conn.execute("SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?", (task_id,))
            row = cur.fetchone()
            if not row:
                raise TaskNotFound(f"任务未找到: {task_id}")
            return TaskRecord.from_row(row)

    def find_submission(self, project_id: str, key: str) -> TaskRecord | None:
        """Exact read of the same unique pair used by create; no queue side effects."""
        self.ensure_ready()
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE project_id=? AND idempotency_key=?",
                (project_id, key),
            ).fetchone()
        return TaskRecord.from_row(row) if row else None

    def find_by_artifact_or_task(self, version_id: str) -> TaskRecord | None:
        self.ensure_ready()
        if not version_id:
            return None
        with self._get_conn() as conn:
            cur = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks "
                "WHERE task_id = ? OR artifact_id = ? ORDER BY tasks.created_at DESC, tasks.rowid DESC LIMIT 1",
                (version_id, version_id),
            )
            row = cur.fetchone()
            if row:
                return TaskRecord.from_row(row)
            cur = conn.execute(
                "SELECT t.rowid AS _rowid, t.* FROM task_outputs to2 "
                "JOIN tasks t ON t.task_id = to2.task_id "
                "WHERE to2.artifact_id = ? ORDER BY t.created_at DESC, t.rowid DESC LIMIT 1",
                (version_id,),
            )
            row = cur.fetchone()
            if row:
                return TaskRecord.from_row(row)
            cur = conn.execute(
                "SELECT t.rowid AS _rowid, t.* FROM channel_output_receipts cor "
                "JOIN tasks t ON t.task_id = cor.task_id "
                "WHERE cor.artifact_id = ? ORDER BY t.created_at DESC, t.rowid DESC LIMIT 1",
                (version_id,),
            )
            row = cur.fetchone()
            if row:
                return TaskRecord.from_row(row)
            # Legacy tasks whose extra_artifact_ids or candidates live only in request_params.metadata
            cur = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks "
                "WHERE instr(request_params, ?) > 0 ORDER BY tasks.created_at DESC, tasks.rowid DESC LIMIT 20",
                (version_id,),
            )
            for cand_row in cur.fetchall():
                rec = TaskRecord.from_row(cand_row)
                meta = (rec.request_params or {}).get("metadata")
                if not isinstance(meta, dict):
                    continue
                extra_ids = meta.get("extra_artifact_ids")
                if isinstance(extra_ids, list) and version_id in extra_ids:
                    return rec
                cands = meta.get("candidates")
                if isinstance(cands, list) and any(
                    isinstance(c, dict) and c.get("artifact_id") == version_id for c in cands
                ):
                    return rec
            return None

    def muse_image_specs(self, task_id):
        with self.short_transaction() as conn:
            return {r["output_index"]: dict(r) for r in conn.execute(
                "SELECT * FROM muse_image_specs WHERE task_id=?", (task_id,))}

    def muse_output_count(self, task_id):
        with self.short_transaction() as conn:
            return conn.execute("SELECT COUNT(*) FROM image_station_outputs WHERE task_id=?", (task_id,)).fetchone()[0]

    def sync_muse_history(self, task_id, project):
        """Apply a private receipt projection to the locked original only."""
        self.ensure_ready()
        with self.short_transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if not row or row["engine"] != "muse":
                raise TaskNotFound(task_id)
            change = project(TaskRecord.from_row(row))
            if not change:
                return
            fixed = None
            if len(change) == 3:
                outputs = change[2]
                actor = TaskRecord.from_row(row).request_params["channel_authority"]
                now = datetime.now(timezone.utc).isoformat()
                from .muse import display_specs
                for slot, item in enumerate(outputs):
                    info = item["info"]
                    specs = display_specs(info)
                    conn.execute("""INSERT INTO muse_image_specs
                                 (task_id,output_index,sha256,width,height,orientation,aspect_ratio)
                                 VALUES(?,?,?,?,?,?,?)""",
                                 (task_id, slot, item["sha256"], info["width"], info["height"],
                                  specs["orientation"], specs["aspect_ratio"]))
                    if info["output_count"] != len(outputs):
                        raise ValueError("invalid_output_count")
                    ref = json.dumps(item["content_ref"], sort_keys=True, separators=(",", ":"))
                    conn.execute("""INSERT INTO task_outputs(task_id,project_id,output_index,artifact_id,
                                  sha256,media_type,width,height,size_bytes,state,created_at,updated_at)
                                  VALUES(?,?,?,?,?,?,?,?,?,'committed',?,?)""",
                                 (task_id, row["project_id"], slot, "vfa1_" + item["content_ref"]["version_id"],
                                  item["sha256"], info["mime"], info["width"], info["height"], info["size"], now, now))
                    conn.execute("INSERT INTO image_originals(task_id,idx,sha256,write_id,upload_id,put_started) "
                                 "VALUES(?,?,?,?,?,1)", (task_id, slot, item["sha256"], item["write_id"], item["upload_id"]))
                    conn.execute("INSERT INTO image_station_outputs VALUES(?,?,?,?,?,?,?,?,?,?)",
                                 (task_id, slot, row["project_id"], actor["organization_id"], actor["user_id"],
                                  item["sha256"], info["size"], info["mime"], ref, ""))
                fixed = "vfa1_" + outputs[0]["content_ref"]["version_id"]
            conn.execute("UPDATE tasks SET status=?, phase=?, updated_at=?,artifact_id=COALESCE(?,artifact_id) "
                         "WHERE task_id=?", (*change[:2], datetime.now(timezone.utc).isoformat(), fixed, task_id))
            conn.commit()
        self.notify_task_updated(task_id)

    def update_status(
        self,
        task_id: str,
        status: str,
        artifact_id: str | None = None,
        error: str | None = None,
        duration_seconds: float | None = None,
        phase: str | None = None,
        *,
        expected_status: str | None = None,
        reset_execution_started: bool = False,
    ) -> TaskRecord:
        self.ensure_ready()
        with self.short_transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = datetime.now(timezone.utc).isoformat()
            cur = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
            row = cur.fetchone()
            if not row:
                raise TaskNotFound(f"任务未找到: {task_id}")
            if expected_status is not None and row["status"] != expected_status:
                return TaskRecord.from_row(row)

            current_art = artifact_id if artifact_id is not None else row["artifact_id"]
            current_err = error if error is not None else row["error"]
            current_dur = duration_seconds if duration_seconds is not None else row["duration_seconds"]
            terminal = {"completed", "failed", "canceled"}
            if (duration_seconds is None and status in terminal and row["status"] not in terminal
                    and not current_dur):
                # Includes recovery/collection wait, not supplier execution or GPU use.
                # Never infer a missing start from created_at or mutable updated_at.
                try:
                    started = datetime.fromisoformat(row["execution_started_at"])
                    ended = datetime.fromisoformat(now)
                    if started.utcoffset() is not None and ended >= started:
                        current_dur = (ended - started).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    pass

            if reset_execution_started:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, updated_at = ?, execution_started_at = ?, artifact_id = ?, error = ?, duration_seconds = ?, phase = ?
                    WHERE task_id = ?
                    """,
                    (status, now, now, current_art, current_err, current_dur, phase if phase is not None else row["phase"], task_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, updated_at = ?, artifact_id = ?, error = ?, duration_seconds = ?, phase = ?
                    WHERE task_id = ?
                    """,
                    (status, now, current_art, current_err, current_dur, phase if phase is not None else row["phase"], task_id),
                )
            conn.commit()
            updated_row = conn.execute(
                "SELECT tasks.rowid AS _rowid, tasks.* FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            updated = TaskRecord.from_row(updated_row)

        self.notify_task_updated(task_id)
        return updated

    def list_tasks(
        self,
        project_id: str | None = None,
        engine: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
        include_nsfw: bool = False,
        q: str | None = None,
        before_cursor: tuple[str, int] | None = None,
        scale: int | None = None,
        cleanup_only: bool = False,
        orders_only: bool = False,
        organization_id: str | None = None,
        project_allowed: Callable[[str], bool] | None = None,
        muse_viewer: tuple[str, str] | None = None,
    ) -> tuple[list[TaskRecord], int]:
        self.ensure_ready()
        conditions: list[str] = []
        params: list[Any] = []

        if orders_only:
            conditions.append("order_id IS NOT NULL AND order_id != ''")
        if muse_viewer is not None:
            # Restrict both the count and the cursor page before grouping by project.
            org, user = muse_viewer
            if not org or not user:
                conditions.append("engine != 'muse'")
            else:
                authority = "CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END"
                conditions.append(
                    f"(engine != 'muse' OR (json_extract({authority}, '$.channel_authority.organization_id') = ? "
                    f"AND json_extract({authority}, '$.channel_authority.user_id') = ?))")
                params.extend((org, user))
        if cleanup_only:
            conditions.append("engine != 'muse'")
            conditions.append("(status = 'failed' OR (status = 'running' AND phase IN ('submission_unknown', 'collect_retry')))")
        if project_id:
            conditions.append("project_id = ?")
            params.append(project_id)
        if engine:
            conditions.append("engine = ?")
            params.append(engine)
        if status:
            conditions.append("status = ?")
            params.append(status)
        if scale is not None:
            conditions.append(
                "CAST(json_extract(CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END, '$.scale') AS INTEGER) = ?"
            )
            params.append(int(scale))
        if q and q.strip():
            # instr is a literal substring match, not SQL LIKE wildcard syntax.
            text_fields = ["task_id", "project_id", "prompt_preview",
                           "json_extract(CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END, '$.prompt')",
                           "json_extract(CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END, '$.title')"]
            conditions.append("(" + " OR ".join(f"instr(lower(COALESCE({field}, '')), lower(?)) > 0" for field in text_fields) + ")")
            params.extend([q.strip()] * len(text_fields))
        if not include_nsfw:
            conditions.append(
                "("
                "  (EXISTS (SELECT 1 FROM task_outputs to2 WHERE to2.task_id = tasks.task_id AND to2.state = 'committed') "
                "   AND EXISTS (SELECT 1 FROM task_outputs to3 WHERE to3.task_id = tasks.task_id AND to3.state = 'committed' "
                "               AND NOT EXISTS (SELECT 1 FROM content_ratings cr WHERE cr.version_id = to3.artifact_id AND cr.rating = 'nsfw')))"
                "  OR "
                "  (NOT EXISTS (SELECT 1 FROM task_outputs to4 WHERE to4.task_id = tasks.task_id AND to4.state = 'committed') "
                "   AND NOT EXISTS (SELECT 1 FROM content_ratings cr "
                "                   WHERE (cr.version_id = tasks.artifact_id OR cr.version_id = tasks.task_id) "
                "                   AND cr.rating = 'nsfw'))"
                ")"
            )

        if organization_id:
            # Older tasks have no channel authority. Project access is still
            # required; a recorded organization must also match the caller.
            conditions.append(
                "COALESCE(TRIM(json_extract(CASE WHEN json_valid(request_params) "
                "THEN request_params ELSE '{}' END, '$.channel_authority.organization_id')), '') IN ('', ?)"
            )
            params.append(organization_id)
        if project_allowed is not None:
            # Never hold a database cursor during Project RPCs. Only load the
            # distinct keys, then constrain both counts and pages to the same
            # allowlist. New projects inserted during authorization stay out.
            where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            with self._get_conn() as conn:
                keys = conn.execute(f"SELECT DISTINCT project_id FROM tasks {where}", params).fetchall()
            allowed = [row[0] for row in keys if project_allowed(row[0])]
            if not allowed:
                return [], 0
            conditions.append("project_id IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(allowed))

        where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        page_conditions = list(conditions)
        page_params = list(params)
        effective_offset = offset
        if before_cursor is not None:
            cursor_created_at, cursor_rowid = before_cursor
            page_conditions.append(
                "(tasks.created_at < ? OR (tasks.created_at = ? AND tasks.rowid < ?))"
            )
            page_params.extend([cursor_created_at, cursor_created_at, int(cursor_rowid)])
            effective_offset = 0
        page_where = ("WHERE " + " AND ".join(page_conditions)) if page_conditions else ""

        with self._get_conn() as conn:
            count_cur = conn.execute(f"SELECT COUNT(*) FROM tasks {where_clause}", tuple(params))
            total = count_cur.fetchone()[0]

            query = f"""
                SELECT tasks.rowid AS _rowid, tasks.* FROM tasks
                {page_where}
                ORDER BY tasks.created_at DESC, tasks.rowid DESC
                LIMIT ? OFFSET ?
            """
            page_params.extend([limit, effective_offset])
            cur = conn.execute(query, tuple(page_params))
            records = [TaskRecord.from_row(r) for r in cur.fetchall()]

        return records, total

    def get_stats(self, *, include_nsfw: bool = False) -> dict[str, Any]:
        self.ensure_ready()
        where_clause = (
            ""
            if include_nsfw
            else (
                "WHERE ("
                "  (EXISTS (SELECT 1 FROM task_outputs to2 WHERE to2.task_id = tasks.task_id AND to2.state = 'committed') "
                "   AND EXISTS (SELECT 1 FROM task_outputs to3 WHERE to3.task_id = tasks.task_id AND to3.state = 'committed' "
                "               AND NOT EXISTS (SELECT 1 FROM content_ratings cr WHERE cr.version_id = to3.artifact_id AND cr.rating = 'nsfw')))"
                "  OR "
                "  (NOT EXISTS (SELECT 1 FROM task_outputs to4 WHERE to4.task_id = tasks.task_id AND to4.state = 'committed') "
                "   AND NOT EXISTS (SELECT 1 FROM content_ratings cr "
                "                   WHERE (cr.version_id = tasks.artifact_id OR cr.version_id = tasks.task_id) "
                "                   AND cr.rating = 'nsfw'))"
                ")"
            )
        )
        # This aggregate has no verified owner. Scoped dashboard stats
        # use list_tasks with the authenticated Muse viewer instead.
        where_clause += (" AND " if where_clause else "WHERE ") + "engine != 'muse'"
        with self._get_conn() as conn:
            cur = conn.execute(
                f"""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) as queued,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                    SUM(CASE WHEN status = 'canceled' THEN 1 ELSE 0 END) as canceled,
                    AVG(CASE WHEN status = 'completed' AND duration_seconds > 0
                        AND duration_seconds < 1e999 THEN duration_seconds ELSE NULL END) as avg_duration
                FROM tasks
                {where_clause}
                """
            )
            row = cur.fetchone()
            return {
                "total": row["total"] or 0,
                "queued": row["queued"] or 0,
                "running": row["running"] or 0,
                "completed": row["completed"] or 0,
                "failed": row["failed"] or 0,
                "canceled": row["canceled"] or 0,
                "avg_duration": round(row["avg_duration"] or 0.0, 2),
            }

    def get_sr_status_counts(
        self,
        *,
        project_id: str | None = None,
        scale: int | None = None,
        q: str | None = None,
        include_nsfw: bool = False,
    ) -> dict[str, Any]:
        """Count image-sr tasks by status under the exact same SQL filters as list_tasks."""
        self.ensure_ready()
        conditions: list[str] = ["engine = ?"]
        params: list[Any] = ["image-sr"]
        if project_id:
            conditions.append("project_id = ?")
            params.append(project_id)
        if scale is not None:
            conditions.append(
                "CAST(json_extract(CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END, '$.scale') AS INTEGER) = ?"
            )
            params.append(int(scale))
        if q and q.strip():
            text_fields = [
                "task_id",
                "project_id",
                "prompt_preview",
                "json_extract(CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END, '$.prompt')",
                "json_extract(CASE WHEN json_valid(request_params) THEN request_params ELSE '{}' END, '$.title')",
            ]
            conditions.append(
                "(" + " OR ".join(f"instr(lower(COALESCE({field}, '')), lower(?)) > 0" for field in text_fields) + ")"
            )
            params.extend([q.strip()] * len(text_fields))
        if not include_nsfw:
            conditions.append(
                "("
                "  (EXISTS (SELECT 1 FROM task_outputs to2 WHERE to2.task_id = tasks.task_id AND to2.state = 'committed') "
                "   AND EXISTS (SELECT 1 FROM task_outputs to3 WHERE to3.task_id = tasks.task_id AND to3.state = 'committed' "
                "               AND NOT EXISTS (SELECT 1 FROM content_ratings cr WHERE cr.version_id = to3.artifact_id AND cr.rating = 'nsfw')))"
                "  OR "
                "  (NOT EXISTS (SELECT 1 FROM task_outputs to4 WHERE to4.task_id = tasks.task_id AND to4.state = 'committed') "
                "   AND NOT EXISTS (SELECT 1 FROM content_ratings cr "
                "                   WHERE (cr.version_id = tasks.artifact_id OR cr.version_id = tasks.task_id) "
                "                   AND cr.rating = 'nsfw'))"
                ")"
            )
        where_clause = "WHERE " + " AND ".join(conditions)
        proj_conditions = ["engine = ?"]
        proj_params: list[Any] = ["image-sr"]
        if not include_nsfw:
            proj_conditions.append(
                "NOT EXISTS (SELECT 1 FROM content_ratings cr "
                "WHERE (cr.version_id = tasks.artifact_id OR cr.task_id = tasks.task_id OR cr.version_id = tasks.task_id) "
                "AND cr.rating = 'nsfw')"
            )
        proj_where = "WHERE " + " AND ".join(proj_conditions)
        with self._get_conn() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) as queued,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                    SUM(CASE WHEN status = 'canceled' THEN 1 ELSE 0 END) as canceled
                FROM tasks
                {where_clause}
                """,
                tuple(params),
            ).fetchone()
            proj_rows = conn.execute(
                f"SELECT DISTINCT project_id FROM tasks {proj_where} ORDER BY project_id ASC",
                tuple(proj_params),
            ).fetchall()
        return {
            "total": row["total"] or 0,
            "queued": row["queued"] or 0,
            "running": row["running"] or 0,
            "completed": row["completed"] or 0,
            "failed": row["failed"] or 0,
            "canceled": row["canceled"] or 0,
            "projects": [r["project_id"] for r in proj_rows if r["project_id"]],
        }

    def recover_hanging_tasks(self) -> int:
        """Preserve legacy submissions whose supplier outcome is unknown.

        A restart is not evidence of supplier rejection. These records remain
        running and are never requeued; channel and Grok recovery stay separate.
        Self-hosted moss-image tasks without an artifact are reset to queued so
        get_queued_tasks() re-executes them idempotently.
        """
        self.ensure_ready()
        now = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            conn.execute("UPDATE tasks SET status='failed', phase='collection_failed', "
                         "error='result_collection_failed', updated_at=? "
                         "WHERE engine != 'muse' AND order_id IS NOT NULL AND status='running' AND phase='collecting'", (now,))
            conn.execute(
                """
                UPDATE tasks
                SET status = 'queued',
                    phase = NULL,
                    error = NULL,
                    updated_at = ?
                WHERE status = 'running' AND (engine = 'moss-image' OR (engine IN ('google-flow','midjourney') AND phase IS NULL)) AND artifact_id IS NULL
                """,
                (now,),
            )
            conn.execute("UPDATE tasks SET phase='submission_unknown', error='submission_unknown', "
                         "updated_at=? WHERE engine != 'muse' AND status='running' AND order_id IS NOT NULL AND phase='submitting'", (now,))
            cur = conn.execute(
                """
                UPDATE tasks
                SET phase = 'submission_unknown',
                    error = '服务重启，原调用结果待确认；未重新提交',
                    updated_at = ?
                WHERE status = 'running' AND phase IS NULL AND engine NOT IN ('grok', 'moss-image', 'comfyui', 'muse')
                  AND COALESCE(json_extract(request_params, '$.channel_runtime'), '') NOT IN ('google-channel-v1', 'chatgpt-channel-v1', 'google-flow-channel-v1', 'midjourney-channel-v1')
                """,
                (now,),
            )
            count = cur.rowcount
            conn.commit()
            return count

    def get_queued_tasks(self) -> list[TaskRecord]:
        """获取所有待消费的排队任务。"""
        self.ensure_ready()
        with self._get_conn() as conn:
            cur = conn.execute(
                "SELECT * FROM tasks WHERE status = 'queued' ORDER BY created_at ASC"
            )
            return [TaskRecord.from_row(r) for r in cur.fetchall()]

    def rename_task(self, task_id: str, title: str) -> TaskRecord:
        self.ensure_ready()
        clean_title = str(title or "").strip()[:120]
        if not clean_title:
            raise ValueError("title_required")
        now = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            cur = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
            row = cur.fetchone()
            if not row:
                raise TaskNotFound(f"任务未找到: {task_id}")
            try:
                params = json.loads(row["request_params"] or "{}")
            except Exception:
                params = {}
            params["title"] = clean_title
            conn.execute(
                "UPDATE tasks SET request_params = ?, updated_at = ? WHERE task_id = ?",
                (json.dumps(params, ensure_ascii=False), now, task_id),
            )
            conn.commit()
        return self.get(task_id)

    def delete_task(
        self,
        task_id: str,
        *,
        confirmed_terminal: bool = False,
        extra_artifact_ids: list[str] | None = None,
    ) -> None:
        self.ensure_ready()
        with self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "SELECT engine, status, phase, error, artifact_id, request_params, order_id FROM tasks WHERE task_id = ?",
                (task_id,),
            )
            row = cur.fetchone()
            if not row:
                raise TaskNotFound(f"任务未找到: {task_id}")
            try:
                req_params = json.loads(row["request_params"] or "{}")
            except Exception:
                req_params = {}
            task_output_rows = conn.execute(
                "SELECT artifact_id FROM task_outputs WHERE task_id = ?", (task_id,)
            ).fetchall()
            receipt_rows = conn.execute(
                "SELECT artifact_id FROM channel_output_receipts WHERE task_id = ?", (task_id,)
            ).fetchall()
            if row["engine"] == "muse" or is_generation_order_retained(
                order_id=row["order_id"],
                status=row["status"],
                phase=row["phase"],
                error=row["error"],
                artifact_id=row["artifact_id"],
                request_params=req_params if isinstance(req_params, dict) else {},
                has_outputs=bool(task_output_rows),
                has_receipts=bool(receipt_rows),
            ):
                raise TaskConflict("generation_order_retained")
            if (row["status"] == "running" and not confirmed_terminal) or conn.execute(
                "SELECT 1 FROM image_execution_activity WHERE task_id = ?", (task_id,)
            ).fetchone():
                raise TaskStillExecuting()
            version_ids: set[str] = {task_id}
            if row["artifact_id"]:
                version_ids.add(row["artifact_id"])
            for r in task_output_rows:
                if r["artifact_id"]:
                    version_ids.add(r["artifact_id"])
            for r in receipt_rows:
                if r["artifact_id"]:
                    version_ids.add(r["artifact_id"])
            req_meta = req_params.get("metadata") if isinstance(req_params.get("metadata"), dict) else {}
            for eid in req_meta.get("extra_artifact_ids") or []:
                if isinstance(eid, str) and eid.strip():
                    version_ids.add(eid.strip())
            for cand in req_meta.get("candidates") or []:
                if isinstance(cand, dict) and isinstance(cand.get("artifact_id"), str) and cand["artifact_id"].strip():
                    version_ids.add(cand["artifact_id"].strip())
            for eid in extra_artifact_ids or []:
                if isinstance(eid, str) and eid.strip():
                    version_ids.add(eid.strip())

            conn.execute("DELETE FROM task_outputs WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM channel_output_receipts WHERE task_id=?", (task_id,))
            conn.execute("DELETE FROM tasks WHERE task_id = ?", (task_id,))
            placeholders = ",".join("?" for _ in version_ids)
            conn.execute(
                f"DELETE FROM content_ratings WHERE task_id = ? OR version_id IN ({placeholders})",
                (task_id, *sorted(version_ids)),
            )
            conn.commit()
        self.notify_task_updated(task_id)
