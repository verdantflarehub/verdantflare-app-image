"""Durable receipts for tracked, single-execution FaceFusion requests."""

import hashlib
import json
import os
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import uuid


def request_digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ReceiptStoreChanged(Exception):
    pass


class Receipts:
    def __init__(self, expected_id: str | None = None):
        self.path = Path(os.environ.get("FACEFUSION_RECEIPTS_DB", "/data/projects/image/.facefusion-receipts.db"))
        self.expected_id = expected_id

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("""CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY, digest TEXT NOT NULL, status TEXT NOT NULL,
                result TEXT
            )""")
            connection.execute("CREATE TABLE IF NOT EXISTS receipt_store (slot INTEGER PRIMARY KEY, id TEXT NOT NULL)")
            with connection:
                connection.execute("INSERT OR IGNORE INTO receipt_store VALUES (1, ?)", (uuid.uuid4().hex,))
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _transaction(self, *, write: bool = False):
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            store_id = connection.execute("SELECT id FROM receipt_store WHERE slot=1").fetchone()[0]
            if self.expected_id is not None and store_id != self.expected_id:
                raise ReceiptStoreChanged()
            yield connection, store_id

    def identity(self) -> str:
        with self._transaction() as (_, store_id):
            return store_id

    def claim(self, request_id: str, digest: str) -> bool:
        with self._transaction(write=True) as (connection, _):
            inserted = connection.execute(
                "INSERT OR IGNORE INTO requests VALUES (?, ?, 'running', NULL)", (request_id, digest),
            )
            return inserted.rowcount == 1

    def get(self, request_id: str) -> dict | None:
        with self._transaction() as (connection, _):
            return self._get(connection, request_id)

    @staticmethod
    def _get(connection: sqlite3.Connection, request_id: str) -> dict | None:
        row = connection.execute("SELECT digest, status, result FROM requests WHERE request_id=?",
                                 (request_id,)).fetchone()
        if row is None:
            return None
        return {"request_id": request_id, "request_digest": row[0], "status": row[1],
                "result": json.loads(row[2]) if row[2] else None}

    def seal_absent(self, request_id: str, digest: str) -> dict:
        with self._transaction(write=True) as (connection, _):
            connection.execute(
                "INSERT OR IGNORE INTO requests VALUES (?, ?, 'failed', ?)",
                (request_id, digest, json.dumps({"error_code": "request_not_accepted"})),
            )
            return self._get(connection, request_id)

    def finish(self, request_id: str, status: str, result: dict) -> None:
        with self._transaction(write=True) as (connection, _):
            updated = connection.execute(
                "UPDATE requests SET status=?,result=? WHERE request_id=? AND status='running'",
                (status, json.dumps(result), request_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError("facefusion_receipt_state_changed")
