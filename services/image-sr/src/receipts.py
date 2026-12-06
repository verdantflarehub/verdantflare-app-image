"""Durable SQLite receipt store for project-scoped image-sr requests."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid


def compute_params_digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ReceiptStoreChanged(Exception):
    pass


class Receipts:
    def __init__(self, db_path: Path | None = None, expected_id: str | None = None) -> None:
        self.path = Path(db_path or os.environ.get("IMAGE_SR_RECEIPTS_DB", "/data/projects/image/.image-sr-receipts.db"))
        self.expected_id = expected_id

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS requests (
                    receipt_key TEXT PRIMARY KEY,
                    params_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result TEXT
                )"""
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS receipt_store (slot INTEGER PRIMARY KEY, id TEXT NOT NULL)"
            )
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

    def claim(self, receipt_key: str, params_digest: str) -> tuple[bool, str]:
        with self._transaction(write=True) as (connection, store_id):
            inserted = connection.execute(
                "INSERT OR IGNORE INTO requests VALUES (?, ?, 'running', NULL)",
                (receipt_key, params_digest),
            )
            return inserted.rowcount == 1, store_id

    def get(self, receipt_key: str) -> dict | None:
        with self._transaction() as (connection, store_id):
            return self._get(connection, receipt_key, store_id)

    @staticmethod
    def _get(connection: sqlite3.Connection, receipt_key: str, store_id: str) -> dict | None:
        row = connection.execute(
            "SELECT params_digest, status, result FROM requests WHERE receipt_key=?",
            (receipt_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "receipt_key": receipt_key,
            "receipt_store_id": store_id,
            "params_digest": row[0],
            "status": row[1],
            "result": json.loads(row[2]) if row[2] else None,
        }

    def seal_absent(self, receipt_key: str, params_digest: str) -> dict:
        with self._transaction(write=True) as (connection, store_id):
            connection.execute(
                "INSERT OR IGNORE INTO requests VALUES (?, ?, 'sealed', ?)",
                (receipt_key, params_digest, json.dumps({"error_code": "REQUEST_SEALED"})),
            )
            record = self._get(connection, receipt_key, store_id)
            assert record is not None
            return record

    def finish(self, receipt_key: str, status: str, result: dict) -> None:
        with self._transaction(write=True) as (connection, _):
            updated = connection.execute(
                "UPDATE requests SET status=?, result=? WHERE receipt_key=? AND status='running'",
                (status, json.dumps(result), receipt_key),
            )
            if updated.rowcount != 1:
                raise RuntimeError("image_sr_receipt_state_changed")
