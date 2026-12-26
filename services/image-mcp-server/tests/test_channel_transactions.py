from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

from src.tasks import TaskStore


class ChannelTransactionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TaskStore(Path(tmp.name) / "tasks.db")
        self.store.ensure_ready()
        with self.store._get_conn() as conn:
            conn.execute("CREATE TABLE marks (id INTEGER PRIMARY KEY)")

    def assert_closed(self, conn):
        with self.assertRaises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    def test_visibility_rollback_and_close(self):
        with self.store.channel_session():
            with self.store.short_transaction() as first:
                first.execute("INSERT INTO marks VALUES (1)")
            with self.store._get_conn() as reader:
                self.assertEqual(reader.execute("SELECT COUNT(*) FROM marks").fetchone()[0], 1)
            with self.assertRaisesRegex(ValueError, "abort"):
                with self.store.short_transaction() as second:
                    self.assertIs(second, first)
                    second.execute("INSERT INTO marks VALUES (2)")
                    raise ValueError("abort")
            self.assert_closed(first)
            with self.store.short_transaction() as third:
                self.assertEqual(third.execute("SELECT COUNT(*) FROM marks").fetchone()[0], 1)
        self.assert_closed(third)
        with self.store.short_transaction() as standalone:
            self.assertFalse(standalone.in_transaction)
        self.assert_closed(standalone)

    def test_nested_call_cannot_commit_outer_write(self):
        with self.store.channel_session():
            with self.store.short_transaction() as outer:
                outer.execute("INSERT INTO marks VALUES (1)")
                with self.store.short_transaction() as inner:
                    self.assertIsNot(inner, outer)
                    self.assertEqual(inner.execute("SELECT COUNT(*) FROM marks").fetchone()[0], 0)
                self.assertTrue(outer.in_transaction)
        self.assert_closed(inner)
        self.assert_closed(outer)

    def test_overlapping_workers_have_separate_commits_and_one_last_close(self):
        ready = threading.Barrier(2)
        def worker():
            with self.store.channel_session():
                ready.wait(timeout=5)
                with self.store.short_transaction() as conn:
                    self.assertFalse(conn.in_transaction)
                    conn.execute("INSERT INTO marks VALUES (2)")
                return conn

        with ThreadPoolExecutor(max_workers=1) as pool, self.store.channel_session():
            with self.store.short_transaction() as first:
                first.execute("INSERT INTO marks VALUES (1)")
            future = pool.submit(worker)
            ready.wait(timeout=5)
            self.assertIs(future.result(timeout=5), first)
            with self.store.short_transaction() as last:
                self.assertEqual(last.execute("SELECT COUNT(*) FROM marks").fetchone()[0], 2)
        self.assert_closed(last)

    def test_separate_databases_and_interrupted_session(self):
        other = TaskStore(self.store.db_path.with_name("other.db"))
        other.ensure_ready()
        with other.channel_session():
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                with self.store.channel_session():
                    with self.store.short_transaction() as conn:
                        conn.execute("INSERT INTO marks VALUES (1)")
                    raise RuntimeError("cancel")
            self.assert_closed(conn)
            with other.short_transaction() as isolated:
                self.assertIsNone(isolated.execute("SELECT 1 FROM sqlite_master WHERE name='marks'").fetchone())
        self.assert_closed(isolated)
