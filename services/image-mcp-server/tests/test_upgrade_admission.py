import concurrent.futures
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from src.tasks import TaskAdmissionClosed, TaskStillExecuting, TaskStore
from src.upgrade_admission import internal_upgrade_drain


class UpgradeAdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test-tasks.db"
        self.store = TaskStore(self.path)
        self.operation = str(uuid.uuid4())

    def new_task(self, key):
        return self.store.create("default", key, "codex", {"prompt": "synthetic task"})

    def test_drains_existing_work_and_retains_lock_after_restart(self):
        task = self.new_task("original")
        result = self.store.upgrade_admission(self.operation)
        self.assertEqual(result, {"phase": "draining", "queued": 1, "running": 0})
        self.assertEqual(self.new_task("original").task_id, task.task_id)
        with self.assertRaisesRegex(TaskAdmissionClosed, "image_upgrade_draining"):
            self.new_task("new")
        self.store.update_status(task.task_id, "running")
        self.assertEqual(self.store.upgrade_admission(self.operation)["running"], 1)
        self.store.update_status(task.task_id, "completed", artifact_id="existing-result")
        self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "held")

        self.store = TaskStore(self.path)
        with patch("src.tasks.time.time", return_value=10**10):
            with self.assertRaises(TaskAdmissionClosed):
                self.new_task("after-restart")
            self.assertEqual(self.store.upgrade_admission(str(uuid.uuid4()), release=True)["phase"], "conflict")
            self.assertEqual(self.store.upgrade_admission(self.operation, release=True)["phase"], "open")
            self.assertEqual(self.store.upgrade_admission(self.operation, release=True)["phase"], "open")
            self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "released")
        other_store = TaskStore(self.path.parent / "different.db")
        self.assertEqual(other_store.upgrade_admission(self.operation, release=True)["phase"], "conflict")
        self.assertEqual(self.store.get(task.task_id).artifact_id, "existing-result")
        self.assertEqual(self.new_task("allowed-after-release").status, "queued")

    def test_timeout_reopens_admission_without_touching_original_task(self):
        task = self.new_task("running")
        self.store.update_status(task.task_id, "running", phase="submission_unknown")
        with patch("src.tasks.time.time", return_value=100):
            self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "draining")
        with patch("src.tasks.time.time", return_value=221):
            self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "expired")
            self.assertEqual(self.new_task("available-again").status, "queued")
            self.assertEqual(self.store.upgrade_admission(str(uuid.uuid4()))["phase"], "draining")
            self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "expired")
        self.assertEqual(self.store.get(task.task_id).phase, "submission_unknown")

    def test_concurrent_admission_never_passes_an_empty_snapshot(self):
        for i in range(12):
            operation = str(uuid.uuid4())
            start = threading.Barrier(2)

            def admit():
                start.wait()
                try:
                    return self.new_task(str(i))
                except TaskAdmissionClosed:
                    return None

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(admit)
                start.wait()
                drain = self.store.upgrade_admission(operation)
                accepted = future.result()
            if accepted:
                self.assertEqual(drain, {"phase": "draining", "queued": 1, "running": 0})
                self.assertEqual(self.store.upgrade_admission(operation, release=True)["phase"], "conflict")
                self.store.update_status(accepted.task_id, "completed")
            else:
                self.assertEqual(drain, {"phase": "held", "queued": 0, "running": 0})
            self.assertEqual(self.store.upgrade_admission(operation)["phase"], "held")
            self.assertEqual(self.store.upgrade_admission(operation, release=True)["phase"], "open")

    def test_batch_and_sync_execution_hold_the_gate_between_tasks(self):
        batch = self.store.begin_activity("batch")
        face = self.store.begin_activity("faceswap")
        self.assertEqual(self.store.upgrade_admission(self.operation), {"phase": "draining", "queued": 0, "running": 2})
        with self.assertRaises(TaskAdmissionClosed):
            self.store.begin_activity("faceswap")
        with self.assertRaises(TaskAdmissionClosed):
            self.new_task("outside")
        child = self.store.create("default", "child", "codex", {}, batch_id=batch)
        self.store.update_status(child.task_id, "completed")
        self.store.finish_activity(batch)
        self.assertEqual(self.store.upgrade_admission(self.operation)["running"], 1)
        with self.assertRaises(TaskAdmissionClosed):
            self.store.create("default", "invalid-child", "codex", {}, batch_id=batch)
        self.store.finish_activity(face)
        self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "held")

    def test_delete_and_cancel_cannot_hide_claimed_or_settled_worker(self):
        task = self.new_task("executing")
        self.assertTrue(self.store.claim_task(task.task_id, activity_id="worker"))
        self.assertEqual(self.store.cancel_unstarted_task(task.task_id).status, "running")
        with self.assertRaises(TaskStillExecuting):
            self.store.delete_task(task.task_id)
        self.store.update_status(task.task_id, "completed")
        with self.assertRaises(TaskStillExecuting):
            self.store.delete_task(task.task_id)
        self.assertEqual(self.store.upgrade_admission(self.operation)["running"], 1)
        self.store.finish_activity("worker")
        self.store.delete_task(task.task_id)
        self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "held")

    def test_stale_cancel_cannot_reopen_a_completed_task_after_hold(self):
        task = self.new_task("concurrent-cancel")
        self.assertTrue(self.store.claim_task(task.task_id))
        self.store.update_status(task.task_id, "completed")
        self.assertEqual(self.store.upgrade_admission(self.operation)["phase"], "held")
        current = self.store.update_status(
            task.task_id, "running", phase="canceling", expected_status="running",
        )
        self.assertEqual(current.status, "completed")
        self.assertIsNone(self.store.begin_task_recovery(task.task_id))

    def test_internal_http_requires_its_own_credential_and_bounds_input(self):
        app = Starlette(routes=[Route("/internal/upgrade-drain", internal_upgrade_drain, methods=["POST"])])
        app.state.tasks = self.store
        path = "/internal/upgrade-drain"
        request = {"schema_version": 2, "operation_id": self.operation, "action": "drain"}
        with patch.dict("os.environ", {"IMAGE_MCP_BEARER_TOKEN": "studio-test", "IMAGE_UPGRADE_DRAIN_TOKEN": "runtime-test"}), TestClient(app) as client:
            self.assertEqual(client.post(path, json=request, headers={"Authorization": "Bearer studio-test"}).status_code, 401)
            self.assertEqual(self.new_task("after-denial").status, "queued")
            auth = {"Authorization": "Bearer runtime-test"}
            old = {"operation_id": self.operation, "action": "drain"}
            self.assertEqual(client.post(path, json=old, headers=auth).status_code, 409)
            probe = self.new_task("after-old-protocol")
            self.store.update_status(probe.task_id, "completed")
            self.assertEqual(client.post(path, headers=auth, content="x" * 1025).status_code, 413)
            self.assertEqual(client.post(path, headers=auth, json={**request, "operation_id": "bad-id"}).status_code, 400)
            response = client.post(path, json=request, headers=auth)
            self.assertEqual(response.json(), {"schema_version": 2, "operation_id": self.operation, "phase": "draining", "queued": 1, "running": 0})
