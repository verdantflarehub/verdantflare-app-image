"""Local contract tests. No provider, real Studio or real media."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import httpx
from PIL import Image

from src import server
from src.artifacts import ArtifactStore
from src.channel_authority import CALLER
from src.tasks import TaskStore
from src.imports import ImportStore

PROJECT = "019ac000-1111-7000-8000-000000000001"
ACTOR = dict(organization_id="019ac000-1111-7000-8000-000000000002",
             user_id="019ac000-1111-7000-8000-000000000003")
REF = dict(store_id="019ac000-1111-7000-8000-000000000004", artifact_id="019ac000-1111-7000-8000-000000000005",
           version_id="019ac000-1111-7000-8000-000000000006")


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.tasks = TaskStore(root / "tasks.db")
        self.assets = ArtifactStore(root)
        task = self.tasks.create(PROJECT, "offline-image", "moss-image", {"channel_authority": ACTOR})
        self.buffer = io.BytesIO()
        Image.new("RGB", (1344, 768), (33, 66, 80)).save(self.buffer, "PNG")
        self.img = self.assets.create_from_bytes(
            project_id=PROJECT, filename="moss-image.png", data=self.buffer.getvalue(),
            metadata=dict(task_id=task.task_id, engine="moss-image"))
        self.tasks.update_status(task.task_id, "completed", artifact_id=self.img.artifact_id)
        self.args = dict(project_id=PROJECT, task_id=task.task_id, expected_sha256=self.img.sha256)
        self.requests = []
        self.prepares = []
        self.stored = None
        self.committed = False
        self.lose_response = False
        self.deny = False
        self.mismatch = False
        self.hidden = False
        self.actor = CALLER.set(ACTOR)
        self.addCleanup(CALLER.reset, self.actor)
        self.client = httpx.Client(transport=httpx.MockTransport(self.station))
        self.addCleanup(self.client.close)
        for mock in (patch.dict(os.environ, IMAGE_PROJECT_SERVICE_URL="https://project.test",
                                IMAGE_PROJECT_SERVICE_TOKEN="test", IMAGE_ARTIFACT_SERVICE_URL="https://store.test",
                                IMAGE_ARTIFACT_SERVICE_TOKEN="test"),
                     patch.multiple(server, tasks=self.tasks, artifacts=self.assets, authority_client=self.client),
                     patch.object(server, "_is_task_nsfw", side_effect=lambda *a, **kw: self.hidden)):
            mock.start()
            self.addCleanup(mock.stop)

    def station(self, request):
        self.assertEqual(request.headers["X-User-Id"], ACTOR["user_id"])
        self.assertEqual(request.headers["X-Organization-Id"], ACTOR["organization_id"])
        if request.url.host == "project.test":
            self.assertTrue(json.loads(request.content)["require_write"])
            return httpx.Response(403 if self.deny else 200, json={})
        self.assertEqual(request.url.host, "store.test")
        self.requests.append(request)
        if request.url.path == "/v2/artifacts/media/resolve":
            self.assertEqual(request.headers["x-project-id"], PROJECT)
            self.assertEqual(json.loads(request.content), dict(project_id=PROJECT, artifact_id="vfa1_" + REF["version_id"]))
            return httpx.Response(200, json=self.version)
        if request.method == "GET":
            self.assertEqual(request.url.path, "/v2/artifacts/media/vfa1_" + REF["version_id"] + "/content")
            self.assertFalse(request.url.query)
            self.assertEqual(request.headers["X-Project-Id"], PROJECT)
            return httpx.Response(200, content=self.stored)
        if request.url.path == "/v2/artifacts/uploads":
            self.prepares.append(json.loads(request.content))
            self.assertEqual(self.prepares[-1], self.prepares[0])
            return httpx.Response(200, json=dict(upload_id="019ac000-1111-7000-8000-000000000007",
                 state="committed" if self.committed else "prepared", version_id=REF["version_id"],
                 artifact_id=REF["artifact_id"]))
        if request.method == "PUT":
            self.assertEqual(hashlib.sha256(request.content).hexdigest(), self.prepares[0]["sha256"])
            self.stored = request.content
            return httpx.Response(200)
        self.assertTrue(request.url.path.endswith("/commit"))
        self.assertEqual(self.stored, self.buffer.getvalue())
        self.version = dict(self.prepares[0], **REF, created_by=ACTOR["user_id"],
                            organization_id=ACTOR["organization_id"])
        self.version.pop("write_id")
        self.committed = True
        if self.lose_response:
            raise httpx.ReadTimeout("commit response lost")
        if self.mismatch:
            self.version["sha256"] = "0" * 64
        return httpx.Response(200, json=self.version)

    def archive(self, **change):
        return server.image_archive_for_video(**{**self.args, **change}).structured_content

    def test_mcp_binding_and_native_reference_rejection(self):
        import asyncio
        fixed = self.archive()["artifact_id"]
        with patch.object(server, "imports", ImportStore(self.assets)):
            args = dict(project_id=PROJECT, artifact_id=fixed, purpose="reference")
            reply = asyncio.run(server.mcp.call_tool("image.import", args))
            self.assertEqual(reply.structured_content, dict(status="completed", artifact_id=fixed, purpose="reference"))
            self.assertEqual(json.loads(reply.content[0].text), reply.structured_content)
            args["artifact_id"] = self.img.artifact_id
            denied = asyncio.run(server.mcp.call_tool("image.import", args))
            self.assertTrue(denied.is_error)
            self.assertEqual(sum(r.method == "GET" for r in self.requests), 1)

    def test_missing_and_corrupt_binding_recovers_by_fixed_id(self):
        fixed = self.archive()["artifact_id"]
        imports = ImportStore(self.assets)
        with patch.object(server, "imports", imports):
            for damage in ("missing", "corrupt", None):
                result = imports.bind_station(self.client, ACTOR, lambda: None, PROJECT, "copy.png",
                                              self.img.sha256, fixed)
                asset = self.assets.get(result["artifact"]["artifact_id"], PROJECT)
                path = self.assets.content_path(asset)
                self.assertEqual(path.read_bytes(), self.stored)
                if damage == "missing":
                    path.unlink()
                elif damage == "corrupt":
                    path.write_bytes(b"x"*len(self.stored))
        self.assertEqual(len(self.prepares), 1)
        self.assertEqual(sum(r.method == "GET" for r in self.requests), 3)

    def test_reuse_original_and_rebind_once(self):
        result = self.archive()
        self.assertEqual(result["artifact_id"], "vfa1_" + REF["version_id"])
        writes = len(self.requests)
        self.assertEqual(self.archive(), result)
        self.assertEqual([r.url.path for r in self.requests[writes:]], ["/v2/artifacts/media/resolve"])
        writes = len(self.requests)
        args = dict(project_id=PROJECT, artifact_id=result["artifact_id"], purpose="source")
        with patch.object(server, "imports", ImportStore(self.assets)):
            first = server.image_import(**args).structured_content
            second = server.image_import(**dict(args, purpose="mask")).structured_content
            self.assertEqual(first, dict(status="completed", artifact_id=result["artifact_id"], purpose="source"))
            self.assertEqual(second, dict(first, purpose="mask"))
            self.assertEqual([r.method for r in self.requests[writes:]], ["POST", "GET", "POST"])
            self.version["source"]["project_id"] = "other"
            self.assertIn("error", server.image_import(**args).structured_content)
            self.deny = True
            self.assertIn("error", server.image_import(**args).structured_content)
            self.assertEqual(sum(r.method == "GET" for r in self.requests), 1)

    def test_result_is_read_only_and_requires_current_station_receipt(self):
        import asyncio
        args = dict(task_id=self.args["task_id"])
        with patch.object(server, "authorize", return_value=ACTOR):
            self.assertTrue(server.image_result(**args).is_error)
            self.assertFalse(self.requests)
            fixed = self.archive()["artifact_id"]
            self.assets.remove_local(self.img.artifact_id, PROJECT)
            self.requests.clear()
            reply = asyncio.run(server.mcp.call_tool("image.result", args))
            self.assertEqual(reply.structured_content["artifact_id"], fixed)
            self.assertEqual(reply.structured_content["engine"], "moss-image")
            self.assertNotIn("metadata", reply.structured_content)
            self.assertIn('"engine": "moss-image"', reply.content[0].text)
            self.assertEqual(reply.structured_content["outputs"][0]["artifact_id"], fixed)
            self.version["source"]["run_id"] = "unrelated"
            self.assertTrue(server.image_result(**args).is_error)
            self.assertEqual([r.url.path for r in self.requests], ["/v2/artifacts/media/resolve"] * 2)

    def test_moss_recovers_missing_output_index_from_committed_archive(self):
        fixed = self.archive()["artifact_id"]
        self.assets.remove_local(self.img.artifact_id, PROJECT)
        task = self.tasks.get(self.args["task_id"])
        with self.tasks._get_conn() as db:
            db.execute("DELETE FROM image_station_outputs WHERE task_id=?", (task.task_id,))
        reopened = TaskStore(self.tasks.db_path)
        self.requests.clear()
        with patch.object(server, "tasks", reopened), patch.object(server, "authorize", return_value=ACTOR):
            reply = server.image_result(task.task_id)
            self.assertEqual(reply.structured_content["artifact_id"], fixed)
            restored = reopened.station_output(task, ACTOR, 0)
            self.assertEqual("vfa1_" + restored["content_ref"]["version_id"], fixed)
            self.assertEqual([r.url.path for r in self.requests], ["/v2/artifacts/media/resolve"])

    def test_saved_receipt_survives_cache_loss_and_rechecks_station(self):
        original = self.archive()
        self.assets.remove_local(self.img.artifact_id, PROJECT)
        with patch.object(server, "tasks", TaskStore(self.tasks.db_path)):
            self.assertEqual(self.archive(), original)
            self.version["source"]["run_id"] = "other"
            self.assertEqual(self.archive()["error"]["code"], "image_archive_mismatch")
        self.assertEqual(len(self.prepares), 1)
        self.assertEqual(sum(r.method == "PUT" for r in self.requests), 1)

    def test_lost_put_is_committed_without_resending(self):
        def lose_put(request):
            response = self.station(request)
            if request.method == "PUT":
                raise httpx.ReadTimeout("lost PUT response")
            return response
        with httpx.Client(transport=httpx.MockTransport(lose_put)) as client:
            with patch.object(server, "authority_client", client):
                self.assertTrue(self.archive()["error"]["retryable"])
        with patch.object(server, "tasks", TaskStore(self.tasks.db_path)):
            self.assertEqual(self.archive()["artifact_id"], "vfa1_" + REF["version_id"])
        self.assertEqual(sum(r.method == "PUT" for r in self.requests), 1)
        self.assertEqual(len(self.prepares), 2)

    def test_worker_recovers_archive_without_provider_after_restart(self):
        from src.queue import TaskQueueManager
        tid = self.img.metadata["task_id"]
        self.tasks.update_status(tid, "running", phase="archive_pending")
        provider = Mock()
        authorize = Mock(return_value=ACTOR)
        def manager():
            return TaskQueueManager(TaskStore(self.tasks.db_path), self.assets, Mock(), Mock(),
                                    moss_provider=provider, google_authorize=authorize)
        def client(timeout):
            return httpx.Client(transport=httpx.MockTransport(self.station))
        with patch("src.channel_authority.create_client", side_effect=client):
            self.lose_response = True
            manager()._finish_moss_archive(tid)
            self.assertEqual(self.tasks.get(tid).status, "running")
            self.assertEqual(self.tasks.get(tid).phase, "archive_pending")
            self.assertTrue(self.committed)
            queue = manager()
            queue.tasks.recover_hanging_tasks()
            self.assertEqual(queue.tasks.get_queued_tasks(), [])
            self.lose_response = False
            authorize.side_effect = ValueError("project_access_denied")
            queue._recover_channel_unknown(self.tasks.get(tid))
            self.assertEqual(self.tasks.get(tid).status, "running")
            authorize.side_effect = None
            queue._recover_channel_unknown(self.tasks.get(tid))
            self.assertEqual(self.tasks.get(tid).status, "completed")
            self.assertEqual(self.archive()["artifact_id"], "vfa1_" + REF["version_id"])
            self.assertEqual(sum(r.method == "PUT" for r in self.requests), 1)
            provider.generate.assert_not_called()

    def test_visible_selected_result_only(self):
        self.assertIn("image.archive_for_video", {t["name"] for t in server.IMAGE_TOOLS_SCHEMA})
        self.assertIn("error", self.archive(project_id=REF["store_id"]))
        self.assertEqual(self.archive(expected_sha256="7"*64)["error"]["code"], "image_archive_mismatch")
        self.hidden = True
        self.assertIn("error", self.archive())
        self.hidden = False
        self.deny = True
        self.assertIn("error", self.archive())
        self.deny = False
        self.tasks.update_status(self.args["task_id"], "running")
        self.assertIn("error", self.archive())
        self.assertEqual(self.requests, [])

    def test_recover_after_lost_commit_and_recheck_access(self):
        self.lose_response = True
        self.assertTrue(self.archive()["error"]["retryable"])
        self.lose_response = False
        with patch.object(server, "tasks", TaskStore(self.tasks.db_path)):
            receipt = self.archive()
        self.assertEqual(set(receipt), {"status", "artifact_id", "sha256", "size", "media_type"})
        self.assertEqual(receipt["sha256"], self.img.sha256)
        self.assertEqual(self.version["source"], dict(project_id=PROJECT, service_id="image",
                                                     run_id=self.args["task_id"], kind="task_output"))
        self.assertEqual([r.method for r in self.requests].count("PUT"), 1)
        self.assertEqual(len(self.prepares), 2)
        self.deny = True
        self.assertIn("error", self.archive())
        self.assertEqual(len(self.prepares), 2)

    def test_corrupt_original_or_wrong_station_receipt(self):
        self.mismatch = True
        self.assertEqual(self.archive()["error"]["code"], "image_archive_mismatch")
        self.assets.content_path(self.img).write_bytes(b"x"*self.img.size_bytes)
        self.assertEqual(self.archive()["error"]["code"], "image_archive_mismatch")
        self.assertEqual(len(self.prepares), 1)

    def test_durable_ref_cannot_change_on_retry(self):
        self.assertEqual(self.archive()["artifact_id"], "vfa1_" + REF["version_id"])
        with self.tasks._get_conn() as db:
            row = db.execute("SELECT * FROM moss_video_archives").fetchone()
        self.assertEqual(json.loads(row["content_ref"]), REF)
        with self.assertRaisesRegex(ValueError, "image_archive_mismatch"):
            self.tasks.commit_moss_archive(row["write_id"], dict(REF, version_id=REF["store_id"]))
        self.assertEqual(self.archive()["artifact_id"], "vfa1_" + REF["version_id"])

    def test_revocation_before_commit_keeps_image(self):
        previous = self.station
        def revoke_after_upload(request):
            response = previous(request)
            if request.method == "PUT":
                self.deny = True
            return response
        with httpx.Client(transport=httpx.MockTransport(revoke_after_upload)) as client:
            with patch.object(server, "authority_client", client):
                self.assertIn("error", self.archive())
        self.assertFalse(self.committed)
        self.assertTrue(self.assets.content_path(self.img).exists())
        self.deny = False
        self.assertEqual(self.archive()["artifact_id"], "vfa1_" + REF["version_id"])
