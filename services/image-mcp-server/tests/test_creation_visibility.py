"""Visibility is a property of the query, not of the page that happened to be fetched."""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from src.artifacts import ArtifactStore
from src.dashboard import api_artifact_content, api_get_task, api_list_tasks, api_query_tasks, api_task_stats
from src.tasks import TaskStore


class CreationVisibilityTests(unittest.TestCase):
    def test_moss_operator_configuration_is_not_a_health_check(self):
        from src.queue import TaskQueueManager
        with patch.dict(os.environ, {"IMAGEMOSS_OPERATOR_MCP_URL": "https://moss.invalid/mcp",
                                     "IMAGE_OPERATORS_JSON": ""}), patch("src.queue.httpx.Client") as client:
            def readiness(probe):
                items = TaskQueueManager._build_operators_projection(None, probe_remote=probe)
                return next(item["readiness"] for item in items if item["app_id"] == "image-moss")
            self.assertEqual(readiness(False), "not_checked")
            client.assert_not_called()
            get = client.return_value.__enter__.return_value.get
            get.return_value.status_code = 200
            self.assertEqual(readiness(True), "ready")
            get.side_effect = httpx.ConnectError("offline")
            self.assertEqual(readiness(True), "unavailable")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, {
            "IMAGE_PROJECT_SERVICE_URL": "https://project.invalid",
            "IMAGE_PROJECT_SERVICE_TOKEN": "unit-test",
            "IMAGE_MCP_BEARER_TOKEN": "unit-test",
        }))
        self.checks = []
        self.grants = {("a", "alice"): {"mine", "team"}, ("a", "bob"): {"theirs", "team"},
                       ("b", "claire"): {"foreign"}}

        def project_open(request):
            payload = json.loads(request.content)
            project = payload["project_id"]
            self.assertEqual(request.url.path, "/internal/v1/project/open")
            if "require_write" in payload:
                self.assertTrue(payload["require_write"])
            self.checks.append(project)
            actor = request.headers["X-Organization-Id"], request.headers["X-User-Id"]
            if project == "offline":
                return httpx.Response(503)
            return httpx.Response(200 if project in self.grants.get(actor, ()) else 403)

        app = Starlette(routes=[
            Route("/api/tasks", api_list_tasks),
            Route("/api/tasks/query", api_query_tasks, methods=["POST"]),
            Route("/api/tasks/stats", api_task_stats),
            Route("/api/tasks/{task_id}", api_get_task),
            Route("/artifacts/{artifact_id}/content", api_artifact_content),
        ])
        app.state.authority_client = self.enterContext(httpx.Client(transport=httpx.MockTransport(project_open)))
        app.state.tasks = self.store = TaskStore(Path(tmp.name) / "tasks.db")
        app.state.artifacts = ArtifactStore(Path(tmp.name) / "artifacts")
        app.state.queue_manager = Mock()
        app.state.queue_manager.capabilities.return_value = {}
        self.client = self.enterContext(TestClient(app))
        self.client.headers.update({"Authorization": "Bearer unit-test", "X-User-Id": "alice",
                                    "X-Organization-Id": "a"})

    def seed(self, project, key, org="a"):
        return self.store.create(project, key, "gemini", {
            "prompt": "night " + key, "channel_authority": {"organization_id": org},
        }).task_id

    def test_peer_reads_fixed_output_after_project_check_but_cannot_resume_it(self):
        author = {"organization_id": "a", "user_id": "alice"}
        peer = dict(author, user_id="bob")
        task = self.store.create("team", "fixed", "gemini", {"channel_authority": author})
        item = self.client.app.state.artifacts.create_from_bytes("team", "one.png", b"result")
        task = self.store.update_status(task.task_id, "completed", artifact_id=item.artifact_id)
        ref = {key: f"01900000-0000-7000-8000-{n:012d}"
               for n, key in enumerate(("store_id", "artifact_id", "version_id"), 1)}
        self.store.pin_station_output(task, author, 0, item.sha256, item.size_bytes, item.media_type, ref)
        path = "/api/tasks/" + task.task_id
        first = self.client.get(path).json()["outputs"][0]["station_receipt"]
        self.client.headers.update({"X-User-Id": "bob"})
        detail = self.client.get(path).json()
        self.assertEqual(detail["outputs"][0]["station_receipt"], first)
        self.assertNotIn("channel_authority", detail["request_params"])
        self.assertNotIn("idempotency_key", detail)
        with self.assertRaisesRegex(ValueError, "project_access_denied"):
            self.store.station_output(task, peer, 0)
        with self.assertRaisesRegex(ValueError, "project_access_denied"):
            self.store.station_output(task, dict(peer, organization_id="b"), 0, dashboard_read=True)
        self.grants[("a", "bob")].remove("team")
        self.assertEqual(self.client.get(path).status_code, 403)

    def test_organization_works_ignore_obsolete_creator_filter_before_pagination(self):
        first = self.seed("mine","old")
        unattributed = self.seed("team","unattributed")
        self.seed("theirs","private")
        own = self.store.create("team", "owned", "gemini", {
            "channel_authority":{"organization_id":"a","user_id":"alice"}}).task_id
        self.client.headers.update({"X-VF-Personal-Project":"mine"})
        self.assertEqual(self.client.get("/api/tasks/stats").json()["total"],3)
        self.assertEqual({r["task_id"] for r in self.client.get("/api/tasks").json()["tasks"]},{own,first,unattributed})
        self.client.headers.update({"X-VF-Personal-Project":"theirs"})
        self.assertEqual(self.client.get("/api/tasks").json()["total"],3)

    def test_authorize_before_count_offset_and_cursor(self):
        first = self.seed("mine", "first")
        self.seed("theirs", "middle")
        second = self.seed("team", "second")
        self.seed("theirs", "newer")
        self.seed("foreign", "newest", "b")
        page = self.client.post("/api/tasks/query", json={"limit": 1, "q": "night"}).json()
        self.assertEqual(page["total"], 2)
        self.assertEqual([t["task_id"] for t in page["tasks"]], [second])
        self.assertTrue(page["has_more"])
        self.assertTrue(page["next_cursor"])
        self.assertEqual(self.checks.count("theirs"), 1)
        for params in ({"offset": 1}, {"before_cursor": page["next_cursor"]}):
            tail = self.client.get("/api/tasks", params={"limit": 1, **params}).json()
            self.assertEqual(tail["total"], 2)
            self.assertEqual([t["task_id"] for t in tail["tasks"]], [first])
            self.assertFalse(tail["has_more"])
            self.assertIsNone(tail["next_cursor"])

    def test_explicit_project_still_checks_record_organization(self):
        self.seed("mine", "bad", "b")
        visible = self.seed("mine", "good")
        page = self.client.get("/api/tasks", params={"project_id": "mine"}).json()
        self.assertEqual([t["task_id"] for t in page["tasks"]], [visible])
        self.assertEqual(page["total"], 1)
        self.assertEqual(self.checks, ["mine"])

    def test_member_change_revocation_and_cross_org(self):
        mine = self.seed("mine", "alice")
        theirs = self.seed("theirs", "bob")
        shared = self.seed("team", "both")
        foreign = self.seed("foreign", "claire", "b")
        for org, user, ids in [("a", "alice", {mine, shared}), ("a", "bob", {theirs, shared}),
                               ("b", "claire", {foreign}), ("a", "none", set())]:
            self.client.headers.update({"X-User-Id": user, "X-Organization-Id": org})
            page = self.client.get("/api/tasks").json()
            self.assertEqual({t["task_id"] for t in page["tasks"]}, ids)
            self.assertEqual(self.client.get("/api/tasks/stats").json()["total"], len(ids))
            self.assertEqual(self.client.get("/api/tasks/" + mine).status_code, 200 if mine in ids else 403)
            self.assertEqual(self.client.get("/api/tasks?project_id=mine").status_code, 200 if mine in ids else 403)
        self.client.headers.update({"X-User-Id": "alice"})
        self.grants[("a", "alice")].clear()
        self.assertEqual(self.client.get("/api/tasks").json()["total"], 0)

    def test_unavailable_authority_is_not_an_empty_library(self):
        self.store.create("offline", "uncertain", "gemini", {"channel_runtime": "test"})
        for path in ("/api/tasks", "/api/tasks/stats", "/api/tasks?view=orders"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 503, path)
            self.assertEqual(response.json()["code"], "AUTHORITY_UNAVAILABLE")

    def test_partial_configuration_never_falls_back_to_standalone(self):
        task = self.seed("theirs", "private")
        for key in ("IMAGE_PROJECT_SERVICE_URL", "IMAGE_PROJECT_SERVICE_TOKEN"):
            with patch.dict(os.environ, {key: ""}):
                for path in ("/api/tasks", "/api/tasks/stats", "/api/tasks/" + task):
                    with self.subTest(missing=key, path=path):
                        self.assertEqual(self.client.get(path).status_code, 503)

    def test_file_and_mcp_use_current_membership_not_knowledge_of_an_id(self):
        from src import server

        state = self.client.app.state
        artifact = state.artifacts.create_from_bytes("mine", "test.png", b"input fixture")
        path = f"/artifacts/{artifact.artifact_id}/content?project_id=mine"
        mine = self.seed("mine", "one")
        own = self.client.get(path)
        self.assertEqual(own.content, b"input fixture")
        self.assertEqual(own.headers["Cache-Control"], "no-store")
        self.client.headers.update({"If-None-Match": own.headers["ETag"]})
        self.assertEqual(self.client.get(path).status_code, 304)
        self.client.headers.update({"X-User-Id": "bob"})
        self.assertEqual(self.client.get(path).status_code, 403)
        token = server.CALLER.set({"user_id": "bob", "organization_id": "a"})
        self.addCleanup(server.CALLER.reset, token)
        with patch.object(server, "tasks", self.store), patch.object(server, "authority_client", state.authority_client):
            self.assertEqual(server.image_list().structured_content["total"], 0)
            for action in (server.image_status, server.image_result, server.image_cancel):
                with self.assertRaisesRegex(ValueError, "project_access_denied"):
                    action(mine)
            self.seed("offline", "unreachable")
            with self.assertRaisesRegex(ValueError, "project_authorization_unavailable"):
                server.image_list()

    def test_async_moss_enqueue_then_recover_without_queue_replay(self):
        from src import server
        from src.queue import TaskQueueManager
        state = self.client.app.state
        actor = {"user_id": "alice", "organization_id": "a"}
        self.addCleanup(server.CALLER.reset, server.CALLER.set(actor))
        manager = TaskQueueManager(self.store, state.artifacts, Mock(), Mock(), google_authorize=Mock(return_value=actor))
        query = {"project_id": "mine", "idempotency_key": "original"}
        with patch.object(server, "tasks", self.store), patch.object(server, "queue_manager", manager), \
                patch.object(server, "authority_client", state.authority_client), \
                patch.dict(os.environ, IMAGEMOSS_OPERATOR_MCP_URL="https://moss.invalid/mcp"):
            result = asyncio.run(server.image_create(**query, engine="moss-image", model="moss-image-sft-int8-convrot",
                prompt="rain", aspect_ratio="16:9", resolution="1k", wait_seconds=0))
            for _ in range(2):
                self.assertEqual(server.image_status(**query).structured_content["task_id"],
                                 result.structured_content["task_id"])
            self.assertEqual(manager._queue.qsize(), 1)

    def test_recover_original_submission_only_for_its_actor(self):
        from src import server

        actor = {"user_id": "alice", "organization_id": "a"}
        task = self.store.create("team", "unique", "moss-image", {"channel_authority": actor})
        self.addCleanup(server.CALLER.reset, server.CALLER.set(actor))
        with patch.object(server, "tasks", self.store), patch.object(
                server, "authority_client", self.client.app.state.authority_client), patch.object(
                server, "_finish_after_disconnect") as enqueue:
            args = {"project_id": "team", "idempotency_key": "unique"}
            for _ in range(2):
                self.assertEqual(server.image_status(**args).structured_content,
                                 {**args, "task_id": task.task_id, "status": "queued"})
            for bad in (dict(task_id=task.task_id, **args), {"project_id": "team"},
                        {"idempotency_key": "unique"}, dict(args, idempotency_key=" ")):
                with self.assertRaises(ValueError):
                    server.image_status(**bad)
            with self.assertRaises(server.TaskNotFound):
                server.image_status(project_id="mine", idempotency_key="unique")
            server.CALLER.set({**actor, "user_id": "bob"})
            with self.assertRaises(server.TaskNotFound):
                server.image_status(**args)
            enqueue.assert_not_called()
