import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import UUID, uuid4
from src.providers.comfyui import new_uuid7

import httpx
from PIL import Image

from src.artifacts import ArtifactStore
from src.execution_proof import proof
from src.providers.google_flow import FlowChannel, image_info, normalize
from src.queue import TaskJob, TaskQueueManager
from src.tasks import TaskStore


class FlowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        output = io.BytesIO()
        Image.new("RGB", (8, 8)).save(output, format="PNG")
        self.raw = output.getvalue()
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.actor = dict(user_id=str(uuid4()), organization_id=str(uuid4()))
        self.project = str(uuid4())
        self.call = uuid4().hex
        self.token = uuid4().hex
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))
        self.addCleanup(self.client.close)
        self.url = "https://flow.invalid"
        self.channel = FlowChannel(self.url, self.token, self.client)
        self.uploads = {}
        self.versions = {}
        self.key = ""
        self.submissions = 0
        self.lost = None
        self.enterContext(patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="https://artifact.invalid",
                                     IMAGE_ARTIFACT_SERVICE_TOKEN=uuid4().hex))

    def manager(self):
        return TaskQueueManager(TaskStore(self.root / "tasks.db"), ArtifactStore(self.root / "artifacts"),
                                Mock(), Mock(), flow_channel=self.channel, google_authorize=Mock(return_value=self.actor))

    def handle(self, req):
        path = req.url.path
        if path == "/v1/capabilities":
            self.assertEqual(req.method, "GET")
            return httpx.Response(200, json={"schema_version": 1, "channel_id": "google-flow",
                "capabilities": [{"capability_id": "image", "execution_state": "enabled"}]})
        self.assertEqual(req.headers["x-organization-id"], self.actor["organization_id"])
        self.assertEqual(req.headers["x-user-id"], self.actor["user_id"])
        if path == "/v1/models":
            return httpx.Response(200, json={"models": {"image": ["nano3"]}})
        if path == "/v1/calls":
            body = json.loads(req.content)
            self.assertEqual(body["parameters"], {"prompt": "square", "aspect": "1:1"})
            self.assertEqual(body["capability"], "image")
            self.key = body["idempotency_key"]
            self.submissions += 1
            if self.lost == "submit":
                self.lost = None
                raise httpx.ReadError("response lost")
        if path in ("/v1/calls", "/v1/calls/by-idempotency/" + self.key):
            return httpx.Response(200, json=dict(call_id=self.call, request_id=self.key, accepted=True, state="succeeded"))
        if path.endswith("/result"):
            return httpx.Response(200, content=self.raw, headers={"content-type":"image/png","x-content-sha256":self.digest})
        if path == "/v2/artifacts/generation-originals":
            step = "prepare"
            request = json.loads(req.content)
            self.assertEqual(request["output_id"], "0")
            body = request["upload"]
            self.assertEqual(body["source"], dict(kind="task_output", service_id="image", project_id=self.project,
                                                   run_id=self.manager().tasks.get(self.key).order_id, task_id=str(UUID(self.call))))
            upload = self.uploads.setdefault(body["write_id"], str(uuid4()))
            self.source = body["source"]
            value = dict(upload_id=upload)
        elif path.startswith("/v2/artifacts/uploads/"):
            upload = path.split("/")[4]
            self.assertIn(upload, self.uploads.values())
            if req.method == "GET":
                return httpx.Response(200, json={"state":"committed" if upload in self.versions else "prepared"})
            if req.method == "PUT":
                step, value = "put", {}
                self.assertEqual(req.content, self.raw)
                self.assertFalse(getattr(self, "stored", None))
                self.stored = req.content
            else:
                step = "commit"
                self.assertEqual(self.stored, self.raw)
                value = self.versions.setdefault(upload, dict(artifact_id=new_uuid7(),store_id=new_uuid7(),
                    version_id=new_uuid7(),source=self.source,sha256=self.digest,size=len(self.raw),mime="image/png",
                    created_by=self.actor["user_id"],organization_id=self.actor["organization_id"]))
        elif path.endswith("/content") and req.method == "GET":
            version, = self.versions.values()
            self.assertEqual(path, "/v2/artifacts/media/vfa1_"+version["version_id"]+"/content")
            self.assertEqual(req.headers["X-Project-Id"], self.project)
            return httpx.Response(200, content=self.stored)
        else:
            self.fail(path)
        if self.lost == step:
            self.lost = None
            raise httpx.ReadError("response lost")
        return httpx.Response(200, json=value)

    def recover_after(self, step):
        manager = self.manager()
        params = manager.prepare("google-flow", self.project, dict(prompt="square",action="generate"))
        task = manager.tasks.create(self.project,"key","google-flow",params)
        manager.tasks.claim_task(task.task_id)
        job = TaskJob(task.task_id,self.project,"google-flow","generate",params)
        self.lost = step
        with self.assertRaises(httpx.ReadError):
            manager._execute_channel(job)
        manager = self.manager()
        manager.tasks.recover_hanging_tasks()
        self.assertFalse(manager.tasks.get_queued_tasks())
        manager._recover_channel_unknown(manager.tasks.get(task.task_id))
        if step != "submit":
            self.assertEqual(manager.tasks.get(task.task_id).phase, "collection_failed")
            manager.recover_original(task.task_id, self.actor, "a"*32)
        result = proof(manager.tasks.get(task.task_id),manager.artifacts)
        self.assertEqual(result["call_id"], self.call)
        self.assertEqual(result["outputs"][0]["sha256"], self.digest)
        self.assertEqual((self.submissions,len(self.uploads),len(self.versions)), (1,1,1))
        pinned = manager.tasks.station_output(task, self.actor, 0)
        self.assertEqual(pinned["content_ref"]["version_id"], next(iter(self.versions.values()))["version_id"])

    def test_discovery_uses_underscore_url(self):
        from src.channel_discovery_client import ChannelDiscoveryClient
        with patch.dict(os.environ, {"CHANNEL_DISCOVERY_SCOPE_ID": "test",
                                     "IMAGE_GOOGLE_FLOW_CHANNEL_URL": self.url}, clear=True):
            with patch.object(ChannelDiscoveryClient, "__init__", return_value=None) as constructor:
                ChannelDiscoveryClient.from_environment()
        self.assertEqual(constructor.call_args.args[-1]["google-flow"], self.url)

    def test_ambiguous_flow_receipts_only_recover_original_call(self):
        from src.providers.channel import ChannelUnavailable
        manager = self.manager()
        params = manager.prepare("google-flow", self.project, dict(prompt="square", action="generate"))
        task = manager.tasks.create(self.project, "key", "google-flow", params)
        manager.tasks.claim_task(task.task_id)
        job = TaskJob(task.task_id, self.project, "google-flow", "generate", params)
        self.lost = "submit"
        with self.assertRaises(httpx.ReadError):
            manager._execute_channel(job)
        body = dict(request_id=self.key, call_id="b"*32, accepted=False, state="failed")
        raw = json.dumps(body).encode()
        bad = [b'{"request_id":"other",' + raw[1:], b'{"accepted":true,' + raw[1:],
               json.dumps(dict(body, accepted=None)).encode(),
               json.dumps(dict(body, capability="video")).encode(),
               json.dumps(dict(body, model="other")).encode()]
        with patch.object(self.client, "get") as get:
            for content in bad:
                get.return_value = httpx.Response(200, content=content, request=httpx.Request("GET", self.url))
                with self.assertRaises(ChannelUnavailable):
                    manager._recover_channel_unknown(manager.tasks.get(task.task_id))
                self.assertEqual(manager.tasks.get(task.task_id).status, "running")
                self.assertTrue(get.call_args.args[0].endswith("/by-idempotency/" + self.key))
            get.return_value = httpx.Response(307, content=raw, request=httpx.Request("GET", self.url))
            with self.assertRaises(httpx.HTTPStatusError):
                manager._recover_channel_unknown(manager.tasks.get(task.task_id))
            self.assertEqual(manager.tasks.get(task.task_id).status, "running")
        manager._recover_channel_unknown(manager.tasks.get(task.task_id))
        self.assertEqual(manager.tasks.get(task.task_id).status, "completed")
        self.assertEqual(self.submissions, 1)

    def test_flow_completion_credit_evidence(self):
        from src.providers.google_flow import completed_credits
        receipt = dict(state="succeeded", accepted=True, reserved=7)
        for value in (0, 3):
            self.assertEqual(completed_credits(dict(receipt, credits=value)), value)
        for value in (None, True, -1, 2**31, 0.5, "0"):
            self.assertIsNone(completed_credits(dict(receipt, credits=value)))
        self.assertIsNone(completed_credits(dict(receipt, credits=0, reason_code="charge_unconfirmed")))
        self.assertIsNone(completed_credits(dict(receipt, credits=0, state="submission_unknown", accepted=None)))

    def test_recovery_keeps_completed_flow_generation_and_unknown_charge(self):
        manager = self.manager()
        params = manager.prepare("google-flow", self.project, dict(prompt="square", action="generate"))
        task = manager.tasks.create(self.project, "key", "google-flow", params)
        manager.tasks.claim_task(task.task_id)
        job = TaskJob(task.task_id, self.project, "google-flow", "generate", params)
        self.lost = "prepare"
        with self.assertRaises(httpx.ReadError):
            manager._execute_channel(job)
        manager = self.manager()
        self.assertEqual(manager.tasks.get(self.key).phase, "collection_failed")
        original = self.client.get
        receipt = dict(call_id=self.call, request_id=self.key)

        def lookup(url, **kwargs):
            if "/by-idempotency/" not in url:
                return original(url, **kwargs)
            self.assertTrue(url.endswith("/by-idempotency/" + self.key))
            return httpx.Response(200, json=receipt, request=httpx.Request("GET", url))

        with patch.object(self.client, "get", side_effect=lookup):
            for index, (state, accepted) in enumerate((
                ("submission_unknown", None), ("pending", False), ("running", True), ("failed", False)
            )):
                receipt.update(state=state, accepted=accepted, credits=0)
                current = manager.recover_original(self.key, self.actor, str(index) * 32)
                self.assertEqual(current.phase, "collection_failed")
                self.assertEqual(current.order_id, task.order_id)
            receipt.update(state="succeeded", accepted=True, reason_code="charge_unconfirmed", credits=0)
            current = manager.recover_original(self.key, self.actor, "a"*32)
        self.assertEqual(current.status, "completed")
        self.assertIsNone(manager.artifacts.get(current.artifact_id, self.project).metadata["credits"])
        self.assertEqual((self.submissions, len(self.uploads), len(self.versions)), (1, 1, 1))

    def test_restart_after_lost_submission_recovers_original_call(self):
        self.recover_after("submit")

    def test_normal_mcp_entry_and_flow_capabilities(self):
        import asyncio
        from src import server
        manager = self.manager()
        with patch.object(server, "queue_manager", manager), patch.object(server, "tasks", manager.tasks):
            async def create():
                await server.image_create(engine="google-flow", project_id=self.project,
                                          idempotency_key="normal-entry", prompt="square", aspect_ratio="1:1")
                return await manager._queue.get()
            job = asyncio.run(create())
        self.assertEqual(job.params["model"], "nano3")
        self.assertNotIn("budget_limit", job.params)
        self.assertTrue(manager.tasks.claim_task(job.task_id))
        manager._execute_channel(job)
        self.assertEqual(manager.tasks.get(job.task_id).status, "completed")
        engines = manager.capabilities()["engines"]
        for engine in engines:
            with self.subTest(engine=engine["engine"]):
                self.assertFalse({"budget_currency", "budget_unit", "budget_limit_required"} & engine.keys())
        caps = next(e for e in engines if e["engine"] == "google-flow")
        self.assertTrue(caps["enabled"])
        self.assertTrue(caps["project_write_authorization_required"])
        self.assertEqual(caps["supported_models"], ["nano3"])
        self.assertEqual(caps["model_catalog"][0]["display_name"], "Nano Banana 3")
        self.assertEqual(server._infer_engine_from_model("codex", "nano3"), "google-flow")
        for old in ("nano2", "nano21", "nano-pro"):
            with self.subTest(model=old), self.assertRaisesRegex(ValueError, "capability_not_supported"):
                normalize({"model": old, "prompt": "portrait"})

    def test_discovery_checks_flow_instance_and_lease(self):
        from datetime import datetime, timezone
        from src.channel_discovery import ChannelDirectory
        now = datetime.now(timezone.utc)
        directory = ChannelDirectory("test", {"google-flow": self.url})
        base = directory.prefix + "google-flow/"
        rows = [dict(key=base + "status", lease=1, mod_revision=1,
                     value=dict(state="enabled", observed_at=now.isoformat())),
                dict(key=base + "instances/one", lease=1, mod_revision=1,
                     value=dict(schema_version=1, generation=1, service_identity="google-flow",
                                execution_url=self.url, capabilities=[dict(capability_id="image",
                                execution_state="adapter_connected_unverified")]))]
        directory.replace(rows, 1)
        self.assertEqual(directory.resolve("google-flow", "image", now), self.url)
        rows[1]["lease"] = 2
        directory.replace(rows, 2)
        self.assertIsNone(directory.resolve("google-flow", "image", now))

    def test_lost_prepare(self):
        self.recover_after("prepare")

    def test_lost_put(self):
        self.recover_after("put")

    def test_lost_commit(self):
        self.recover_after("commit")

    def test_reject_invalid_media_and_paths(self):
        self.assertEqual(image_info(self.raw, "image/png", self.digest), (8,8))
        for raw, mime, digest in ((self.raw, "image/jpeg", self.digest), (self.raw, "image/png", "0"*64),
                                  (b"broken", "image/png", hashlib.sha256(b"broken").hexdigest())):
            with self.subTest(mime=mime), self.assertRaises((OSError,ValueError)):
                image_info(raw, mime, digest)
        with self.assertRaisesRegex(ValueError, "invalid_reference"):
            normalize(dict(prompt="edit", action="edit", source_artifact_id="../record"))

    def test_cleanup_tasks_syncs_stale_channel_running_and_cleans_flow_unknown(self):
        cleaned_requests = []
        state_by_key = {}

        def _handler(req):
            path = req.url.path
            if path == "/v1/capabilities":
                return httpx.Response(200, json={"schema_version": 1, "channel_id": "google-flow",
                    "capabilities": [{"capability_id": "image", "execution_state": "enabled"}]})
            if path == "/v1/models":
                return httpx.Response(200, json={"models": {"image": ["nano3"]}})
            if path.startswith("/v1/calls/by-idempotency/"):
                key = path.rsplit("/", 1)[-1]
                st = state_by_key[key]
                return httpx.Response(200, json=dict(call_id=self.call, request_id=key, accepted=st["accepted"], state=st["state"]))
            if path == "/v1/calls/cleanup-unknown":
                body = json.loads(req.content)
                op_ids = body.get("operation_ids") or []
                cleaned_requests.append(list(op_ids))
                rejected = [k for k in op_ids if state_by_key.get(k, {}).get("state") == "submission_unknown"]
                for k in rejected:
                    state_by_key[k] = {"accepted": False, "state": "failed"}
                return httpx.Response(200, json={"cleaned_count": len(rejected), "rejected_operations": rejected})
            self.fail(path)

        client = httpx.Client(transport=httpx.MockTransport(_handler))
        self.addCleanup(client.close)
        channel = FlowChannel(self.url, self.token, client)
        manager = TaskQueueManager(
            TaskStore(self.root / "flow_cleanup.db"),
            ArtifactStore(self.root / "flow_cleanup_art"),
            Mock(),
            Mock(),
            flow_channel=channel,
            google_authorize=Mock(return_value=self.actor),
        )
        params = manager.prepare("google-flow", self.project, dict(prompt="square", action="generate"))
        t_unknown = manager.tasks.create(self.project, "k-unknown", "google-flow", params)
        manager.tasks.claim_task(t_unknown.task_id)
        manager.tasks.update_status(t_unknown.task_id, "running", phase="submission_unknown")
        state_by_key[t_unknown.task_id] = {"accepted": None, "state": "submission_unknown"}

        t_stale_running = manager.tasks.create(self.project, "k-stale-running", "google-flow", params)
        manager.tasks.claim_task(t_stale_running.task_id)
        manager.tasks.update_status(t_stale_running.task_id, "running", phase="channel_running")
        with manager.tasks._get_conn() as conn:
            conn.execute(
                "UPDATE tasks SET execution_started_at = ? WHERE task_id = ?",
                ("2020-01-01T00:00:00+00:00", t_stale_running.task_id),
            )
        state_by_key[t_stale_running.task_id] = {"accepted": None, "state": "submission_unknown"}

        protected = manager.cleanup_tasks(clean_unknown=True, clean_failed=False)
        self.assertEqual(protected["cleaned_unknown_count"], 0)
        self.assertEqual(cleaned_requests, [])
        # Rows predating the order migration still use the legacy cleanup path.
        with manager.tasks._get_conn() as conn:
            conn.execute("UPDATE tasks SET order_id=NULL, order_digest=NULL")
        res = manager.cleanup_tasks(clean_unknown=True, clean_failed=False)
        self.assertEqual(res["cleaned_unknown_count"], 2)
        self.assertEqual(set(res["cleaned_unknown_task_ids"]), {t_unknown.task_id, t_stale_running.task_id})
        self.assertEqual(len(cleaned_requests), 1)
        self.assertEqual(set(cleaned_requests[0]), {t_unknown.task_id, t_stale_running.task_id})
        remaining, _ = manager.tasks.list_tasks(status="running", limit=100, include_nsfw=True)
        self.assertEqual(remaining, [])
