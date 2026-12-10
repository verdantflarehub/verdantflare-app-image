import hashlib
import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
from PIL import Image

from src.artifacts import ArtifactStore
from src.providers.midjourney import MidjourneyChannel, normalize, validation_config
from src.providers.channel import ChannelUnavailable
from src.queue import TaskQueueManager, TaskJob
from src.tasks import TaskStore


class MidjourneyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.actor = dict(user_id=str(uuid4()), organization_id=str(uuid4()))
        self.project = str(uuid4())
        self.posts = 0
        self.downloads = []
        self.raw = []
        self.outputs = []
        self.commits = []
        self.fail_after = None
        self.cfg = dict(capabilities=["mj.v9.generate", "mj.v8_2.generate"], projectIds=[self.project], maxCalls=3,
                        expiresAt=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat(), speed="relax")
        self.enterContext(patch.dict(os.environ, IMAGE_CHANNEL_FIRST_VALIDATION_JSON=json.dumps(self.cfg)))
        self.remote_digest = validation_config()[1]
        for index in range(4):
            out = io.BytesIO()
            Image.new("RGB", (8, 8), (index * 40, 0, 0)).save(out, format="PNG")
            raw = out.getvalue()
            self.raw.append(raw)
            self.outputs.append(dict(index=index + 1, mime="image/png", width=8, height=8,
                                     sha256=hashlib.sha256(raw).hexdigest()))
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))
        self.addCleanup(self.client.close)
        self.channel = MidjourneyChannel("https://midjourney.invalid", "x" * 32, self.client)
        self.channel.publish = self.publish

    def handle(self, req):
        self.assertEqual(req.headers["x-caller-id"], "image-mcp")
        self.assertEqual(req.headers["x-organization-id"], self.actor["organization_id"])
        if req.url.path == "/v1/capabilities":
            return httpx.Response(200, json=dict(schema_version=1, channel_id="midjourney",
                first_validation_digest=self.remote_digest, capabilities=[
                    dict(capability_id="mj.v9.generate", model_id="midjourney-v9", execution_state="adapter_connected_unverified"),
                    dict(capability_id="mj.v8_2.generate", model_id="midjourney-v8.2", execution_state="adapter_connected_unverified"),
                ]))
        if req.method == "POST":
            self.posts += 1
            body = json.loads(req.content)
            self.assertEqual(body["parameters"], dict(prompt="square", speed="relax", ar="1:1"))
            self.assertTrue(body["validation_run"])
        if req.url.path.endswith("/result"):
            index = int(req.url.params["index"]) - 1
            self.downloads.append(index)
            return httpx.Response(200, content=self.raw[index], headers={"x-content-sha256": self.outputs[index]["sha256"]})
        return httpx.Response(200, json=dict(schema_version=1, call_id="call_abcdef", account_id="default",
                                            accepted=True, state="succeeded", outputs=self.outputs))

    def publish(self, tasks, job, actor, receipt, data):
        if self.fail_after == len(self.commits):
            self.fail_after = None
            raise httpx.ReadError("crash")
        self.commits.append(receipt["candidate_index"])
        return dict(artifact_id=str(uuid4()), store_id=str(uuid4()), version_id=str(uuid4()))

    def manager(self):
        return TaskQueueManager(TaskStore(self.root / "tasks.db"), ArtifactStore(self.root / "artifacts"), Mock(), Mock(),
                                midjourney_channel=self.channel, google_authorize=Mock(return_value=self.actor))

    def create(self, manager, key="key"):
        params = manager.prepare("midjourney", self.project, dict(prompt="square", action="generate", aspect_ratio="1:1"))
        task = manager.tasks.create(self.project, key, "midjourney", params)
        manager.tasks.claim_task(task.task_id)
        return TaskJob(task.task_id, self.project, "midjourney", "generate", params)

    def test_resume_each_partial_commit_without_rewriting(self):
        for count in (1, 2, 3):
            with self.subTest(count=count):
                manager = self.manager()
                job = self.create(manager, str(count))
                self.commits = []
                self.fail_after = count
                before = self.posts
                with self.assertRaises(httpx.ReadError):
                    manager._execute_channel(job)
                self.assertEqual(manager.tasks.get(job.task_id).status, "running")
                manager = self.manager()
                manager.tasks.recover_hanging_tasks()
                manager._recover_channel_unknown(manager.tasks.get(job.task_id))
                task = manager.tasks.get(job.task_id)
                rows = manager.tasks.channel_outputs(job.task_id)
                self.assertEqual(task.status, "completed")
                self.assertEqual(self.commits, [0, 1, 2, 3])
                self.assertEqual(self.posts - before, 1)
                self.assertEqual(task.artifact_id, rows[0]["artifact_id"])
                self.assertEqual(task.request_params["metadata"]["extra_artifact_ids"], [r["artifact_id"] for r in rows[1:]])
                changed = dict(self.outputs[0], sha256="0" * 64)
                with self.assertRaisesRegex(ValueError, "artifact_identity_mismatch"):
                    manager.tasks.channel_output_prepare(job.task_id, "call_abcdef", 0, changed)

    def test_mismatch_closes_first_validation(self):
        self.remote_digest = "wrong"
        with self.assertRaisesRegex(ValueError, "capability_not_supported"):
            self.create(self.manager())
        self.assertEqual(self.posts, 0)
        self.assertEqual(self.channel.first_validation_status, "first_validation_mismatch")
        from src.providers.midjourney import validation_config
        expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
        fast_cfg, fast_digest = validation_config(json.dumps(dict(capabilities=["mj.v8_2.generate"], projectIds=["proj-1"], maxCalls=2, expiresAt=expiry, speed="fast")))
        self.assertTrue(bool(fast_cfg and fast_digest))
        turbo_cfg, turbo_digest = validation_config(json.dumps(dict(capabilities=["mj.v8_2.generate"], projectIds=["proj-1"], maxCalls=2, expiresAt=expiry, speed="turbo")))
        self.assertEqual((turbo_cfg, turbo_digest), ({}, ""))

    def test_three_value_accepted(self):
        for accepted in (None, False, True):
            self.channel.status(dict(schema_version=1, call_id="call_abc", account_id="default", accepted=accepted))
        for accepted in (0, 1, "true"):
            with self.assertRaises(ChannelUnavailable):
                self.channel.status(dict(schema_version=1, call_id="call_abc", account_id="default", accepted=accepted))

    def test_budget_and_unverified_adapters(self):
        for params in (dict(action="edit"), dict(action="inpaint"), dict(upscale="2k"), dict(budget_limit="1"), dict(budget_limit="1", budget_unit="USD")):
            with self.assertRaises(ValueError):
                normalize(dict(prompt="x", action="generate") | params)
        self.assertEqual(normalize(dict(prompt="x", action="generate", budget_limit="1.5", budget_unit="gpu_minutes"))["budget_limit"], "1.5")
        v9_norm = normalize(dict(prompt="complex blueprint", action="generate", model="midjourney-v9", thinking=True, raw=True, hd=True))
        self.assertEqual(v9_norm["capability_id"], "mj.v9.generate")
        self.assertTrue(v9_norm["thinking"])
        v82_norm = normalize(dict(prompt="legacy frame", action="generate", model="midjourney-v8.2"))
        self.assertEqual(v82_norm["capability_id"], "mj.v8_2.generate")
        with self.assertRaises(ValueError):
            normalize(dict(prompt="legacy frame", action="generate", model="midjourney-v8.2", thinking=True))

    def test_first_validation_quota_is_atomic_and_durable(self):
        manager = self.manager()
        jobs = [self.create(manager, str(i)) for i in range(10)]
        def reserve(job):
            try:
                return manager.tasks.midjourney_intent(job.task_id, job.params)
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=10) as pool:
            self.assertEqual(sum(pool.map(reserve, jobs)), 3)
        manager = self.manager()
        with self.assertRaisesRegex(ValueError, "capability_not_supported"):
            job = self.create(manager, "eleven")
            manager.tasks.midjourney_intent(job.task_id, job.params)

    def test_disabled_discovery_never_uses_apimart(self):
        manager = self.manager()
        manager.channel_directory = Mock()
        manager.channel_directory.resolve.return_value = None
        manager.apimart_channel = Mock()
        with self.assertRaisesRegex(ValueError, "channel_disabled"):
            self.create(manager)
        manager.apimart_channel.submit.assert_not_called()

    def test_public_create_transmits_gpu_minutes_and_account(self):
        import asyncio
        from src import server
        manager = self.manager()
        with patch.object(server, "queue_manager", manager), patch.object(server, "tasks", manager.tasks):
            async def create():
                await server.image_create(engine="midjourney", project_id=self.project, idempotency_key="public",
                    prompt="square", aspect_ratio="1:1", channel_account_id="default", budget_limit="1.5", budget_unit="gpu_minutes")
                return await manager._queue.get()
            job = asyncio.run(create())
        self.assertEqual(job.params["budget_unit"], "gpu_minutes")
        self.assertEqual(job.params["channel_account_id"], "default")

    def test_delete_all_candidates_descending_and_retry_missing(self):
        manager = self.manager()
        job = self.create(manager)
        manager._execute_channel(job)
        task = manager.tasks.get(job.task_id)
        deleted = []
        def remove(req):
            self.assertEqual(req.method, "DELETE")
            deleted.append(req.url.path.rsplit("/", 1)[-1])
            return httpx.Response(404)
        rows = manager.tasks.channel_outputs(task.task_id)
        with httpx.Client(transport=httpx.MockTransport(remove)) as client, patch.object(self.channel, "client", client), patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="https://artifact.invalid", IMAGE_ARTIFACT_SERVICE_TOKEN="x"*32):
            self.channel.delete_outputs(manager, task)
            self.channel.delete_outputs(manager, task)
        expected = [json.loads(r["content_ref"])["version_id"] for r in reversed(rows)]
        self.assertEqual(deleted, expected + expected)
        manager.tasks.delete_task(task.task_id)
        self.assertEqual(manager.tasks.channel_outputs(task.task_id), [])

    def test_upload_commit_reply_loss_and_expiry_keep_write_id(self):
        manager = self.manager()
        job = self.create(manager)
        receipt = manager.tasks.channel_output_prepare(job.task_id, "call_abcdef", 0, self.outputs[0])
        upload = str(uuid4())
        committed = False
        expire = False
        writes, puts = [], []
        version = dict(artifact_id=str(uuid4()), store_id=str(uuid4()), version_id=str(uuid4()),
            source=dict(kind="task_output", service_id="image", project_id=job.project_id, run_id=job.task_id, task_id=receipt["write_id"]),
            sha256=receipt["sha256"], size=len(self.raw[0]), mime=receipt["mime"],
            organization_id=self.actor["organization_id"], created_by=self.actor["user_id"])
        def handle(req):
            nonlocal committed, expire
            if req.method == "POST" and req.url.path.endswith("/uploads"):
                writes.append(json.loads(req.content)["write_id"])
                return httpx.Response(200, json=dict(upload_id=upload))
            if req.method == "GET":
                if expire:
                    expire = False
                    return httpx.Response(410)
                return httpx.Response(200, json=dict(state="committed" if committed else "prepared"))
            if req.method == "PUT":
                puts.append(req.content)
                return httpx.Response(200)
            if not committed:
                committed = True
                raise httpx.ReadError("commit reply lost")
            return httpx.Response(200, json=version)
        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client), patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="https://artifact.invalid", IMAGE_ARTIFACT_SERVICE_TOKEN="x"*32):
            publish = lambda: MidjourneyChannel.publish(self.channel, manager.tasks, job, self.actor, manager.tasks.channel_outputs(job.task_id)[0], self.raw[0])
            with self.assertRaises(httpx.ReadError):
                publish()
            self.assertEqual(publish()["version_id"], version["version_id"])
            expire = True
            self.assertEqual(publish()["version_id"], version["version_id"])
        self.assertEqual(writes, [receipt["write_id"], receipt["write_id"]])
        self.assertEqual(puts, [self.raw[0]])

    def test_atomic_receipts_reject_changed_identity(self):
        manager = self.manager()
        job = self.create(manager)
        manager.tasks.channel_outputs_prepare(job.task_id, "call_abcdef", self.outputs)
        changed = [dict(o) for o in self.outputs]
        changed[3]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "artifact_identity_mismatch"):
            manager.tasks.channel_outputs_prepare(job.task_id, "call_abcdef", changed)
        self.assertEqual(len(manager.tasks.channel_outputs(job.task_id)), 4)
        self.assertEqual(manager.tasks.channel_outputs(job.task_id)[3]["sha256"], self.outputs[3]["sha256"])

    def test_no_available_account_is_terminal_without_fallback(self):
        manager = self.manager()
        job = self.create(manager)
        original = self.handle
        def handle(req):
            if req.method == "POST":
                self.posts += 1
                return httpx.Response(409, json=dict(schema_version=1, error=dict(code="channel_unavailable", reason="no_available_account")))
            return original(req)
        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            manager._execute_channel(job)
        task = manager.tasks.get(job.task_id)
        self.assertEqual(task.status, "failed")
        self.assertEqual(task.error, "no_available_account")
        self.assertEqual(task.engine, "midjourney")
        self.assertEqual(self.posts, 1)
        self.assertEqual(self.downloads, [])

    def test_account_changes_only_before_submission(self):
        manager = self.manager()
        job = self.create(manager)
        manager.tasks.midjourney_account(job.task_id, "default")
        manager.tasks.midjourney_account(job.task_id, "acct_12345678", locked=True)
        with self.assertRaisesRegex(ValueError, "channel_account_mismatch"):
            manager.tasks.midjourney_account(job.task_id, "default")
        self.assertEqual(manager.tasks.get(job.task_id).request_params["account_id"], "acct_12345678")
