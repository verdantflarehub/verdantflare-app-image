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
from src.providers.comfyui import new_uuid7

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
            self.assertEqual(body["parameters"], dict(prompt="square", ar="1:1"))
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
        return dict(artifact_id=new_uuid7(), store_id=new_uuid7(), version_id=new_uuid7())

    def manager(self):
        return TaskQueueManager(TaskStore(self.root / "tasks.db"), ArtifactStore(self.root / "artifacts"), Mock(), Mock(),
                                midjourney_channel=self.channel, google_authorize=Mock(return_value=self.actor))

    def create(self, manager, key="key"):
        params = manager.prepare("midjourney", self.project, dict(prompt="square", action="generate", aspect_ratio="1:1"))
        task = manager.tasks.create(self.project, key, "midjourney", params)
        manager.tasks.claim_task(task.task_id)
        return TaskJob(task.task_id, self.project, "midjourney", "generate", params)

    def test_submit_reason_survives_status_and_result(self):
        from src import server

        manager = self.manager()
        with (patch.object(server, "tasks", manager.tasks),
              patch.object(server, "artifacts", manager.artifacts),
              patch.object(server, "authorize", return_value=self.actor)):
            for reason in ("local_validation_rejected", "provider_submit_rejected", "prompt_moderation_rejected"):
                with self.subTest(reason=reason):
                    job = self.create(manager, reason)
                    receipt = dict(schema_version=1, call_id="call_abcdef", account_id="default",
                                   accepted=False, state="failed", reason_code=reason, body="private-marker")
                    with patch.object(self.client, "post", return_value=httpx.Response(
                            200, json=receipt, request=httpx.Request("POST", self.channel.endpoint))):
                        manager._execute_channel(job)
                    for read in (server.image_status, server.image_result):
                        value = read(task_id=job.task_id).structured_content
                        self.assertEqual(value["status"], "failed")
                        self.assertEqual(value["error"], reason)
                        self.assertNotIn("private-marker", str(value))

    def test_uncertain_submit_recovers_by_key_only(self):
        manager = self.manager()
        job = self.create(manager)
        methods = []

        def handle(req):
            if req.url.path == "/v1/capabilities":
                return self.handle(req)
            methods.append(req.method)
            if req.method == "GET":
                self.assertEqual(req.url.path, "/v1/calls/by-idempotency/" + job.task_id)
            return httpx.Response(200, json=dict(schema_version=1, call_id="call_abcdef", account_id="default",
                                                 accepted=None, state="acceptance_unknown"))

        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            manager._execute_channel(job)
            task = manager.tasks.get(job.task_id)
            self.assertEqual(task.phase, "submission_unknown")
            manager._recover_channel_unknown(task)
            self.assertEqual(manager.tasks.get(job.task_id).phase, "submission_unknown")
            self.assertEqual(methods, ["POST", "GET"])

    def test_reference_selection_discovery(self):
        manager = self.manager()
        cap = dict(capability_id="mj.v8_2.inpaint", model_id="midjourney-v8.2",
                   operation="image.inpaint", execution_state="adapter_connected_unverified")
        self.channel.catalog = dict(capabilities=[cap])
        def discover():
            with patch.object(self.channel, "capabilities"):
                engines = manager._build_capabilities()["engines"]
            engine = next(e for e in engines if e["engine"] == "midjourney")
            model = next(m for m in engine["model_catalog"] if m["model_id"] == "midjourney-v8.2")
            return model.get("reference_selection"), "inpaint" in engine["order_capabilities"]
        self.assertEqual(discover(), (None, False))
        self.channel.first_validation_status = "matched"
        self.cfg["capabilities"].append("mj.v8_2.inpaint")
        with patch.dict(os.environ, IMAGE_CHANNEL_FIRST_VALIDATION_JSON=json.dumps(self.cfg)):
            self.assertEqual(discover(), ("validation_only", False))
        cap["execution_state"] = "enabled"
        self.assertEqual(discover(), ("enabled", True))

    def test_select_roles_and_recovery(self):
        manager = self.manager()
        def add(data):
            return manager.artifacts.create_from_bytes(self.project, "test.png", data).artifact_id

        mask = Image.new("L", (8, 8))
        mask.putpixel((2, 3), 255)
        buf = io.BytesIO()
        mask.save(buf, "PNG")
        args = dict(action="inpaint", prompt="face", source_artifact_id=add(self.raw[0]),
                    mask_artifact_id=add(buf.getvalue()), reference_artifact_ids=[add(self.raw[1])])
        with self.assertRaisesRegex(ValueError, "capability_not_supported"):
            manager.prepare("midjourney", self.project, args)
        with patch.object(self.channel, "check"):
            for bad in [dict(model="midjourney-v9"), dict(mask_artifact_id=None),
                        dict(mask_artifact_id=add(self.raw[2])), dict(reference_artifact_ids=[]),
                        dict(reference_artifact_ids=[args["source_artifact_id"]])]:
                with self.assertRaises(ValueError):
                    manager.prepare("midjourney", self.project, dict(args, **bad))
            params = manager.prepare("midjourney", self.project, args)
            self.assertEqual(params["capability_id"], "mj.v8_2.inpaint")
            task = manager.tasks.create(self.project, "sel", "midjourney", params)
            manager.tasks.claim_task(task.task_id)
            job = TaskJob(task.task_id, self.project, "midjourney", "inpaint", params)
            self.fail_after = 1
            self.commits = []
            posted = []
            def capture(req):
                if req.method == "POST":
                    posted.append(json.loads(req.content))
                    return httpx.Response(200, json=dict(schema_version=1, call_id="call_abcdef",
                        account_id="default", accepted=True, state="succeeded", outputs=self.outputs))
                return self.handle(req)
            with httpx.Client(transport=httpx.MockTransport(capture)) as client, patch.object(self.channel, "client", client):
                with self.assertRaises(httpx.ReadError):
                    manager._execute_channel(job)
                manager.tasks.recover_hanging_tasks()
                manager._recover_channel_unknown(manager.tasks.get(job.task_id))
                manager.recover_original(job.task_id, self.actor, "a"*32)
            self.assertEqual(len(posted), 1)
            self.assertEqual(posted[0]["parameters"]["mode"], "inpaint")
            self.assertEqual([i["role"] for i in posted[0]["inputs"]], ["source", "mask", "image_prompt"])
            self.assertEqual(manager.tasks.get(job.task_id).status, "completed")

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
                self.assertEqual(manager.tasks.get(job.task_id).phase, "collection_failed")
                manager = self.manager()
                manager.tasks.recover_hanging_tasks()
                manager._recover_channel_unknown(manager.tasks.get(job.task_id))
                self.assertEqual(len(self.commits), count)
                stale = dict(schema_version=1, call_id="call_abcdef", account_id="default",
                             accepted=None, state="queued")
                response = httpx.Response(200, json=stale, request=httpx.Request("GET", self.channel.endpoint))
                with patch.object(self.client, "get", return_value=response):
                    current = manager.recover_original(job.task_id, self.actor, "b"*32)
                    self.assertEqual(current.phase, "collection_failed")
                    self.assertEqual(len(self.commits), count)
                manager.recover_original(job.task_id, self.actor, "a"*32)
                task = manager.tasks.get(job.task_id)
                rows = manager.tasks.channel_outputs(job.task_id)
                self.assertEqual(task.status, "completed")
                self.assertEqual(self.commits, [0, 1, 2, 3])
                for idx, row in enumerate(rows):
                    pinned = manager.tasks.station_output(task, self.actor, idx)
                    self.assertEqual(pinned["content_ref"], json.loads(row["content_ref"]))
                    self.assertEqual(pinned["sha256"], self.outputs[idx]["sha256"])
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
        for state, accepted in (("queued", None), ("queued", False), ("submitting", None),
                                ("running", True), ("failed", False), ("failed", True), ("cancelled", False)):
            self.channel.status(dict(schema_version=1, call_id="call_abc", account_id="default",
                                     state=state, accepted=accepted))
        for accepted in (0, 1, "true"):
            with self.assertRaises(ChannelUnavailable):
                self.channel.status(dict(schema_version=1, call_id="call_abc", account_id="default",
                                         state="running", accepted=accepted))

    def test_budget_and_unverified_adapters(self):
        for params in (dict(action="edit"), dict(action="inpaint"), dict(upscale="2k"), dict(budget_limit="1"), dict(budget_limit="1", budget_unit="USD")):
            with self.assertRaises(ValueError):
                normalize(dict(prompt="x", action="generate") | params)
        with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
            normalize(dict(prompt="x", action="generate", budget_limit="1.5", budget_unit="gpu_minutes"))
        v9_norm = normalize(dict(prompt="complex blueprint", action="generate", model="midjourney-v9", thinking=True, raw=True, hd=True))
        self.assertEqual(v9_norm["capability_id"], "mj.v9.generate")
        self.assertTrue(v9_norm["thinking"])
        v82_norm = normalize(dict(prompt="legacy frame", action="generate", model="midjourney-v8.2"))
        self.assertEqual(v82_norm["capability_id"], "mj.v8_2.generate")
        self.assertNotIn("speed", v82_norm)
        self.assertEqual(normalize(dict(prompt="legacy frame", action="generate", model="midjourney-v8.2", speed="FAST"))["speed"], "fast")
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

    def test_empty_native_catalog_does_not_advertise_apimart_models(self):
        manager = self.manager()
        self.channel.catalog = {"capabilities": []}
        engines = manager._build_capabilities(probe_remote=False)["engines"]
        native = next(row for row in engines if row["engine"] == "midjourney")
        self.assertEqual(native["supported_models"], [])
        self.assertEqual(native["model_catalog"], [])

    def test_native_catalog_passes_through_only_channel_titles(self):
        manager = self.manager()
        self.channel.catalog = {"capabilities": [
            dict(model_id="midjourney-v9", display_name="Channel display", card_title="Channel card"),
            dict(model_id="midjourney-v8.2"),
        ]}
        engines = manager._build_capabilities(probe_remote=False)["engines"]
        native = next(row for row in engines if row["engine"] == "midjourney")
        self.assertEqual(native["supported_models"], ["midjourney-v9", "midjourney-v8.2"])
        named, unnamed = native["model_catalog"]
        self.assertEqual(named["display_name"], "Channel display")
        self.assertEqual(named["card_title"], "Channel card")
        self.assertIsNone(unnamed["display_name"])
        self.assertIsNone(unnamed["card_title"])

    def test_personal_candidates_only_for_fresh_and_enabled_generation(self):
        manager = self.manager()
        self.channel.catalog = {"capabilities": [
            dict(capability_id="mj.v9.generate", model_id="midjourney-v9", execution_state="enabled"),
            dict(capability_id="mj.v8_2.edit", model_id="midjourney-v8.2", execution_state="enabled"),
        ]}
        def catalog(probe):
            engines = manager._build_capabilities(probe_remote=probe)["engines"]
            return next(row["model_catalog"] for row in engines if row["engine"] == "midjourney")
        with patch.object(self.channel, "capabilities"):
            self.assertTrue(all("native_candidates" not in row for row in catalog(False)))
            models = {row["model_id"]: row for row in catalog(True)}
            self.assertEqual(models["midjourney-v9"]["native_candidates"], 4)
            self.assertNotIn("native_candidates", models["midjourney-v8.2"])
            self.assertNotIn("midjourney-niji-8", models)

    def test_disabled_discovery_never_uses_apimart(self):
        manager = self.manager()
        manager.channel_directory = Mock()
        manager.channel_directory.resolve.return_value = None
        manager.apimart_channel = Mock()
        with self.assertRaisesRegex(ValueError, "channel_disabled"):
            self.create(manager)
        manager.apimart_channel.submit.assert_not_called()

    def test_v9_image_weight_submission(self):
        import asyncio
        import base64
        from src import server

        manager = self.manager()
        ref = manager.artifacts.create_from_bytes(self.project, "ref.png", self.raw[1], "image/png")
        schema = dict(type="number", minimum=0, maximum=3, default=1)
        cap = dict(capability_id="mj.v9.generate", model_id="midjourney-v9", execution_state="enabled",
                   parameter_schema={"properties": {"iw": schema}})
        sent = []

        def handle(req):
            if req.url.path == "/v1/capabilities":
                return httpx.Response(200, json=dict(schema_version=1, channel_id="midjourney", capabilities=[cap]))
            self.assertEqual(req.url.path, "/v1/calls")
            sent.append(json.loads(req.content))
            return httpx.Response(200, json=dict(schema_version=1, call_id="call_abcdef", account_id="default",
                                                accepted=True, state="running"))

        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client), \
                patch.object(server, "queue_manager", manager), patch.object(server, "tasks", manager.tasks):
            args = dict(engine="midjourney", project_id=self.project, model="midjourney-v9", prompt="portrait",
                        reference_artifact_ids=[ref.artifact_id], aspect_ratio="16:9", stylize=50, raw=True,
                        hd=True, wait_seconds=0)
            for iw in (None, 0, 1.25, 3):
                asyncio.run(server.image_create(**args, iw=iw, idempotency_key=f"weight-{iw}"))
                job = manager._queue.get_nowait()
                manager.tasks.claim_task(job.task_id)
                manager._execute_channel(job)
                body = sent[-1]
                self.assertNotIn("budget_limit", body)
                self.assertNotIn("budget_unit", body)
                self.assertNotIn("speed", body["parameters"])
                self.assertEqual(body["capability_id"], "mj.v9.generate")
                self.assertEqual(body["inputs"], [dict(role="image_prompt", ordinal=0, mime="image/png",
                                                        bytes=base64.b64encode(self.raw[1]).decode())])
                expected = dict(prompt="portrait", ar="16:9", stylize=50, raw=True, hd=True)
                if iw is not None:
                    expected["iw"] = iw
                self.assertEqual(body["parameters"], expected)
            with patch.object(self.channel, "capabilities"):
                engines = manager._build_capabilities(probe_remote=True)["engines"]
                models = next(e["model_catalog"] for e in engines if e["engine"] == "midjourney")
                self.assertEqual(next(m["iw"] for m in models if m["model_id"] == "midjourney-v9"), schema)
            cap.pop("parameter_schema")
            for iw in (-1, 3.01, 3):
                result = asyncio.run(server.image_create(**args, iw=iw, idempotency_key=f"invalid-{iw}"))
                wire = result.model_dump(by_alias=True)
                self.assertTrue(wire["isError"])
                self.assertEqual(wire["structuredContent"]["error"]["field"], "iw")
            self.assertTrue(manager._queue.empty())
            self.assertEqual(len(sent), 4)

    def test_legacy_budget_rejected_before_midjourney_submission(self):
        import asyncio
        from src import server

        manager = self.manager()
        fixed = "vfa1_" + str(new_uuid7())
        ref = manager.artifacts.create_from_bytes(self.project, "ref.png", self.raw[1], "image/png")
        with (patch.object(server, "queue_manager", manager), patch.object(server, "tasks", manager.tasks),
              patch.object(server.mcp, "resolve_inputs", return_value={fixed: ref.artifact_id}),
              patch.object(self.channel, "check") as check):
            for limit, speed in (("0", None), ("0.00", "relax"), ("5", "fast")):
                args = dict(project_id=self.project, engine="midjourney", model="midjourney-v9",
                            idempotency_key="budget-test", prompt="portrait", reference_artifact_ids=[fixed],
                            iw=3, aspect_ratio="16:9", stylize=50, raw=True, hd=True,
                            budget_limit=limit, budget_unit="gpu_minutes")
                if speed:
                    args["speed"] = speed
                reply = asyncio.run(server.mcp.call_tool("image.create", args))
                self.assertTrue(reply.is_error)
                self.assertEqual(reply.structured_content["error"]["code"], "unsupported_parameter")
                self.assertEqual(reply.structured_content["error"]["field"], "budget_limit")
                self.assertNotIn("task_id", reply.structured_content)
            check.assert_not_called()
            self.assertTrue(manager._queue.empty())
            self.assertIsNone(manager.tasks.find_submission(self.project, "budget-test"))

    def test_iw_requires_v9_image_prompt(self):
        for extra in ({}, {"reference_artifact_ids": [" "]}, {"style_references": [{"weight": 50}]},
                      {"model": "midjourney-v8.2", "reference_artifact_ids": ["ref"]}):
            with self.assertRaisesRegex(ValueError, "midjourney iw"):
                normalize(dict(prompt="portrait", action="generate", iw=3, **extra))
        with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
            normalize(dict(prompt="portrait --iw 3", action="generate", reference_artifact_ids=["ref"]))

    def test_public_create_transmits_account_without_limit(self):
        import asyncio
        from src import server
        manager = self.manager()
        with patch.object(server, "queue_manager", manager), patch.object(server, "tasks", manager.tasks):
            async def create():
                await server.image_create(engine="midjourney", project_id=self.project, idempotency_key="public",
                    prompt="square", aspect_ratio="1:1", channel_account_id="default")
                return await manager._queue.get()
            job = asyncio.run(create())
        self.assertNotIn("budget_unit", job.params)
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
            with self.assertRaisesRegex(ValueError, "generation_order_retained"):
                self.channel.delete_outputs(manager, task)
            self.assertEqual(deleted, [])
            # Simulate a pre-migration task without a generation order.
            with manager.tasks._get_conn() as conn:
                conn.execute("UPDATE tasks SET order_id=NULL, order_digest=NULL WHERE task_id=?", (task.task_id,))
            task = manager.tasks.get(task.task_id)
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
            source=dict(kind="task_output", service_id="image", project_id=job.project_id, run_id=manager.tasks.get(job.task_id).order_id, task_id=receipt["write_id"]),
            sha256=receipt["sha256"], size=len(self.raw[0]), mime=receipt["mime"],
            organization_id=self.actor["organization_id"], created_by=self.actor["user_id"])
        def handle(req):
            nonlocal committed, expire
            if req.method == "POST" and req.url.path.endswith("/generation-originals"):
                writes.append(json.loads(req.content)["upload"]["write_id"])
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
                return httpx.Response(503, json=dict(schema_version=1, error=dict(code="channel_unavailable", reason="no_available_account")))
            return original(req)
        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            manager._execute_channel(job)
        task = manager.tasks.get(job.task_id)
        self.assertEqual(task.status, "failed")
        self.assertEqual(task.error, "no_available_account")
        self.assertEqual(task.engine, "midjourney")
        self.assertEqual(self.posts, 1)
        self.assertEqual(self.downloads, [])

    def test_submit_503_requires_explicit_non_admission(self):
        manager = self.manager()
        for code, reason, rejected in [
            ("channel_unavailable", "speed_not_allowed", True),
            ("channel_unavailable", "draining", True),
            ("channel_unavailable", "browser_unavailable", True),
            ("channel_unavailable", "output_missing", False),
            ("gateway_error", "no_available_account", False),
            ("channel_unavailable", None, False),
        ]:
            with self.subTest(code=code, reason=reason):
                job = self.create(manager, str(uuid4()))
                def handle(req):
                    if req.method == "POST":
                        return httpx.Response(503, json=dict(schema_version=1, error=dict(code=code, reason=reason)))
                    return self.handle(req)
                with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
                    if rejected:
                        manager._execute_channel(job)
                        self.assertEqual(manager.tasks.get(job.task_id).error, reason)
                    else:
                        with self.assertRaises(httpx.HTTPStatusError):
                            manager._execute_channel(job)
                        self.assertEqual(manager.tasks.get(job.task_id).phase, "submitting")
                with manager.tasks._get_conn() as conn:
                    reserved = conn.execute("SELECT 1 FROM validation_admissions WHERE task_id=?", (job.task_id,)).fetchone()
                    self.assertEqual(reserved is None, rejected)

    def test_account_changes_only_before_submission(self):
        manager = self.manager()
        job = self.create(manager)
        manager.tasks.midjourney_account(job.task_id, "default")
        manager.tasks.midjourney_account(job.task_id, "acct_12345678", locked=True)
        with self.assertRaisesRegex(ValueError, "channel_account_mismatch"):
            manager.tasks.midjourney_account(job.task_id, "default")
        self.assertEqual(manager.tasks.get(job.task_id).request_params["account_id"], "acct_12345678")

    def test_edit_normalization_and_extended_parameters(self):
        v82_edit = normalize(dict(
            prompt="cinematic edit",
            action="edit",
            model="midjourney-v8.2",
            source_artifact_id="art-0123456789abcdef",
            reference_artifact_ids=["art-fedcba9876543210"],
            weird=250,
            sref="https://example.com/style.png 12345",
            sw=400,
            negative_prompt="blurry watermark",
            personalize="pcode123",
            stealth=True,
            resolution="2k",
            quality="hd",
        ))
        self.assertEqual(v82_edit["capability_id"], "mj.v8_2.edit")
        self.assertNotIn("resolution", v82_edit)
        self.assertNotIn("quality", v82_edit)
        self.assertEqual(v82_edit["weird"], 250)
        self.assertEqual(v82_edit["sw"], 400)
        self.assertEqual(v82_edit["negative_prompt"], "blurry watermark")
        self.assertEqual(v82_edit["personalize"], "pcode123")
        self.assertTrue(v82_edit["stealth"])

        niji_edit = normalize(dict(
            prompt="anime edit",
            action="edit",
            model="midjourney-niji-8",
            reference_artifact_ids=["art-1111222233334444"],
        ))
        self.assertEqual(niji_edit["capability_id"], "mj.niji_8.edit")

        with self.assertRaisesRegex(ValueError, "capability_not_supported"):
            normalize(dict(
                prompt="v9 edit forbidden",
                action="edit",
                model="midjourney-v9",
                source_artifact_id="art-0123456789abcdef",
            ))
        with self.assertRaisesRegex(ValueError, "source_artifact_required"):
            normalize(dict(prompt="missing source", action="edit", model="midjourney-v8.2"))
        with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
            normalize(dict(
                prompt="too many refs",
                action="edit",
                model="midjourney-v8.2",
                source_artifact_id="art-0000000000000001",
                reference_artifact_ids=[
                    "art-0000000000000002",
                    "art-0000000000000003",
                    "art-0000000000000004",
                    "art-0000000000000005",
                ],
            ))

    def test_execute_sends_edit_inputs_roles_and_mj_parameters(self):
        import base64
        manager = self.manager()
        src_art = manager.artifacts.create_from_bytes(self.project, "src.png", self.raw[0], "image/png")
        ref_art = manager.artifacts.create_from_bytes(self.project, "ref.png", self.raw[1], "image/png")
        captured = {}

        def handle_edit(req):
            if req.url.path == "/v1/capabilities":
                return httpx.Response(200, json=dict(
                    schema_version=1,
                    channel_id="midjourney",
                    first_validation_digest=self.remote_digest,
                    capabilities=[
                        dict(capability_id="mj.v8_2.edit", model_id="midjourney-v8.2", execution_state="enabled"),
                        dict(capability_id="mj.niji_8.generate", model_id="midjourney-niji-8", execution_state="enabled"),
                    ],
                ))
            if req.method == "POST" and req.url.path == "/v1/calls":
                captured["payload"] = json.loads(req.content)
                return httpx.Response(200, json=dict(
                    schema_version=1, call_id="call_abcdef", account_id="default",
                    accepted=True, state="running",
                ))
            return self.handle(req)

        with httpx.Client(transport=httpx.MockTransport(handle_edit)) as client, patch.object(self.channel, "client", client):
            params = manager.prepare("midjourney", self.project, dict(
                prompt="relight portrait",
                action="edit",
                model="midjourney-v8.2",
                aspect_ratio="16:9",
                speed="fast",
                source_artifact_id=src_art.artifact_id,
                reference_artifact_ids=[src_art.artifact_id, ref_art.artifact_id],
                weird=120,
                sref="https://example.com/s.png",
                sw=300,
                negative_prompt="lowres text",
                personalize="myprofile",
                stealth=True,
            ))
            task = manager.tasks.create(self.project, "edit-key", "midjourney", params, model=params["model"])
            manager.tasks.claim_task(task.task_id)
            job = TaskJob(task.task_id, self.project, "midjourney", "edit", params)
            manager._execute_channel(job)

            payload = captured["payload"]
            self.assertEqual(payload["capability_id"], "mj.v8_2.edit")
            self.assertEqual(payload["model_id"], "midjourney-v8.2")
            self.assertEqual(len(payload["inputs"]), 2)
            self.assertEqual(payload["inputs"][0], {
                "role": "source",
                "ordinal": 0,
                "mime": "image/png",
                "bytes": base64.b64encode(self.raw[0]).decode("ascii"),
            })
            self.assertEqual(payload["inputs"][1], {
                "role": "image_prompt",
                "ordinal": 1,
                "mime": "image/png",
                "bytes": base64.b64encode(self.raw[1]).decode("ascii"),
            })
            self.assertEqual(payload["parameters"], {
                "prompt": "relight portrait",
                "speed": "fast",
                "weird": 120,
                "stealth": True,
                "sref": "https://example.com/s.png",
                "personalize": "myprofile",
                "no": "lowres text",
                "sw": 300,
                "ar": "16:9",
                "mode": "edit",
            })

            # Generate with reference_artifact_ids uses image_prompt role for ordinal 0 as well
            gen_params = manager.prepare("midjourney", self.project, dict(
                prompt="character sheet",
                action="generate",
                model="midjourney-niji-8",
                reference_artifact_ids=[ref_art.artifact_id],
            ))
            gen_task = manager.tasks.create(self.project, "gen-ref-key", "midjourney", gen_params, model=gen_params["model"])
            manager.tasks.claim_task(gen_task.task_id)
            manager._execute_channel(TaskJob(gen_task.task_id, self.project, "midjourney", "generate", gen_params))
            self.assertEqual(captured["payload"]["inputs"], [{
                "role": "image_prompt",
                "ordinal": 0,
                "mime": "image/png",
                "bytes": base64.b64encode(self.raw[1]).decode("ascii"),
            }])
            self.assertNotIn("mode", captured["payload"]["parameters"])

            # Tampered artifact triggers source_integrity_failed
            manager.artifacts.content_path(src_art).write_bytes(b"corrupted")
            bad_task = manager.tasks.create(self.project, "tampered-key", "midjourney", params, model=params["model"])
            manager.tasks.claim_task(bad_task.task_id)
            with self.assertRaisesRegex(ValueError, "source_integrity_failed"):
                manager._execute_channel(TaskJob(bad_task.task_id, self.project, "midjourney", "edit", params))

    def test_unpinned_queue_reassignment_stops_at_submission(self):
        manager = self.manager()
        job = self.create(manager)
        receipt = dict(schema_version=1, call_id="call_1234", account_id="default",
                       state="queued", accepted=None, account_pinned=False)
        methods = []

        def handle(req):
            if req.url.path == "/v1/capabilities":
                return self.handle(req)
            methods.append(req.method)
            if req.method == "GET":
                self.assertEqual(req.url.path, "/v1/calls/by-idempotency/" + job.task_id)
            return httpx.Response(200, json=receipt)

        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            manager._execute_channel(job)
            self.assertFalse(manager.tasks.get(job.task_id).request_params["account_locked"])
            receipt.update(state="submitting", account_id="acct_12345678")
            manager._execute_channel(job, recovery=True)
            params = manager.tasks.get(job.task_id).request_params
            self.assertTrue(params["account_locked"])
            self.assertEqual(params["account_id"], "acct_12345678")
            receipt.update(state="running", accepted=True, account_id="default")
            with self.assertRaises(ChannelUnavailable):
                manager._execute_channel(job, recovery=True)
            receipt.update(account_id="acct_12345678", state="failed", accepted=None)
            with self.assertRaises(ChannelUnavailable):
                manager._execute_channel(job, recovery=True)
            receipt.update(state="running", accepted=True)
            manager._execute_channel(job, recovery=True)
            self.assertEqual(manager.tasks.get(job.task_id).phase, "channel_running")
            self.assertEqual(methods, ["POST", "GET", "GET", "GET", "GET"])

    def test_pinned_queue_rejects_reassignment(self):
        manager = self.manager()
        job = self.create(manager)
        job.params["channel_account_id"] = "default"
        receipt = dict(schema_version=1, call_id="call_1234", account_id="default",
                       state="queued", accepted=None, account_pinned=True)

        def handle(req):
            if req.url.path == "/v1/capabilities":
                return self.handle(req)
            return httpx.Response(200, json=receipt)

        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            manager._execute_channel(job)
            receipt.update(account_id="acct_12345678")
            with self.assertRaises(ChannelUnavailable):
                manager._execute_channel(job, recovery=True)
            task = manager.tasks.get(job.task_id)
            self.assertEqual(task.request_params["account_id"], "default")
            self.assertTrue(task.request_params["account_locked"])
            self.assertEqual(task.phase, "channel_queued")

    def test_conflicting_submit_is_not_non_admission(self):
        manager = self.manager()
        job = self.create(manager)
        def handle(req):
            if req.url.path == "/v1/capabilities":
                return self.handle(req)
            if req.method == "POST":
                return httpx.Response(409, json=dict(schema_version=1, error={"code": "idempotency_conflict"}))
            return httpx.Response(200, content=b'{"state":"running","state":"failed","schema_version":1,'
                                  b'"account_id":"default","accepted":false,"call_id":"call_1234"}')
        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            with self.assertRaises(httpx.HTTPStatusError):
                manager._execute_channel(job)
            with self.assertRaises(ChannelUnavailable):
                manager._execute_channel(job, recovery=True)
            self.assertEqual(manager.tasks.get(job.task_id).phase, "submitting")

    def test_channel_queued_phase_and_transition_to_running(self):
        import asyncio
        manager = self.manager()
        job = self.create(manager, "mj-queued-transition")
        state = {"val": "queued"}
        def handle(req):
            if req.url.path == "/v1/capabilities":
                return self.handle(req)
            if req.url.path == "/v1/calls" or req.url.path.startswith("/v1/calls/by-idempotency/"):
                return httpx.Response(200, json=dict(
                    schema_version=1,
                    call_id="call_1234abcd",
                    account_id="default",
                    accepted=False if state["val"] == "queued" else True,
                    state=state["val"],
                    outputs=[],
                ))
            return self.handle(req)
        with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(self.channel, "client", client):
            manager._execute_channel(job)
            rec_queued = manager.tasks.get(job.task_id)
            self.assertEqual(rec_queued.status, "running")
            self.assertEqual(rec_queued.phase, "channel_queued")
            initial_started = rec_queued.execution_started_at

            state["val"] = "running"
            high_cnt, low_cnt = asyncio.run(manager._collect_channels_once())
            self.assertEqual(high_cnt, 1)
            self.assertEqual(low_cnt, 0)
            rec_running = manager.tasks.get(job.task_id)
            self.assertEqual(rec_running.status, "running")
            self.assertEqual(rec_running.phase, "channel_running")
            self.assertIsNotNone(rec_running.execution_started_at)
            self.assertGreaterEqual(rec_running.execution_started_at, initial_started)

    def test_rejected_order_survives_cleanup_and_replay(self):
        import asyncio
        from src import server

        manager = self.manager()
        rejection = httpx.Response(422, json={"schema_version": 1, "error": {"code": "invalid_field"}})
        with (patch.object(server, "tasks", manager.tasks),
              patch.object(server, "queue_manager", manager),
              patch.object(server, "artifacts", manager.artifacts),
              patch.object(server, "authorize", return_value=self.actor),
              patch.object(self.client, "post", return_value=rejection) as post):
            args = dict(project_id=self.project, idempotency_key="original")
            create = dict(**args, engine="midjourney", prompt="square", aspect_ratio="1:1", wait_seconds=0)
            receipt = asyncio.run(server.image_create(**create)).structured_content
            self.assertEqual(receipt["status"], "queued")
            job = manager._queue.get_nowait()
            self.assertEqual(server.image_status(**args).structured_content["task_id"], job.task_id)
            manager.tasks.claim_task(job.task_id)
            manager._execute_channel(job)
            self.assertEqual(manager.tasks.get(job.task_id).error, "invalid_field")
            cleanup = manager.cleanup_tasks(clean_unknown=False, clean_failed=True)
            self.assertEqual(cleanup["retained_order_task_ids"], [job.task_id])
            self.assertEqual(cleanup["cleaned_failed_count"], 0)
            for name, query in (("image.status", args), ("image.status", dict(task_id=job.task_id)),
                                ("image.wait", dict(task_id=job.task_id)), ("image.result", dict(task_id=job.task_id))):
                reply = asyncio.run(server.mcp.call_tool(name, query))
                self.assertEqual(reply.structured_content["task_id"], job.task_id)
                self.assertEqual(reply.structured_content["status"], "failed")
            for view in ("tasks", "orders"):
                query = dict(project_id=self.project, view=view)
                rows = asyncio.run(server.mcp.call_tool("image.list", query)).structured_content[view]
                self.assertEqual([row["order_id"] for row in rows], [receipt["order_id"]])
            replay = asyncio.run(server.image_create(**create)).structured_content
            self.assertEqual(replay["task_id"], job.task_id)
            self.assertTrue(manager._queue.empty())
            post.assert_called_once()

    def test_missing_order_mcp_error_is_safe(self):
        import asyncio
        from src import server

        with (patch.object(server, "tasks", self.manager().tasks),
              patch.object(server, "authorize", return_value=self.actor)):
            for name, args in (("image.status", dict(project_id=self.project, idempotency_key="private-key")),
                               ("image.status", dict(task_id="private-task")),
                               ("image.wait", dict(task_id="private-task")),
                               ("image.result", dict(task_id="private-task"))):
                reply = asyncio.run(server.mcp.call_tool(name, args))
                self.assertTrue(reply.is_error)
                error = reply.structured_content["error"]
                self.assertEqual(error["code"], "submission_not_found")
                self.assertFalse(error["retryable"])
                self.assertIn("不要重复下单", error["message"])
                self.assertNotIn("private-", reply.model_dump_json())
