import asyncio
import io
from PIL import Image
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from src import server
from src.artifacts import ArtifactStore
from src.providers.channel import ChannelUnavailable
from src.queue import TaskQueueManager
from src.tasks import TaskConflict, TaskStore


class ImageOrderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.store = TaskStore(root / "tasks.db")
        self.channel = Mock(endpoint="https://channel.test")
        self.authorize = Mock(return_value=dict(organization_id="org", user_id="user"))
        self.queue = TaskQueueManager(self.store, ArtifactStore(root), Mock(), Mock(),
                                      chatgpt_channel=self.channel, google_authorize=self.authorize)
        self.args = dict(project_id="project-test", idempotency_key="original", prompt="Sky", engine="codex")

    def use_station(self):
        import httpx
        import json
        import os
        from src.providers.comfyui import new_uuid7

        versions = {}
        self.enterContext(patch.object(server, "authorize", return_value=self.authorize.return_value))
        self.puts = []
        self.lose_put = False
        self.committed = set()
        self.designations = []

        def station(request):
            if request.url.path == "/v2/artifacts/generation-originals":
                self.designations.append(json.loads(request.content)["output_id"])
                upload = json.loads(request.content)["upload"]
                key = new_uuid7()
                versions[key] = dict(**upload, store_id=new_uuid7(), artifact_id=new_uuid7(),
                                     version_id=new_uuid7(), created_by="user", organization_id="org")
                return httpx.Response(200, json=dict(upload_id=key))
            if request.url.path == "/v2/artifacts/media/resolve":
                fixed = json.loads(request.content)["artifact_id"]
                return httpx.Response(200, json=next(v for v in versions.values() if "vfa1_"+v["version_id"] == fixed))
            if request.method == "GET":
                key = request.url.path.split("/")[-1]
                if key in self.committed:
                    return httpx.Response(200, json=dict(state="committed", upload_id=key,
                        artifact_id=versions[key]["artifact_id"], version_id=versions[key]["version_id"]))
                return httpx.Response(200, json=dict(state="prepared"))
            if request.method == "PUT":
                self.puts.append(request.read())
                if self.lose_put:
                    raise httpx.ReadError("lost response")
                return httpx.Response(200)
            key = request.url.path.split("/")[-2]
            self.committed.add(key)
            return httpx.Response(200, json=versions[key])

        self.enterContext(patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="https://artifact.test",
                                     IMAGE_ARTIFACT_SERVICE_TOKEN="t"*40))
        self.enterContext(patch("src.channel_authority.create_client",
                               side_effect=lambda timeout: httpx.Client(transport=httpx.MockTransport(station))))

    def test_capabilities_follow_configured_adapter_and_operation(self):
        engines = self.queue._build_capabilities(probe_remote=False)["engines"]
        by_name = {item["engine"]: item["order_capabilities"] for item in engines}
        self.assertEqual(set(by_name["codex"]), {"generate", "edit", "inpaint", "create_set"})
        self.assertTrue(by_name["codex"]["generate"]["track_original_request"])
        self.assertFalse(by_name["codex"]["generate"]["cancel"])
        for name in ("gemini", "comfyui", "image-sr", "moss-image", "google-flow"):
            self.assertEqual(by_name[name], {})
        self.queue.channel_directory = Mock()
        self.queue.channel_directory.resolve.side_effect = lambda n, op: self.channel.endpoint if op == "image.generate" else None
        enabled = self.queue._order_capabilities(dict(engine="codex", enabled=True))
        self.assertEqual(set(enabled), {"generate", "create_set"})

    def test_lost_ack_replay_after_restart_never_submits_again(self):
        self.channel.submit.return_value = dict(accepted=None, state="acceptance_unknown", call_id=None)
        self.channel.recover.return_value = dict(accepted=True, state="in_progress", call_id="original-call")
        with patch.object(server, "tasks", self.store), patch.object(server, "queue_manager", self.queue), \
             patch.object(server, "_authorize_task_operation"), patch.object(server, "_is_task_nsfw", return_value=False):
            response = asyncio.run(server.image_create(**self.args))
            first = response.structured_content
            job = self.queue._queue.get_nowait()
            self.assertTrue(self.store.claim_task(job.task_id))
            self.assertEqual(self.store.get(job.task_id).order_id, first["order_id"])
            self.queue._execute_channel(job)
            self.queue.tasks = server.tasks = TaskStore(self.store.db_path)
            unknown = asyncio.run(server.image_generate(**self.args)).structured_content
            self.assertTrue(unknown["reconciliation_required"])
            with self.assertRaisesRegex(TaskConflict, "generation_order_retained"):
                self.store.delete_task(job.task_id, confirmed_terminal=True)
            waited = asyncio.run(server.image_generate(**self.args, wait_seconds=.01)).structured_content
            self.assertEqual(waited["order_id"], first["order_id"])
            self.assertEqual(waited["task_id"], first["task_id"])
            self.assertTrue(waited["timed_out"])
            self.assertFalse(waited["reconciliation_required"])
            replay = asyncio.run(server.image_create(**self.args)).structured_content
            self.assertEqual(replay["order_id"], first["order_id"])
            with self.assertRaises(TaskConflict):
                asyncio.run(server.image_create(**dict(self.args, prompt="Moon")))
            with self.assertRaises(TaskConflict):
                asyncio.run(server.image_generate(**dict(self.args, engine="gemini")))
            self.channel.endpoint = "https://other.test"
            with self.assertRaises(ChannelUnavailable):
                self.queue._recover_channel_task(self.store.get(job.task_id))
            self.channel.submit.assert_called_once()
            self.channel.recover.assert_called_once()
            self.assertTrue(self.queue._queue.empty())

    def test_identity_and_submission_are_fenced(self):
        params = self.queue.prepare("codex", "project-test", dict(prompt="Sky", action="generate"))
        task = self.store.create("project-test", "key", "codex", params)
        self.assertTrue(task.order_id.startswith("image_order_"))
        self.assertTrue(self.store.claim_task(task.task_id))
        self.assertTrue(self.store.channel_intent(task.task_id))
        self.assertFalse(TaskStore(self.store.db_path).channel_intent(task.task_id))
        self.store.record_channel_call_meta(task.task_id, dict(channel_call_id="first"))
        with self.assertRaisesRegex(ValueError, "channel_call_mismatch"):
            self.store.record_channel_call_meta(task.task_id, dict(channel_call_id="second"))
        self.assertEqual(self.store.create("project-test", "key", "codex", params).order_id, task.order_id)
        with self.assertRaises(TaskConflict):
            self.store.create("project-test", "key", "codex", dict(params, prompt="Changed"))
        local = self.store.create("project-test", "other", "image-sr", dict(action="upscale"))
        self.assertIsNone(local.order_id)

    def test_three_turn_order_keeps_session_and_recovers_only_second(self):
        self.use_station()
        stream = io.BytesIO()
        Image.new("RGB", (16, 9), "red").save(stream, "PNG")
        data = stream.getvalue(), "image/png"
        self.channel.submit.side_effect = [dict(accepted=True, state="completed", call_id=f"call-{n}") for n in (1, 2, 3)]
        self.channel.result.side_effect = [data, ChannelUnavailable("timeout"), data, data]

        async def dispatch(task_id, project_id, engine, action, params):
            from src.queue import TaskJob
            self.assertTrue(self.store.claim_task(task_id))
            self.queue._execute_channel(TaskJob(task_id, project_id, engine, action, params))

        args = dict(project_id="project-test", idempotency_key="group", prompts=["a", "b", "c"])
        with patch.object(server, "tasks", self.store), patch.object(server, "artifacts", self.queue.artifacts), \
             patch.object(server, "queue_manager", self.queue), patch.object(self.queue, "enqueue", side_effect=dispatch), \
             patch.object(server, "_authorize_task_operation"), patch.object(server, "_is_task_nsfw", return_value=False), \
             patch.object(server, "_active_ratings") as ratings:
            ratings.return_value.is_nsfw.return_value = False
            first = asyncio.run(server.image_create_set(**args)).structured_content
            self.assertEqual(first["completed"], 2)
            self.assertEqual(first["failed"], 1)
            self.assertEqual([e["index"] for e in first["items"]], [1, 2, 3])
            second = first["items"][1]["task_id"]
            summary = server.image_status(second).structured_content["order"]
            self.assertEqual((summary["readable_count"], summary["missing_count"]), (2, 1))
            self.assertEqual(summary["outputs"][1]["generation"], "completed")
            self.assertTrue(summary["outputs"][1]["can_recover"])
            page = server.image_list(view="orders", order_filter="partial", limit=1).structured_content
            self.assertEqual(page["orders"], [summary])
            from src.dashboard import _list_tasks_from_params
            from types import SimpleNamespace
            import json
            state = SimpleNamespace(tasks=self.store, artifacts=self.queue.artifacts,
                                    queue_manager=self.queue, ratings=None)
            request = SimpleNamespace(headers={}, app=SimpleNamespace(state=state))
            with patch("src.dashboard.check_auth", return_value=True), patch(
                    "src.dashboard._authorize_dashboard_project", return_value=None) as access:
                async def orders():
                    response = await _list_tasks_from_params(request, dict(view="orders", status="partial"))
                    return json.loads(response.body)
                visible = asyncio.run(orders())
                self.assertEqual(visible["total"], 1)
                self.assertEqual(visible["orders"][0]["recoverable"], 1)
                self.assertEqual(visible["orders"][0]["outputs"], summary["outputs"])
                access.return_value = SimpleNamespace(status_code=403)
                self.assertEqual(asyncio.run(orders())["total"], 0)
            self.assertEqual(server.image_list(view="orders", limit=1, offset=1).structured_content["orders"], [])
            third = server.image_result(second, turn=3, output_index=0).structured_content
            self.assertTrue(third["artifact_id"].startswith("vfa1_"))
            self.assertEqual(third["artifact_id"], third["outputs"][0]["station_receipt"]["artifact_id"])
            with patch.object(server, "_authorize_task_operation", side_effect=PermissionError):
                self.assertEqual(server.image_list(view="orders").structured_content["total"], 0)
            again = asyncio.run(server.image_wait(second, 1)).structured_content
            self.assertTrue(again["needs_attention"])
            self.assertFalse(again["timed_out"])
            with patch.object(server, "authorize", return_value=self.authorize.return_value):
                evidence = server.image_result(second, execution_proof_only=True).structured_content
                self.assertEqual(evidence["execution_proof"]["order_id"], first["order_id"])
            self.assertEqual(first["items"][1]["phase"], "collection_failed")
            for item in first["items"]:
                self.assertEqual(self.store.get(item["task_id"]).order_id, first["order_id"])
            self.queue.tasks = server.tasks = TaskStore(self.store.db_path)
            replay = asyncio.run(server.image_create_set(**args)).structured_content
            self.assertEqual(first, replay)
            self.assertEqual(self.channel.result.call_count, 3)
            with self.assertRaises(PermissionError):
                self.queue.recover_original(second, dict(organization_id="wrong", user_id="user"), "b"*32)
            for _ in range(2):
                recovered = self.queue.recover_original(second, self.authorize.return_value, "a"*32)
                self.assertEqual(recovered.status, "completed")
            self.assertEqual(self.channel.result.call_args.args[-1], "call-2")
            done = asyncio.run(server.image_create_set(**args)).structured_content
            self.assertEqual(done["completed"], 3)
            self.assertEqual(done["session_id"], first["session_id"])
            with self.assertRaises(TaskConflict):
                asyncio.run(server.image_create_set(**dict(args, prompts=["a", "x", "c"])))
            self.assertEqual(self.channel.submit.call_count, 3)
            self.assertEqual(self.channel.result.call_count, 4)

    def test_edit_and_inpaint_pin_sources_before_submit(self):
        self.use_station()
        from src.queue import TaskJob
        from src.order_media import derivative
        def image(name, size, project="project-test"):
            stream = io.BytesIO()
            Image.new("RGB", size, "red").save(stream, "PNG")
            return self.queue.artifacts.create_from_bytes(project, name, stream.getvalue())
        original = image("base.png", (12, 9))
        bad = image("bad.png", (11, 9))
        other = image("other.png", (12, 9), "other-project")
        mask = image("mask.png", (12, 9))
        inputs = dict(prompt="Sky", action="inpaint", source_artifact_id=original.artifact_id)
        for invalid, reason in [(bad, "mask_size_mismatch"), (other, "source_unavailable")]:
            with self.assertRaisesRegex(ValueError, reason):
                self.queue.prepare("codex", "project-test", dict(inputs, mask_artifact_id=invalid.artifact_id))
        self.channel.submit.assert_not_called()
        prepared = self.queue.prepare("codex", "project-test", dict(inputs, mask_artifact_id=mask.artifact_id))
        rec = self.store.create("project-test", "masked", "codex", prepared)
        self.assertTrue(self.store.claim_task(rec.task_id))
        self.channel.submit.return_value = dict(accepted=True, state="completed", call_id="edit-1")
        result = self.queue.artifacts.content_path(bad).read_bytes()
        self.channel.result.side_effect = [ChannelUnavailable("timeout"), (result, "image/png")]
        self.queue._execute_channel(TaskJob(rec.task_id, rec.project_id, rec.engine, "inpaint", prepared))
        newer = image("base.png", (15, 9))
        done = self.queue.recover_original(rec.task_id, self.authorize.return_value, "d"*32)
        self.assertEqual(done.status, "completed")
        output = self.queue.artifacts.get(done.artifact_id, done.project_id)
        refs = output.metadata["derivation"]["inputs"]
        self.assertEqual([ref["artifact_id"] for ref in refs], [original.artifact_id, mask.artifact_id])
        self.assertNotEqual(newer.sha256, refs[0]["sha256"])
        self.assertEqual(refs[0]["sha256"], original.sha256)
        self.channel.submit.assert_called_once()
        evidence = dict(order_inputs=refs, scale=2)
        self.assertFalse(derivative(evidence, 23, 18)["derivation"]["scale_matches"])
        self.assertTrue(derivative(evidence, 24, 18)["derivation"]["scale_matches"])

    def test_historical_limit_is_read_only_for_retries(self):
        for engine in ("codex", "grok", "midjourney"):
            params = dict(prompt="Sky", channel_runtime=engine)
            old = dict(params, budget_limit="7")
            if engine == "midjourney":
                old["budget_unit"] = "gpu_minutes"
            task = self.store.create("project-test", engine, engine, old)
            with patch.object(server, "tasks", self.store), patch.object(server, "queue_manager") as manager:
                prior = asyncio.run(server._submit_task("project-test", engine, engine, None, "generate", params))
                self.assertEqual(task.task_id, prior.task_id)
                manager.enqueue.assert_not_called()
            with self.assertRaises(TaskConflict):
                self.store.create("project-test", engine, engine, dict(params, prompt="Changed"))
            self.assertEqual(self.store.get(task.task_id).request_params["budget_limit"], "7")

    def test_historical_set_uses_saved_turn_and_detects_changed_intent(self):
        intent = dict(prompts=["a", "b"], actor=self.authorize.return_value)
        group = self.store.open_set("project-test", "legacy", dict(intent, budget_limit="7", budget_unit=None), None)
        params = dict(channel_runtime="chatgpt", prompt="a", budget_limit="7", session_id=group["session_id"],
                      order_set=dict(order_id=group["order_id"], index=1, total=2))
        self.store.create("project-test", "legacy-01", "codex", params)
        replay = self.store.open_set("project-test", "legacy", intent, None)
        self.assertTrue(replay["historical"])
        self.assertTrue(self.store.has_order_turn("project-test", replay["order_id"], "legacy-01"))
        self.assertFalse(self.store.has_order_turn("project-test", replay["order_id"], "legacy-02"))
        with self.assertRaises(TaskConflict):
            self.store.open_set("project-test", "legacy", dict(intent, prompts=["a", "c"]), None)

    def test_group_cancel_keeps_completed_and_blocks_future_turns(self):
        actor = self.authorize.return_value
        intent = dict(prompts=["a", "b", "c"], actor=actor)
        group = self.store.open_set("project-test", "group", intent, None)
        def member(index):
            params = self.queue.prepare("codex", "project-test", dict(prompt="Sky", action="generate"))
            params.update(order_set=dict(order_id=group["order_id"], index=index, total=3), session_id=group["session_id"])
            return self.store.create("project-test", f"group-{index:02d}", "codex", params)
        started = member(1)
        self.assertTrue(self.store.claim_task(started.task_id))
        self.assertTrue(self.store.channel_intent(started.task_id))
        pending = member(2)
        with patch.object(server, "tasks", self.store), patch.object(server, "artifacts", self.queue.artifacts), \
             patch.object(server, "_authorize_task_operation"), patch.object(server, "_is_task_nsfw", return_value=False), \
             patch.object(server, "_active_ratings"):
            reply = server.image_cancel(started.task_id).structured_content
            self.assertFalse(reply["canceled"])
            self.assertEqual(reply["cancellation"], "unsupported")
            self.assertEqual(self.store.get(pending.task_id).status, "canceled")
            with self.assertRaises(TaskConflict):
                member(3)
            self.store.update_status(started.task_id, "completed", phase="completed")
            self.assertEqual(server.image_cancel(started.task_id).structured_content["status"], "completed")

    def test_original_explicit_and_protected_by_digest(self):
        self.use_station()
        from src.queue import TaskJob
        stream = io.BytesIO()
        Image.new("RGB", (12, 12), "red").save(stream, "PNG")
        raw = stream.getvalue()
        params = self.queue.prepare("codex", "project-test", dict(prompt="Sky", action="generate",
                                    aspect_ratio="16:9"))
        task = self.store.create("project-test", "original", "codex", params)
        self.store.claim_task(task.task_id)
        self.channel.submit.return_value = dict(accepted=True, state="completed", call_id="call")
        self.channel.result.return_value = (raw, "image/png")
        self.queue._execute_channel(TaskJob(task.task_id, task.project_id, task.engine, "generate", params))
        with patch.object(server, "tasks", self.store), patch.object(server, "artifacts", self.queue.artifacts), \
             patch.object(server, "_authorize_task_operation"), patch.object(server, "_is_task_nsfw", return_value=False), \
             patch.object(server, "_active_ratings") as ratings:
            ratings.return_value.is_nsfw.return_value = False
            default = server.image_result(task.task_id).structured_content
            self.assertEqual(default["outputs"], [])
            self.assertNotIn("download_path", default)
            original = server.image_result(task.task_id, original=True, output_index=0).structured_content
            self.assertEqual(original["validation"], "mismatch")
            asset = self.queue.artifacts.get(self.store.get(task.task_id).artifact_id, task.project_id)
            self.assertEqual(self.queue.artifacts.content_path(asset).read_bytes(), raw)
            from src.order_delivery import deliver, details
            import base64
            saved = self.store.get(task.task_id)
            def run(kind, **kwargs):
                return deliver(self.store, self.queue.artifacts, ratings.return_value, saved, kind,
                               dict(source_sha256=asset.sha256, output_index=0, **kwargs),
                               recheck=lambda: self.authorize.return_value)
            check = run("revalidate", operation_id="c"*32)
            self.assertEqual(check["validation"], "mismatch")
            self.assertEqual(run("revalidate", operation_id="c"*32), check)
            import httpx
            self.lose_put = True
            with self.assertRaises(httpx.ReadError):
                run("correct", method="pad", operation_id="b"*32)
            self.assertIsNone(details(self.store, saved, original)["correction"])
            self.lose_put = False
            with self.assertRaises(TaskConflict):
                run("correct", method="stretch", operation_id="a"*32)
            derived = run("correct", method="pad", operation_id="b"*32)
            self.assertEqual(self.designations, ["0", "0:corrected"])
            self.assertEqual(len(self.puts), 2)
            self.assertEqual(derived["validation"], "passed")
            self.assertEqual(derived["source_artifact_id"], original["station_receipt"]["artifact_id"])
            self.assertNotEqual(derived["station_receipt"]["artifact_id"], derived["source_artifact_id"])
            self.assertEqual(derived["station_receipt"]["sha256"], derived["sha256"])
            self.assertEqual(run("correct", method="pad", operation_id="b"*32), derived)
            with self.assertRaises(ValueError):
                deliver(self.store, self.queue.artifacts, ratings.return_value, saved, "correct",
                        dict(source_sha256=asset.sha256, output_index=0, operation_id="b"*32, method="pad"),
                        recheck=lambda: dict(user_id="stranger", organization_id="org"))
            self.assertEqual(len(details(self.store, saved, original)["checks"]), 2)
            self.assertEqual(base64.b64decode(run("read", version="original", index=0)["data_b64"]), raw)
            image = Image.open(io.BytesIO(base64.b64decode(run("read", version="corrected", index=0)["data_b64"])))
            self.assertEqual(image.size, (21, 12))
            with self.assertRaises(TaskConflict):
                run("correct", method="stretch", operation_id="a"*32)
            self.queue.artifacts.content_path(asset).write_bytes(b"x"*len(raw))
            with self.assertRaises(ValueError):
                run("read", version="original", index=0)
            self.queue.artifacts.remove_local(asset.artifact_id, task.project_id)
            replay = asyncio.run(server.mcp.call_tool("image.result", dict(task_id=task.task_id, original=True)))
            self.assertEqual(replay.structured_content["artifact_id"], original["artifact_id"])
            self.assertEqual(len(self.puts), 2)
            with patch.object(self.store, "station_output", return_value=None):
                restored = server.image_result(task.task_id, original=True)
                self.assertEqual(restored.structured_content, original)
                self.committed.clear()
                lost = server.image_result(task.task_id, original=True)
                self.assertTrue(lost.is_error)
                self.assertEqual(lost.structured_content["order_id"], task.order_id)
                self.assertNotIn("artifact_id", lost.structured_content)
            self.channel.submit.assert_called_once()
            self.channel.result.assert_called_once()

    def test_interrupted_central_handoff_uses_same_original_and_receipt(self):
        import httpx
        import json
        import os
        from src.providers.comfyui import new_uuid7
        from src.queue import TaskJob
        stream = io.BytesIO()
        Image.new("RGB", (16, 9), "green").save(stream, "PNG")
        raw = stream.getvalue()
        params = self.queue.prepare("codex", "project-test", dict(prompt="Sky", action="generate"))
        task = self.store.create("project-test", "handoff", "codex", params)
        self.store.claim_task(task.task_id)
        self.channel.submit.return_value = dict(accepted=True, state="completed", call_id="fixed")
        self.channel.result.return_value = (raw, "image/png")
        version = dict(store_id=new_uuid7(), artifact_id=new_uuid7(), version_id=new_uuid7(),
                       created_by="user", organization_id="org")
        uploaded = []
        def station(request):
            if request.url.path == "/v2/artifacts/generation-originals":
                body = json.loads(request.content)
                self.assertEqual(body["output_id"], "0")
                self.assertEqual(body["upload"]["source"]["run_id"], task.order_id)
                version.update(body["upload"])
                return httpx.Response(200, json=dict(upload_id=new_uuid7()))
            if request.method == "PUT":
                uploaded.append(request.read())
                raise httpx.ReadError("lost acknowledgement")
            if request.method == "GET":
                return httpx.Response(200, json=dict(state="prepared"))
            self.assertTrue(request.url.path.endswith("/commit"))
            return httpx.Response(200, json=version)
        with patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="https://artifact.test",
                        IMAGE_ARTIFACT_SERVICE_TOKEN="t"*40), patch("src.channel_authority.create_client",
                        side_effect=lambda timeout: httpx.Client(transport=httpx.MockTransport(station))):
            self.queue._execute_channel(TaskJob(task.task_id, task.project_id, task.engine, "generate", params))
            self.assertEqual(self.store.get(task.task_id).phase, "collection_failed")
            result = self.queue.recover_original(task.task_id, self.authorize.return_value, "e"*32)
            self.assertEqual(result.status, "completed")
            art = self.queue.artifacts.get(result.artifact_id, task.project_id)
            self.assertEqual(art.metadata["content_ref"]["version_id"], version["version_id"])
            self.assertEqual(uploaded, [raw])
            self.channel.result.assert_called_once()
            self.channel.submit.assert_called_once()

    def test_cleanup_failed_deletes_pure_order_failures_and_retains_recoverable_orders(self):
        from src.tasks import TaskNotFound

        pure_params = self.queue.prepare("codex", "project-test", dict(prompt="Pure fail", action="generate"))
        pure_fail = self.store.create("project-test", "pure-fail-key", "codex", pure_params)
        self.store.update_status(pure_fail.task_id, "failed", error="upstream_failed", phase="failed")

        collect_params = self.queue.prepare("codex", "project-test", dict(prompt="Collect fail", action="generate"))
        collect_fail = self.store.create("project-test", "collect-fail-key", "codex", collect_params)
        self.store.update_status(collect_fail.task_id, "failed", error="download_timeout", phase="collection_failed")

        artifact_params = self.queue.prepare("codex", "project-test", dict(prompt="Has artifact", action="generate"))
        artifact_fail = self.store.create("project-test", "artifact-fail-key", "codex", artifact_params)
        self.store.update_status(
            artifact_fail.task_id, "failed", artifact_id="art_retained_1", error="partial_persistence", phase="failed"
        )

        res = self.queue.cleanup_tasks(clean_unknown=False, clean_failed=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["cleaned_failed_task_ids"], [pure_fail.task_id])
        self.assertEqual(res["cleaned_failed_count"], 1)
        self.assertEqual(set(res["retained_order_task_ids"]), {collect_fail.task_id, artifact_fail.task_id})
        self.assertEqual(res["retained_order_count"], 2)

        with self.assertRaises(TaskNotFound):
            self.store.get(pure_fail.task_id)
        self.assertEqual(self.store.get(collect_fail.task_id).status, "failed")
        self.assertEqual(self.store.get(artifact_fail.task_id).status, "failed")
