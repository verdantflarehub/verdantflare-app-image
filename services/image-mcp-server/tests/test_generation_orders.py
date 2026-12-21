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
        params = self.queue.prepare("codex", "project-test", dict(prompt="Sky", action="generate", budget_limit="1"))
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
            self.store.create("project-test", "key", "codex", dict(params, budget_limit="2"))
        local = self.store.create("project-test", "other", "image-sr", dict(action="upscale"))
        self.assertIsNone(local.order_id)

    def test_three_turn_order_keeps_session_and_recovers_only_second(self):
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
        inputs = dict(prompt="Sky", action="inpaint", budget_limit="1", source_artifact_id=original.artifact_id)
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
