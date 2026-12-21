import asyncio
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
