import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import server
from src.artifacts import ArtifactStore
from src.content_rating import ContentRatingStore
from src.tasks import TaskNotFound, TaskStore


def _parse_tool_result(res) -> dict:
    return json.loads(res.content[0].text)


class TestImageWait(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.tasks = TaskStore(root / "tasks.db")
        self.tasks.ensure_ready()
        self.artifacts = ArtifactStore(root)
        self.ratings = ContentRatingStore(root / "tasks.db")
        self.ratings.ensure_ready()
        self.project_id = "019a0000-0000-7000-8000-000000000001"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _save_dummy_artifact(self, filename: str = "out.png") -> str:
        # Minimal valid 1x1 PNG
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        record = self.artifacts.create_from_bytes(
            project_id=self.project_id,
            filename=filename,
            data=png_bytes,
            metadata={"engine": "codex", "width": 1, "height": 1},
        )
        return record.artifact_id

    def test_image_wait_schema_registered(self) -> None:
        names = {t["name"] for t in server.IMAGE_TOOLS_SCHEMA}
        self.assertIn("image.wait", names)
        create_schema = next(t for t in server.IMAGE_TOOLS_SCHEMA if t["name"] == "image.create")
        self.assertIn("wait_seconds", create_schema["inputSchema"]["properties"])

    def test_image_wait_wakes_immediately_from_worker_thread_with_result(self) -> None:
        task = self.tasks.create(
            project_id=self.project_id,
            idempotency_key="wait-wake-01",
            engine="codex",
            model="gpt-image-2.6-sunburst",
            request_params={"prompt": "test"},
        )
        self.tasks.claim_task(task.task_id)
        artifact_id = self._save_dummy_artifact("wake.png")

        def finish_in_worker() -> None:
            time.sleep(0.12)
            self.tasks.update_status(
                task.task_id,
                status="completed",
                artifact_id=artifact_id,
                duration_seconds=1.25,
                phase="completed",
            )

        with patch.object(server, "tasks", self.tasks), \
             patch.object(server, "artifacts", self.artifacts), \
             patch.object(server, "_active_ratings", return_value=self.ratings), \
             patch.object(server, "_authorize_task_operation"):
            t = threading.Thread(target=finish_in_worker, daemon=True)
            t.start()
            t0 = time.monotonic()
            res = asyncio.run(server.image_wait(task.task_id, timeout_seconds=10.0))
            elapsed = time.monotonic() - t0
            t.join(timeout=2.0)

        payload = _parse_tool_result(res)
        self.assertLess(elapsed, 1.5, f"Expected immediate event wakeup, took {elapsed:.2f}s")
        self.assertEqual(payload["status"], "completed")
        self.assertFalse(payload["timed_out"])
        self.assertEqual(payload["artifact_id"], artifact_id)
        self.assertIn("result", payload)
        self.assertEqual(payload["result"]["artifact_id"], artifact_id)
        self.assertTrue(payload["result"]["download_path"].endswith(f"/{artifact_id}/content"))
        self.assertEqual(payload["result"]["duration_seconds"], 1.25)

    def test_image_wait_returns_timed_out_when_still_running(self) -> None:
        task = self.tasks.create(
            project_id=self.project_id,
            idempotency_key="wait-timeout-01",
            engine="codex",
            model="gpt-image-2.6-sunburst",
            request_params={"prompt": "slow"},
        )
        self.tasks.claim_task(task.task_id)

        with patch.object(server, "tasks", self.tasks), \
             patch.object(server, "artifacts", self.artifacts), \
             patch.object(server, "_active_ratings", return_value=self.ratings), \
             patch.object(server, "_authorize_task_operation"):
            res = asyncio.run(server.image_wait(task.task_id, timeout_seconds=0.15))

        payload = _parse_tool_result(res)
        self.assertEqual(payload["status"], "running")
        self.assertTrue(payload["timed_out"])
        self.assertNotIn("result", payload)

    def test_image_wait_returns_early_on_failed_and_needs_attention(self) -> None:
        t_fail = self.tasks.create(
            project_id=self.project_id,
            idempotency_key="wait-fail-01",
            engine="codex",
            model="gpt-image-2.6-sunburst",
            request_params={"prompt": "fail"},
        )
        self.tasks.update_status(t_fail.task_id, status="failed", error="upstream_500", phase="failed")

        t_attn = self.tasks.create(
            project_id=self.project_id,
            idempotency_key="wait-attn-01",
            engine="codex",
            model="gpt-image-2.6-sunburst",
            request_params={"prompt": "attn"},
        )
        self.tasks.update_status(t_attn.task_id, status="running", error="channel_recovery_pending", phase="submission_unknown")

        with patch.object(server, "tasks", self.tasks), \
             patch.object(server, "artifacts", self.artifacts), \
             patch.object(server, "_active_ratings", return_value=self.ratings), \
             patch.object(server, "_authorize_task_operation"), \
             patch.object(server, "_refresh_attention_task", side_effect=lambda x: x):
            p_fail = _parse_tool_result(asyncio.run(server.image_wait(t_fail.task_id, timeout_seconds=5.0)))
            p_attn = _parse_tool_result(asyncio.run(server.image_wait(t_attn.task_id, timeout_seconds=5.0)))

        self.assertEqual(p_fail["status"], "failed")
        self.assertFalse(p_fail["timed_out"])
        self.assertTrue(p_attn["needs_attention"])
        self.assertFalse(p_attn["timed_out"])

    def test_image_wait_hides_nsfw_tasks(self) -> None:
        task = self.tasks.create(
            project_id=self.project_id,
            idempotency_key="wait-nsfw-01",
            engine="codex",
            model="gpt-image-2.6-sunburst",
            request_params={"prompt": "nsfw"},
        )
        artifact_id = self._save_dummy_artifact("nsfw.png")
        self.tasks.update_status(task.task_id, status="completed", artifact_id=artifact_id, phase="completed")
        self.ratings.rate_content(
            version_id=artifact_id,
            project_id=self.project_id,
            rating="nsfw",
            rubric_version="rubric v1.0",
            evaluator_model="test",
            reasons=["test"],
            rated_by="skill:k09",
            task_id=task.task_id,
        )

        with patch.object(server, "tasks", self.tasks), \
             patch.object(server, "artifacts", self.artifacts), \
             patch.object(server, "_active_ratings", return_value=self.ratings), \
             patch.object(server, "_authorize_task_operation"):
            with self.assertRaises(TaskNotFound):
                asyncio.run(server.image_wait(task.task_id, timeout_seconds=1.0))

    def test_image_create_wait_seconds_does_not_pollute_idempotency(self) -> None:
        artifact_id = self._save_dummy_artifact("create_wait.png")

        async def fake_enqueue(task_id, *args, **kwargs):
            def complete():
                time.sleep(0.05)
                self.tasks.update_status(task_id, status="completed", artifact_id=artifact_id, duration_seconds=0.5, phase="completed")
            threading.Thread(target=complete, daemon=True).start()

        with patch.object(server, "tasks", self.tasks), \
             patch.object(server, "artifacts", self.artifacts), \
             patch.object(server, "_active_ratings", return_value=self.ratings), \
             patch.object(server, "_authorize_task_operation"), \
             patch.object(server.queue_manager, "prepare", side_effect=lambda eng, pid, p: p), \
             patch.object(server.queue_manager, "enqueue", side_effect=fake_enqueue):
            res1 = asyncio.run(server.image_create(
                prompt="hello",
                project_id=self.project_id,
                idempotency_key="idem-wait-01",
                engine="codex",
                model="gpt-image-2.6-sunburst",
                wait_seconds=5.0,
            ))
            # Retry with same idempotency_key and different wait_seconds must not conflict
            res2 = asyncio.run(server.image_create(
                prompt="hello",
                project_id=self.project_id,
                idempotency_key="idem-wait-01",
                engine="codex",
                model="gpt-image-2.6-sunburst",
                wait_seconds=10.0,
            ))

        p1 = _parse_tool_result(res1)
        p2 = _parse_tool_result(res2)
        self.assertEqual(p1["status"], "completed")
        self.assertEqual(p1["result"]["artifact_id"], artifact_id)
        self.assertEqual(p1["task_id"], p2["task_id"])
        self.assertEqual(p2["status"], "completed")


if __name__ == "__main__":
    unittest.main()
