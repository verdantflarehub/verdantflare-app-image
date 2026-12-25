import asyncio
import io
from PIL import Image
from tests.local_archive import install_station
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.artifacts import ArtifactStore
from src.queue import TaskQueueManager, _image_storage_type
from src.tasks import TaskStore


class TestTaskQueueManager(unittest.TestCase):
    def test_image_storage_type_matches_common_headers(self):
        self.assertEqual(_image_storage_type(b"\x89PNG\r\n\x1a\nrest"), (".png", "image/png"))
        self.assertEqual(_image_storage_type(b"\xff\xd8\xffrest"), (".jpg", "image/jpeg"))
        self.assertEqual(_image_storage_type(b"RIFF1234WEBPrest"), (".webp", "image/webp"))

    def test_queue_execution_and_concurrency(self):
        async def run_test():
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                tasks = TaskStore(db_path=tmp_path / "tasks.db")
                artifacts = ArtifactStore(root_dir=tmp_path / "artifacts")
                tasks.ensure_ready()
                artifacts.ensure_ready()

                actor = install_station(self)
                png = io.BytesIO()
                Image.new("RGB", (32, 32), "blue").save(png, "PNG")
                mock_codex = MagicMock()
                mock_codex.generate.return_value = b"fake-codex-img"
                mock_gemini = MagicMock()
                mock_gemini.generate.return_value = png.getvalue()

                queue_mgr = TaskQueueManager(
                    tasks=tasks,
                    artifacts=artifacts,
                    codex_provider=mock_codex,
                    gemini_provider=mock_gemini,
                    google_authorize=MagicMock(return_value=actor),
                )
                queue_mgr.worker_count = 2
                await queue_mgr.start()

                try:
                    # 1. 创建并提交任务
                    t1 = tasks.create(
                        project_id="proj-q",
                        idempotency_key="q-1",
                        engine="gemini",
                        request_params={"channel_authority": actor, "prompt": "test gemini prompt"},
                    )
                    await queue_mgr.enqueue(
                        task_id=t1.task_id,
                        project_id="proj-q",
                        engine="gemini",
                        action="generate",
                        params={"channel_authority": actor, "prompt": "test gemini prompt"},
                    )

                    # 等待队列消费
                    for _ in range(50):
                        rec = tasks.get(t1.task_id)
                        if rec.status == "completed":
                            break
                        await asyncio.sleep(0.05)

                    final_rec = tasks.get(t1.task_id)
                    self.assertEqual(final_rec.status, "completed")
                    self.assertIsNotNone(final_rec.artifact_id)
                    self.assertGreaterEqual(final_rec.duration_seconds, 0.0)

                    # 2. 测试带参考图与 aspect_ratio="9:16" 的 edit 流程
                    art_rec = artifacts.create_from_bytes(
                        project_id="proj-q",
                        filename="ref.png",
                        data=b"fake-ref-data",
                        media_type="image/png",
                    )
                    mock_codex.edit.return_value = png.getvalue()
                    t2 = tasks.create(
                        project_id="proj-q",
                        idempotency_key="q-2",
                        engine="codex",
                        request_params={
                            "channel_authority": actor,
                            "action": "edit",
                            "source_artifact_id": art_rec.artifact_id,
                            "aspect_ratio": "9:16",
                            "resolution": "2k",
                            "prompt": "test edit prompt",
                        },
                    )
                    await queue_mgr.enqueue(
                        task_id=t2.task_id,
                        project_id="proj-q",
                        engine="codex",
                        action="edit",
                        params={
                            "channel_authority": actor,
                            "source_artifact_id": art_rec.artifact_id,
                            "aspect_ratio": "9:16",
                            "resolution": "2k",
                            "prompt": "test edit prompt",
                        },
                    )

                    for _ in range(50):
                        rec2 = tasks.get(t2.task_id)
                        if rec2.status == "completed":
                            break
                        await asyncio.sleep(0.05)

                    final_rec2 = tasks.get(t2.task_id)
                    self.assertEqual(final_rec2.status, "completed")
                    mock_codex.edit.assert_called_once()
                    call_kwargs = mock_codex.edit.call_args.kwargs
                    self.assertEqual(call_kwargs["size"], "1152x2048")
                    self.assertEqual(call_kwargs["prompt"], "test edit prompt")

                    # 3. 测试 Gemini generate 透传 aspect_ratio 与 reference_artifact_ids
                    mock_gemini.generate.reset_mock()
                    t3 = tasks.create(
                        project_id="proj-q",
                        idempotency_key="q-3",
                        engine="gemini",
                        request_params={
                            "channel_authority": actor,
                            "action": "generate",
                            "prompt": "gemini portrait with reference",
                            "aspect_ratio": "9:16",
                            "reference_artifact_ids": [art_rec.artifact_id],
                        },
                    )
                    await queue_mgr.enqueue(
                        task_id=t3.task_id,
                        project_id="proj-q",
                        engine="gemini",
                        action="generate",
                        params={
                            "channel_authority": actor,
                            "action": "generate",
                            "prompt": "gemini portrait with reference",
                            "aspect_ratio": "9:16",
                            "reference_artifact_ids": [art_rec.artifact_id],
                        },
                    )
                    for _ in range(50):
                        rec3 = tasks.get(t3.task_id)
                        if rec3.status == "completed":
                            break
                        await asyncio.sleep(0.05)

                    final_rec3 = tasks.get(t3.task_id)
                    self.assertEqual(final_rec3.status, "completed")
                    self.assertEqual(len(self.local_puts), 3)
                    for task in (t1, t2, t3):
                        self.assertIsNotNone(tasks.station_output(task, actor, 0))
                    mock_gemini.generate.assert_called_once()
                    g_kwargs = mock_gemini.generate.call_args.kwargs
                    self.assertEqual(g_kwargs["aspect_ratio"], "9:16")
                    self.assertEqual(g_kwargs["source_images"], [b"fake-ref-data"])

                finally:
                    await queue_mgr.stop()

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
