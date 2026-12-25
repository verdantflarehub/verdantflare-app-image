import asyncio
import hashlib
import httpx
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

from src.artifacts import ArtifactStore
from src.faceswap import handle_faceswap, recover_face_request, resolve_source_face_path, resolve_target_image_path
from src.server import image_faceswap
from src.tasks import TaskConflict, TaskStore


class TestFaceSwap(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.store = ArtifactStore(root_dir=Path(self.tmp_dir))
        self.project_id = "test-project"

        # 创建一个测试用的虚拟 PNG
        img = Image.new("RGB", (100, 100), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self.png_data = buf.getvalue()

        # 在 ArtifactStore 中注册目标大片
        self.target_artifact = self.store.create_from_bytes(
            project_id=self.project_id,
            filename="target_model.png",
            data=self.png_data,
        )

        # 在 ArtifactStore 中注册小月基准角色卡
        self.source_artifact = self.store.create_from_bytes(
            project_id=self.project_id,
            filename="xiaoyue_id.png",
            data=self.png_data,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_resolve_paths_success(self):
        rec, path = resolve_target_image_path(self.store, self.target_artifact.artifact_id, self.project_id)
        self.assertEqual(rec.artifact_id, self.target_artifact.artifact_id)
        self.assertTrue(path.is_file())

        source_path = resolve_source_face_path(self.store, self.source_artifact.artifact_id, self.project_id)
        self.assertTrue(source_path.is_file())

    def test_read_timeout_recovers_original_artifact_without_another_submit(self):
        tasks = TaskStore(Path(self.tmp_dir) / "tasks.db")
        activity = tasks.begin_activity("faceswap", track_face_request=True)
        calls = []
        states = ["missing", "bad-digest", "complete"]

        async def transport(request):
            calls.append(request.method)
            if request.url.path.endswith("/receipt-store"):
                return httpx.Response(200, json={"receipt_store_id": "b" * 32})
            self.assertEqual(request.headers["X-VF-Face-Receipt-Store"], "b" * 32)
            if request.method == "POST":
                payload = json.loads(request.content)
                Path(payload["output_path"]).write_bytes(self.png_data)
                self.assertEqual(request.headers["X-VF-Face-Request-ID"], activity)
                raise httpx.ReadTimeout("reply lost", request=request)
            self.assertTrue(request.url.path.endswith("/" + activity))
            saved = tasks.get_face_request(activity)["request_data"]
            state = states.pop(0)
            if state == "missing":
                return httpx.Response(404)
            return httpx.Response(200, json={
                "request_id": activity, "status": "completed", "request_digest": saved["request_digest"],
                "result": {"output_sha256": "0" * 64 if state == "bad-digest" else hashlib.sha256(self.png_data).hexdigest(),
                           "fusion": {"status": "success", "pipeline": "fixture"}},
            })

        async def exercise():
            async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
                original = await handle_faceswap(self.store, self.target_artifact.artifact_id,
                                                  self.source_artifact.artifact_id, project_id=self.project_id,
                                                  request_id=activity, store=tasks, http_client=client,
                                                  actor={"user_id":"user", "organization_id":"org"})
                self.assertTrue(original["_execution_unconfirmed"])
                reopened = TaskStore(tasks.db_path)
                self.assertEqual(reopened.get_face_request(activity)["request_data"]["actor"]["user_id"], "user")
                reopened.enable_face_recovery(activity)
                operation = "fixture-upgrade"
                for _ in range(2):
                    self.assertEqual((await recover_face_request(reopened, self.store, activity, client))["status"], "pending")
                    self.assertEqual(reopened.upgrade_admission(operation)["phase"], "draining")
                recovered = await recover_face_request(reopened, self.store, activity, client)
                self.assertEqual(recovered["artifact"]["artifact_id"],
                                 reopened.get_face_request(activity)["request_data"]["artifact_id"])
                self.assertEqual(reopened.upgrade_admission(operation)["phase"], "held")
                self.assertEqual(await recover_face_request(reopened, self.store, activity, client), recovered)

        with patch.dict(os.environ, {"FACEFUSION_REQUEST_TOKEN": "s" * 32}):
            asyncio.run(exercise())
        self.assertEqual(calls, ["GET", "POST", "GET", "GET", "GET"])

    def test_named_face_request_replay_during_drain_preserves_identity(self):
        tasks = TaskStore(Path(self.tmp_dir) / "tasks.db")
        request_id = "a" * 32
        self.assertTrue(tasks.begin_named_face_request(request_id, self.project_id, "input"))
        self.assertEqual(tasks.upgrade_admission("upgrade")["phase"], "draining")
        self.assertFalse(tasks.begin_named_face_request(request_id, self.project_id, "input"))
        with self.assertRaises(TaskConflict):
            tasks.begin_named_face_request(request_id, self.project_id, "other-input")

    def test_proxy_timeout_does_not_clear_activity_before_original_receipt(self):
        tasks = TaskStore(Path(self.tmp_dir) / "tasks.db")
        request_id = tasks.begin_activity("faceswap", track_face_request=True)

        async def transport(request):
            if request.url.path.endswith("/receipt-store"):
                return httpx.Response(200, json={"receipt_store_id": "b" * 32})
            self.assertTrue(request.url.path.endswith("/requests"))
            return httpx.Response(408)

        async def exercise():
            async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
                result = await handle_faceswap(self.store, self.target_artifact.artifact_id,
                                               self.source_artifact.artifact_id, project_id=self.project_id,
                                               request_id=request_id, store=tasks, http_client=client)
            self.assertEqual(result, {"status": "pending", "_execution_unconfirmed": True})
            self.assertEqual(tasks.upgrade_admission("upgrade")["phase"], "draining")

        with patch.dict(os.environ, {"FACEFUSION_REQUEST_TOKEN": "s" * 32}):
            asyncio.run(exercise())

    def test_handle_faceswap_target_not_found(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            res = loop.run_until_complete(
                handle_faceswap(
                    artifacts=self.store,
                    target_artifact_id="art-nonexistent",
                    source_identity_artifact_id=self.source_artifact.artifact_id,
                    project_id=self.project_id,
                )
            )
            self.assertEqual(res["status"], "failed")
            self.assertIn("目标大片解析失败", res["error"])
        finally:
            loop.close()

    def test_handle_faceswap_source_not_found(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            res = loop.run_until_complete(
                handle_faceswap(
                    artifacts=self.store,
                    target_artifact_id=self.target_artifact.artifact_id,
                    source_identity_artifact_id="nonexistent-face-id-xyz",
                    project_id=self.project_id,
                )
            )
            self.assertEqual(res["status"], "failed")
            self.assertIn("基准角色卡解析失败", res["error"])
        finally:
            loop.close()

    @patch("httpx.AsyncClient.post")
    def test_handle_faceswap_success(self, mock_post):
        # 模拟后端微服务执行生成输出文件
        async def fake_post(url, json=None, **kwargs):
            out_path = Path(json["output_path"])
            self.assertEqual(out_path.suffix, ".png")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            # 写入一个融合后的测试图片
            out_img = Image.new("RGB", (2160, 3840), color=(0, 255, 0))
            out_img.save(out_path, format="PNG")

            from unittest.mock import MagicMock
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "status": "success",
                "output_path": str(out_path),
                "detected_faces": 1,
                "arcface_similarity": 0.925,
                "inference_time_ms": 480,
                "pipeline": "facefusion-3.9.0+hyperswap_1a_256+codeformer",
                "execution": {"backend": "facefusion", "version": "3.9.0", "face_swapper_weight": 0.9},
            }
            return mock_resp

        mock_post.side_effect = fake_post

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            res = loop.run_until_complete(
                handle_faceswap(
                    artifacts=self.store,
                    target_artifact_id=self.target_artifact.artifact_id,
                    source_identity_artifact_id=self.source_artifact.artifact_id,
                    identity_strength=0.95,
                    restore_face=True,
                    restoration_fidelity=0.85,
                    project_id=self.project_id,
                )
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["project_id"], self.project_id)
            self.assertIn("artifact", res)
            self.assertIn("download_path", res)
            self.assertEqual(res["metrics"]["arcface_similarity"], 0.925)
            self.assertEqual(res["metrics"]["width"], 2160)
            self.assertEqual(res["metrics"]["height"], 3840)

            # 验证 ArtifactStore 中能够检索到新记录
            fused_art_id = res["artifact"]["artifact_id"]
            retrieved = self.store.get(fused_art_id, self.project_id)
            self.assertIsNotNone(retrieved)
            self.assertEqual(retrieved.metadata["type"], "face_fusion")
            self.assertEqual(retrieved.metadata["execution"]["version"], "3.9.0")
            self.assertEqual(res["metrics"]["execution"]["face_swapper_weight"], 0.9)
            self.assertEqual(retrieved.metadata["arcface_similarity"], 0.925)
        finally:
            loop.close()

    @patch("httpx.AsyncClient.post")
    def test_handle_faceswap_timeout(self, mock_post):
        import httpx

        mock_post.side_effect = httpx.TimeoutException("Connection timed out")

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            res = loop.run_until_complete(
                handle_faceswap(
                    artifacts=self.store,
                    target_artifact_id=self.target_artifact.artifact_id,
                    source_identity_artifact_id=self.source_artifact.artifact_id,
                    project_id=self.project_id,
                )
            )
            self.assertEqual(res["status"], "failed")
            self.assertIn("超时", res["error"])
        finally:
            loop.close()

    @patch("src.server.handle_faceswap")
    def test_mcp_image_faceswap_tool(self, mock_handle):
        from src.server import image_faceswap_status
        from src.providers.comfyui import new_uuid7
        from src.media_input import public_result
        actor = {"user_id": "user", "organization_id": "org"}
        tasks = TaskStore(Path(self.tmp_dir) / "tasks.db")
        output = self.store.create_from_bytes(project_id=self.project_id, filename="output.png", data=self.png_data)
        mock_handle.return_value = dict(status="completed", project_id=self.project_id,
                                       artifact=output.to_dict(), download_path="/private")
        upload_id = new_uuid7()
        ref = dict(store_id=new_uuid7(), artifact_id=new_uuid7(), version_id=new_uuid7())
        version = dict(**ref, created_by="user", organization_id="org")
        calls = []

        def station(request):
            method, path = request.method, request.url.path
            calls.append(method)
            if path.endswith("generation-originals"):
                upload = json.loads(request.content)["upload"]
                version.update({k: upload[k] for k in ("source", "size", "sha256", "mime")})
                return httpx.Response(200, json=dict(upload_id=upload_id))
            if method == "GET":
                return httpx.Response(200, json=dict(upload_id=upload_id, **ref,
                                      state="committed" if "PUT" in calls else "prepared"))
            if method == "PUT":
                self.assertEqual(request.content, self.png_data)
                return httpx.Response(200)
            if path.endswith("/commit"):
                raise httpx.ReadTimeout("lost response")
            self.assertTrue(path.endswith("/media/resolve"))
            return httpx.Response(200, json=version)

        with (patch.dict(os.environ, FACEFUSION_OPERATOR_MCP_URL="", FACEFUSION_REQUEST_TOKEN="",
                         IMAGE_ARTIFACT_SERVICE_URL="http://station", IMAGE_ARTIFACT_SERVICE_TOKEN="test"),
              patch("src.server.authorize", return_value=actor) as auth,
              patch("src.server.tasks", tasks), patch("src.server.artifacts", self.store),
              patch("src.channel_authority.create_client",
                    side_effect=lambda _: httpx.Client(transport=httpx.MockTransport(station)))):
            reply = asyncio.run(image_faceswap(target_artifact_id=self.target_artifact.artifact_id,
                                source_identity_artifact_id=self.source_artifact.artifact_id, project_id=self.project_id))
            self.assertEqual(reply.structured_content["status"], "archive_pending")
            rid = reply.structured_content["request_id"]
            self.store.content_path(output).unlink()
            def status():
                return asyncio.run(image_faceswap_status(self.project_id, rid))
            before = len(calls)
            auth.return_value = dict(actor, user_id="other")
            self.assertTrue(status().is_error)
            self.assertEqual(len(calls), before)
            auth.return_value = actor
            for _ in range(2):
                restored = status()
                self.assertFalse(restored.is_error)
                self.assertEqual(public_result(restored.structured_content)["artifact_id"], "vfa1_" + ref["version_id"])
                self.assertNotIn("/private", restored.content[0].text)
            version["created_by"] = "other"
            self.assertTrue(status().is_error)
            auth.side_effect = [actor, ValueError("project_access_denied")]
            self.assertTrue(status().is_error)
            self.assertEqual(calls.count("PUT"), 1)
            mock_handle.assert_called_once()


if __name__ == "__main__":
    unittest.main()
