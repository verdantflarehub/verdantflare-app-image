"""T3.12 unit tests for Image MCP D4 operator forwarding aliases and capability aggregation."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading
import unittest
from unittest.mock import patch

from src.channel_authority import CALLER
from src.providers.channel import ImageChannel
from src.server import image_capabilities, image_create, image_faceswap, image_upscale, queue_manager, tasks


class _MockOperatorHandler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    stopped: bool = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.loads(raw.decode("utf-8"))
        type(self).calls.append({
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "payload": payload,
        })
        if type(self).stopped:
            self.send_response(409)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "error": {"code": -32002, "message": "APP_STOPPED"},
            }).encode("utf-8"))
            return
        tool_name = (payload.get("params") or {}).get("name", "")
        args = (payload.get("params") or {}).get("arguments") or {}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "jsonrpc": "2.0",
            "id": payload.get("id"),
            "result": {
                "task_id": f"op-{tool_name}-1",
                "request_id": args.get("request_id", ""),
                "status": "queued",
            },
        }).encode("utf-8"))


class TestImageOperatorForwardingT312(unittest.TestCase):
    def setUp(self) -> None:
        _MockOperatorHandler.calls = []
        _MockOperatorHandler.stopped = False
        self.httpd = HTTPServer(("127.0.0.1", 0), _MockOperatorHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.mcp_url = f"http://127.0.0.1:{self.port}/mcp"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_faceswap_forwards_to_facefusion_swap_with_deprecated_alias_and_app_stopped(self) -> None:
        token = CALLER.set({"user_id": "u-test-1", "organization_id": "org-test-1"})
        try:
            with patch.dict(os.environ, {"FACEFUSION_OPERATOR_MCP_URL": self.mcp_url, "IMAGE_PROJECT_SERVICE_URL": ""}):
                res = asyncio.run(
                    image_faceswap(
                        target_artifact_id="art-target-1",
                        source_identity_artifact_id="art-face-1",
                        project_id="prj-face-1",
                        request_id="req-face-123",
                    )
                )
                self.assertFalse(res.is_error)
                sc = res.structured_content
                self.assertTrue(sc["deprecated_alias"])
                self.assertEqual(sc["canonical_tool"], "facefusion.swap")
                self.assertEqual(sc["task_id"], "op-facefusion.swap-1")

                self.assertEqual(len(_MockOperatorHandler.calls), 1)
                sent = _MockOperatorHandler.calls[0]
                self.assertEqual(sent["headers"]["x-user-id"], "u-test-1")
                self.assertEqual(sent["headers"]["x-organization-id"], "org-test-1")
                self.assertEqual(sent["headers"]["x-project-id"], "prj-face-1")
                self.assertEqual(sent["payload"]["params"]["name"], "facefusion.swap")

                # APP_STOPPED propagation
                _MockOperatorHandler.stopped = True
                res_stop = asyncio.run(
                    image_faceswap(
                        target_artifact_id="art-target-1",
                        source_identity_artifact_id="art-face-1",
                        project_id="prj-face-1",
                        request_id="req-face-124",
                    )
                )
                self.assertTrue(res_stop.is_error)
                self.assertEqual(res_stop.structured_content["error_code"], "APP_STOPPED")
                self.assertTrue(res_stop.structured_content["deprecated_alias"])
        finally:
            CALLER.reset(token)

    def test_moss_create_keeps_image_task_id(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        actor = {"user_id": "u-moss", "organization_id": "org-moss"}
        task = SimpleNamespace(task_id="imgtask-1", status="queued", created_at="now")
        with (patch.dict(os.environ, {"IMAGEMOSS_OPERATOR_MCP_URL": self.mcp_url}),
              patch.object(queue_manager, "google_authorize", return_value=actor),
              patch("src.server._submit_task", new=AsyncMock(return_value=task)) as submit):
            result = asyncio.run(image_create(project_id="prj-moss-1", idempotency_key="idem",
                                              prompt="中文海报", model="moss-image", negative_prompt="模糊"))
            self.assertEqual(result.structured_content["task_id"], task.task_id)
            params = submit.call_args.args[5]
            self.assertEqual(params["channel_authority"], actor)
            self.assertEqual(params["negative_prompt"], "模糊")
            self.assertFalse(_MockOperatorHandler.calls)

    def test_moss_worker_only_calls_operator(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        actor = {"user_id": "u", "organization_id": "org"}
        job = SimpleNamespace(task_id="imgtask-1", project_id="prj", params={
            "prompt": "edit", "moss_mode": "edit", "source_artifact_id": "art-1",
            "channel_authority": actor})
        data = {"status": "succeeded", "request_id": job.task_id, "project_id": "prj",
                "artifact_id": "art-0123456789abcdef", "filename": "moss-test.png", "metadata": {}, "sha256": hashlib.sha256(b"img").hexdigest()}
        response = MagicMock(is_error=False)
        response.json.return_value = {"id": job.task_id, "result": {"structuredContent": data}}
        with (patch.dict(os.environ, {"IMAGEMOSS_OPERATOR_MCP_URL": self.mcp_url}),
              patch.object(queue_manager, "google_authorize", return_value=actor),
              patch.object(queue_manager, "artifacts") as artifacts,
              patch.object(queue_manager, "tasks") as store,
              patch.object(queue_manager, "moss_gpu") as gpu,
              patch.object(queue_manager, "scheduler") as scheduler,
              patch("src.queue.httpx.post", return_value=response) as post):
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            artifacts.root_dir = Path(tmp.name)
            folder = artifacts.root_dir / ".moss-output" / job.project_id
            folder.mkdir(parents=True)
            (folder / "art-0123456789abcdef-moss-test.png").write_bytes(b"img")
            artifacts.create_from_bytes.return_value.artifact_id = data["artifact_id"]
            queue_manager._execute_moss(job)
            args = post.call_args.kwargs["json"]["params"]["arguments"]
            self.assertEqual(args["request_id"], job.task_id)
            self.assertEqual(args["source_artifact_id"], "art-1")
            self.assertNotIn("channel_authority", args)
            self.assertEqual(store.update_status.call_args.kwargs["artifact_id"], data["artifact_id"])
            self.assertFalse(gpu.mock_calls or scheduler.mock_calls)
            data["request_id"] = "wrong"
            with self.assertRaisesRegex(RuntimeError, "MOSS_RECEIPT_MISMATCH"):
                queue_manager._execute_moss(job)

    def test_capabilities_aggregates_configured_operators(self) -> None:
        with patch.dict(
            os.environ,
            {
                "IMAGESR_OPERATOR_MCP_URL": self.mcp_url,
                "IMAGEMOSS_OPERATOR_MCP_URL": self.mcp_url,
                "FACEFUSION_OPERATOR_MCP_URL": self.mcp_url,
            },
        ):
            queue_manager._caps_cache = None
            queue_manager._caps_until = 0.0
            res = image_capabilities()
            caps = res.structured_content
            ops = {item["app_id"]: item for item in caps["operators"]}
            self.assertTrue(ops["image-sr"]["configured"])
            self.assertEqual(ops["image-moss"]["canonical_tool"], "imagemoss.generate")
            self.assertEqual(ops["image-face-fusion"]["canonical_tool"], "facefusion.swap")
            self.assertTrue(caps["faceswap"]["configured"])
            moss_eng = next(e for e in caps["engines"] if e["engine"] == "moss-image")
            self.assertEqual(moss_eng["canonical_tool"], "imagemoss.generate")

    def test_image_upscale_unwraps_call_tool_result_and_propagates_app_stopped_on_unreachable(self) -> None:
        token = CALLER.set({"user_id": "u-sr-1", "organization_id": "org-sr-1"})
        try:
            # 1. Standard CallToolResult envelope from image-sr-control v0.2.2
            class _CallToolEnvelopeHandler(BaseHTTPRequestHandler):
                stopped = False

                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_POST(self) -> None:
                    raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    payload = json.loads(raw.decode("utf-8"))
                    if type(self).stopped:
                        sc = {"status": "failed", "code": "APP_STOPPED", "error_code": "APP_STOPPED", "error": {"code": "APP_STOPPED", "message": "application is stopped"}}
                        self.send_response(409)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({
                            "jsonrpc": "2.0",
                            "id": payload.get("id"),
                            "result": {"content": [{"type": "text", "text": json.dumps(sc)}], "structuredContent": sc, "isError": True},
                        }).encode("utf-8"))
                        return
                    sc = {"task_id": "image-sr-20261209-0001", "status": "succeeded", "artifact_id": "art-1111222233334444", "width": 2048, "height": 2048}
                    if receipt := getattr(type(self), "receipt", None):
                        sc.update(artifact_id=receipt["artifact_id"], station_receipt=receipt, request_id=payload["id"],
                                  media_type="image/png", sha256="a"*64, size_bytes=42, project_id="prj-1",
                                  tool="imagesr.upscale", operator_app_id="image-sr")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {"content": [{"type": "text", "text": json.dumps(sc)}], "structuredContent": sc, "isError": False},
                    }).encode("utf-8"))

            srv2 = HTTPServer(("127.0.0.1", 0), _CallToolEnvelopeHandler)
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            sr_url = f"http://127.0.0.1:{srv2.server_address[1]}/mcp"
            try:
                with patch.dict(os.environ, {"IMAGESR_OPERATOR_MCP_URL": sr_url, "IMAGE_PROJECT_SERVICE_URL": ""}):
                    ok_res = asyncio.run(image_upscale(project_id="prj-1", source_artifact_id="art-0000000000000001", scale=2))
                    self.assertTrue(ok_res.is_error)
                    self.assertEqual(ok_res.structured_content["code"], "ARCHIVE_UNAVAILABLE")
                    self.assertNotIn("artifact_id", ok_res.structured_content)
                    self.assertNotIn("structuredContent", ok_res.structured_content)

                    from src.providers.comfyui import new_uuid7
                    from unittest.mock import Mock
                    version = new_uuid7()
                    fixed = "vfa1_" + version
                    receipt = {"artifact_id": fixed, "sha256": "a"*64, "size": 42}
                    document = dict(version_id=version, store_id=new_uuid7(), artifact_id=new_uuid7(),
                                    sha256="a"*64, size=42, mime="image/png", created_by="u-sr-1",
                                    organization_id="org-sr-1", source=dict(kind="task_output", project_id="prj-1",
                                    service_id="image", run_id="image-sr-20261209-0001", task_id=new_uuid7()))
                    client = Mock()
                    client.post.return_value.raise_for_status.return_value.json.return_value = document
                    _CallToolEnvelopeHandler.receipt = receipt
                    with patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="http://station",
                                    IMAGE_ARTIFACT_SERVICE_TOKEN="test"), patch("src.server.authority_client", client), \
                            patch("src.server.authorize", return_value=CALLER.get()):
                        def run():
                            return asyncio.run(image_upscale(project_id="prj-1", source_artifact_id="art-0000000000000001", scale=2))

                        ok = run()
                        self.assertFalse(ok.is_error)
                        self.assertEqual(ok.structured_content["artifact_id"], fixed)
                        self.assertTrue(ok.structured_content["deprecated_alias"])
                        self.assertEqual(client.post.call_args.kwargs["json"]["artifact_id"], fixed)
                        for field in ("created_by", "organization_id", "version_id", "sha256", "size"):
                            with patch.dict(document, {field: "wrong"}):
                                self.assertTrue(run().is_error)
                        with patch.dict(document["source"], run_id="different"):
                            self.assertTrue(run().is_error)
                        with patch.dict(receipt, size=5):
                            self.assertTrue(run().is_error)
                    _CallToolEnvelopeHandler.stopped = True
                    stop_res = asyncio.run(image_upscale(project_id="prj-1", source_artifact_id="art-0000000000000001", scale=2))
                    self.assertTrue(stop_res.is_error)
                    self.assertEqual(stop_res.structured_content["error_code"], "APP_STOPPED")
            finally:
                srv2.shutdown()
                srv2.server_close()

            # 2. When image-sr-control is scaled 0/0 (connection refused), return APP_STOPPED (never raw exception)
            with patch.dict(os.environ, {"IMAGESR_OPERATOR_MCP_URL": sr_url, "IMAGE_PROJECT_SERVICE_URL": ""}):
                down_res = asyncio.run(image_upscale(project_id="prj-1", source_artifact_id="art-0000000000000001", scale=2))
                self.assertTrue(down_res.is_error)
                self.assertEqual(down_res.structured_content["error_code"], "APP_STOPPED")
        finally:
            CALLER.reset(token)

    def test_stopped_grok_channel_rejects_image_create_with_zero_queued_tasks(self) -> None:
        import socket
        import httpx
        token = CALLER.set({"user_id": "u-grok", "organization_id": "org-grok"})
        prev_grok_ch = queue_manager.grok_channel
        prev_dir = queue_manager.channel_directory
        prev_auth = queue_manager.google_authorize
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        sock.close()
        try:
            # Closed local port simulates grok-channel scaled to 0/0 in AppCenter
            dead_client = httpx.Client(timeout=1.0, trust_env=False)
            try:
                queue_manager.grok_channel = ImageChannel(
                    f"http://127.0.0.1:{closed_port}",
                    "t" * 40,
                    dead_client,
                )
                queue_manager.channel_directory = None
                queue_manager.google_authorize = lambda project_id, authority=None, *, require_write=True: {
                    "user_id": "u-grok",
                    "organization_id": "org-grok",
                }
                with patch.dict(os.environ, {"XAI_IMAGE_ENABLED": "true"}), patch.object(tasks, "create") as create_mock:
                    res = asyncio.run(
                        image_create(
                            project_id="prj-grok-stop",
                            prompt="cyberpunk city",
                            model="grok-imagine-image-2.0",
                        )
                    )
                    self.assertTrue(res.is_error)
                    self.assertEqual(res.structured_content["code"], "channel_unavailable")
                    self.assertEqual(res.structured_content["error_code"], "APP_STOPPED")
                    create_mock.assert_not_called()
            finally:
                dead_client.close()
        finally:
            queue_manager.grok_channel = prev_grok_ch
            queue_manager.channel_directory = prev_dir
            queue_manager.google_authorize = prev_auth
            CALLER.reset(token)
