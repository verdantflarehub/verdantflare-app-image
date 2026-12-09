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
from src.server import image_capabilities, image_create, image_faceswap, queue_manager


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

    def test_image_create_moss_route_forwards_to_imagemoss_generate(self) -> None:
        token = CALLER.set({"user_id": "u-moss", "organization_id": "org-moss"})
        try:
            with patch.dict(os.environ, {"IMAGEMOSS_OPERATOR_MCP_URL": self.mcp_url, "IMAGE_PROJECT_SERVICE_URL": ""}):
                res = asyncio.run(
                    image_create(
                        project_id="prj-moss-1",
                        idempotency_key="idem-moss-1",
                        prompt="中文海报：苍穹",
                        model="moss-image",
                        negative_prompt="模糊",
                    )
                )
                self.assertFalse(res.is_error)
                sc = res.structured_content
                self.assertTrue(sc["deprecated_alias"])
                self.assertEqual(sc["canonical_tool"], "imagemoss.generate")
                self.assertEqual(sc["task_id"], "op-imagemoss.generate-1")
                self.assertEqual(_MockOperatorHandler.calls[0]["payload"]["params"]["name"], "imagemoss.generate")
                self.assertEqual(
                    _MockOperatorHandler.calls[0]["payload"]["params"]["arguments"]["negative_prompt"],
                    "模糊",
                )
        finally:
            CALLER.reset(token)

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
