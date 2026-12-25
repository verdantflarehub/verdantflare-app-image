import os

os.environ.setdefault("IMAGE_ARTIFACT_ROOT", "/tmp/image-test-artifacts")
os.environ.setdefault("IMAGE_MCP_BEARER_TOKEN", "test-secret-token")

import unittest

try:
    from starlette.testclient import TestClient
    from src.server import app
    HAS_STARLETTE = True
except ImportError:
    HAS_STARLETTE = False


@unittest.skipUnless(HAS_STARLETTE, "需要安装 starlette 与 mcp 库才能运行集成测试")
class TestServer(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch, AsyncMock
        from src import server
        from src.artifacts import ArtifactStore
        from src.tasks import TaskStore
        from src.content_rating import ContentRatingStore

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, IMAGE_ARTIFACT_ROOT=str(root),
                                     IMAGE_MCP_BEARER_TOKEN="test-secret-token", FACEFUSION_REQUEST_TOKEN=""))
        store = TaskStore(root / "tasks.db")
        self.enterContext(patch.multiple(server, tasks=store, artifacts=ArtifactStore(root / "assets"),
            ratings=ContentRatingStore(store.db_path, domain="image"), midjourney_channel=None,
            channel_discovery=None, registry=AsyncMock()))
        for method in ("start", "stop"):
            self.enterContext(patch.object(server.queue_manager, method, new=AsyncMock()))

    def test_health_endpoint(self):
        with TestClient(app) as client:
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["service"], "image-mcp-server")

    def test_bearer_auth(self):
        with TestClient(app) as client:
            resp = client.post("/image", json={})
            self.assertEqual(resp.status_code, 401)
            self.assertEqual(resp.json(), {"code": "UNAUTHORIZED", "error": "unauthorized"})

            resp = client.post("/image", json={}, headers={"Authorization": "Bearer wrong-token"})
            self.assertEqual(resp.status_code, 401)

            resp_health = client.get("/health")
            self.assertEqual(resp_health.status_code, 200)

            # 测试携带正确 Bearer Token 的 MCP 初始化握手
            init_payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test-agent", "version": "1.0"},
                },
            }
            resp_mcp = client.post(
                "/image",
                json=init_payload,
                headers={
                    "Authorization": "Bearer test-secret-token",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            )
            self.assertEqual(resp_mcp.status_code, 200)
            mcp_data = resp_mcp.json()
            self.assertEqual(mcp_data["jsonrpc"], "2.0")
            self.assertEqual(mcp_data["id"], 1)
            self.assertIn("capabilities", mcp_data["result"])

    def test_api_upload_artifact(self):
        with TestClient(app) as client:
            upload_files = {"file": ("test.png", b"fake-png-content", "image/png")}
            data = {"project_id": "upload-test-project"}
            headers = {"Authorization": "Bearer test-secret-token"}
            resp = client.post("/api/artifacts/upload", files=upload_files, data=data, headers=headers)
            self.assertEqual(resp.status_code, 201)
            resp_data = resp.json()
            self.assertEqual(resp_data["status"], "completed")
            self.assertEqual(resp_data["project_id"], "upload-test-project")
            self.assertTrue(resp_data["artifact"]["artifact_id"].startswith("art-"))
            self.assertEqual(resp_data["artifact"]["filename"], "test.png")


    def test_image_import_requires_project_write_and_registers_tools(self):
        import asyncio
        from unittest import mock
        from src import server
        from src.providers.comfyui import new_uuid7
        args = dict(project_id=new_uuid7(), artifact_id="vfa1_"+new_uuid7(), purpose="reference")
        with mock.patch.object(server, "authorize", side_effect=ValueError("project_access_denied")):
            self.assertTrue(server.image_import(**args).is_error)
        closed = {"artifact.import", "image.import_prepare", "image.import_chunk", "image.import_status",
                  "image.import_commit"}
        for tools in (server.IMAGE_TOOLS_SCHEMA, [dict(name=t.name, inputSchema=t.input_schema)
                                                for t in asyncio.run(server.mcp.list_tools())]):
            schemas = {tool["name"]: tool["inputSchema"] for tool in tools}
            self.assertFalse(closed.intersection(schemas))
            self.assertIn("image.import_delete", schemas)
            self.assertEqual(set(schemas["image.import"]["properties"]), set(args))
        with mock.patch.object(server.imports, "bind_station") as bind:
            for name in closed:
                self.assertTrue(asyncio.run(server.mcp.call_tool(name, args)).is_error)
            for key, value in [("source_url", "https://example.test"), ("content_base64", "eA=="),
                               ("source_content_ref", {}), ("purpose", {"url": "file:/x"})]:
                reply = asyncio.run(server.mcp.call_tool("image.import", {**args, key: value}))
                self.assertTrue(reply.is_error)
            bind.assert_not_called()
        self.assertEqual(server.IMPORT_LIMITS["source"], "station_artifact_id")

    def test_image_status_recovers_submission_unknown_on_demand(self):
        import json
        from unittest import mock
        from src import server
        rec = server.tasks.create(
            "proj-recover-status",
            "op-recover-status-1",
            "codex",
            {
                "action": "edit",
                "prompt": "test",
                "channel_runtime": "chatgpt-channel-v1",
                "channel_authority": {"organization_id": "org", "user_id": "user"},
                "budget_limit": "1.50",
            },
        )
        server.tasks.update_status(rec.task_id, "running", error="submission_unknown", phase="submission_unknown")

        def fake_recover(task_rec):
            server.tasks.update_status(task_rec.task_id, "failed", error="channel_call_failed: image_safety", phase="failed")

        with mock.patch.object(server.queue_manager, "_recover_channel_unknown", side_effect=fake_recover) as mock_rec:
            res = json.loads(server.image_status(rec.task_id).content[0].text)
        mock_rec.assert_called_once()
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["phase"], "failed")
        self.assertEqual(res["error"], "channel_call_failed: image_safety")
        self.assertFalse(res["needs_attention"])

    def test_service_version_build_injection_and_pyproject_parity(self):
        import json
        import re
        import tomllib
        from pathlib import Path
        from unittest import mock
        from src import server

        svc_dir = Path(__file__).resolve().parents[1]
        repo_root = svc_dir.parents[1]
        pyproject = svc_dir / "pyproject.toml"
        dockerfile = svc_dir / "Dockerfile"
        workflow = repo_root / ".github" / "workflows" / "image-mcp-server.yml"

        decl_ver = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"].strip()
        docker_text = dockerfile.read_text(encoding="utf-8")
        wf_text = workflow.read_text(encoding="utf-8")

        label_match = re.search(r'org\.opencontainers\.image\.version="([^"]+)"', docker_text)
        self.assertIsNotNone(label_match)
        self.assertEqual(label_match.group(1), decl_ver)
        self.assertIn("ENV IMAGE_MCP_SERVICE_VERSION=${SERVICE_VERSION}", docker_text)

        wf_match = re.search(r"^\s*VERSION:\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$", wf_text, re.MULTILINE)
        self.assertIsNotNone(wf_match)
        self.assertEqual(wf_match.group(1), decl_ver)
        self.assertIn("SERVICE_VERSION=v${{ env.VERSION }}", wf_text)

        expected_v = f"v{decl_ver}"
        self.assertEqual(server.SERVICE_VERSION, expected_v)
        self.assertEqual(server.resolve_service_version({}), expected_v)
        self.assertEqual(server.resolve_service_version({"IMAGE_MCP_SERVICE_VERSION": decl_ver}), expected_v)
        self.assertEqual(server.resolve_service_version({"IMAGE_MCP_SERVICE_VERSION": "v9.8.7"}), "v9.8.7")

        with mock.patch("importlib.metadata.version", return_value="1.2.3"):
            self.assertEqual(
                server.resolve_service_version({}, pyproject_path=svc_dir / "missing-pyproject.toml"),
                "v1.2.3",
            )
        with self.assertRaisesRegex(ValueError, "invalid_service_version"):
            server.resolve_service_version({"IMAGE_MCP_SERVICE_VERSION": "not-a-semver"})

        with TestClient(app) as client:
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            self.assertEqual(health_resp.json()["version"], expected_v)

        caps = json.loads(server.image_capabilities().content[0].text)
        self.assertEqual(caps["service_version"], expected_v)


if __name__ == "__main__":
    unittest.main()

