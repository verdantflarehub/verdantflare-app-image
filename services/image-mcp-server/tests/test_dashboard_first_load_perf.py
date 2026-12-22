"""Regression and performance tests for Image MCP first-load dashboard optimization."""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from src.artifacts import ArtifactStore
from src.dashboard import api_list_tasks, dashboard_page
from src.providers.channel import ImageChannel
from src.providers.codex import CodexProvider
from src.providers.comfyui import ComfyUIWorkflowProvider
from src.providers.gemini import GeminiProvider
from src.queue import TaskQueueManager
from src.tasks import TaskStore


class ImageDashboardFirstLoadPerfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.tasks = TaskStore(root / "tasks.db")
        self.artifacts = ArtifactStore(root / "artifacts")
        self.comfyui = ComfyUIWorkflowProvider()
        self.google_channel = mock.MagicMock()
        self.google_channel.endpoint = "http://google-channel.invalid"
        self.queue = TaskQueueManager(
            tasks=self.tasks,
            artifacts=self.artifacts,
            codex_provider=CodexProvider(),
            gemini_provider=GeminiProvider(),
            google_channel=self.google_channel,
            comfyui_provider=self.comfyui,
        )
        self.env = mock.patch.dict(os.environ, {"IMAGE_MCP_BEARER_TOKEN": "img-perf-token"}, clear=False)
        self.env.start()
        app = Starlette(
            routes=[
                Route("/dashboard", dashboard_page, methods=["GET"]),
                Route("/api/tasks", api_list_tasks, methods=["GET"]),
            ]
        )
        app.state.tasks = self.tasks
        app.state.artifacts = self.artifacts
        app.state.queue_manager = self.queue
        self.client = TestClient(app)
        self.headers = {"Authorization": "Bearer img-perf-token"}

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_local_projection_does_not_probe_upscale_or_claim_a_remote_state(self):
        with mock.patch.object(self.queue.sr_provider, "health_details", return_value={"ok": True}) as probe:
            projection = self.queue._build_capabilities(probe_remote=False)
            probe.assert_not_called()
            self.assertFalse(projection["upscale"]["preflight"]["backend_ready"])
            self.assertEqual(projection["upscale"]["preflight"]["reason"], "not_checked")
            self.assertEqual(self.queue.sr_provider.upscale_capability()["preflight"]["reason"], "ready")
            probe.assert_called_once_with()

    def test_api_list_tasks_does_not_block_on_slow_upstream_capabilities(self):
        """Cold-start GET /api/tasks must not block when google_channel & comfyui probes are slow."""
        for i in range(15):
            self.tasks.create(
                project_id="proj-img",
                idempotency_key=f"img-{i}",
                engine="gemini",
                model="gemini-nano-banana-2.1",
                request_params={"prompt": f"poster {i}"},
            )

        bg_started = threading.Event()
        release_bg = threading.Event()

        def slow_google_caps():
            bg_started.set()
            release_bg.wait(timeout=3.0)
            return {"schema_version": 1, "channel_id": "google", "capabilities": []}

        def slow_comfy_discover(organization_id=None):
            release_bg.wait(timeout=3.0)
            return []

        self.google_channel.capabilities.side_effect = slow_google_caps

        try:
            with mock.patch.object(self.comfyui, "discover_models", side_effect=slow_comfy_discover):
                t0 = time.monotonic()
                resp = self.client.get("/api/tasks?limit=24&offset=0", headers=self.headers)
                elapsed = time.monotonic() - t0
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["total"], 15)
            self.assertEqual(len(body["tasks"]), 15)
            self.assertIn("capabilities", body)
            self.assertLess(elapsed, 0.8, f"Cold start GET /api/tasks blocked for {elapsed:.2f}s")
            self.assertTrue(bg_started.wait(timeout=1.0), "Background capabilities refresh should start")
        finally:
            release_bg.set()

    def test_dashboard_page_supports_etag_304_negotiation(self):
        """dashboard_page must return ETag and respond 304 on matching If-None-Match."""
        resp1 = self.client.get("/dashboard")
        self.assertEqual(resp1.status_code, 200)
        etag = resp1.headers.get("etag")
        self.assertTrue(etag, "Expected ETag header on /dashboard")

        resp2 = self.client.get("/dashboard", headers={"If-None-Match": etag})
        self.assertEqual(resp2.status_code, 304)
        self.assertEqual(resp2.content, b"")

    def test_image_channel_capabilities_uses_short_timeout(self):
        """ImageChannel.capabilities() must use a short 3s timeout instead of the 320s generation timeout."""
        seen_timeouts = []

        def fake_request(method, path, organization, payload=None, *, timeout=320):
            seen_timeouts.append(timeout)
            return {"schema_version": 1, "channel_id": "google", "capabilities": []}

        ch = ImageChannel("http://google-channel.invalid", "x" * 32, httpx.Client())
        with mock.patch.object(ch, "_request", side_effect=fake_request):
            ch.capabilities()
        self.assertEqual(seen_timeouts, [3.0])


if __name__ == "__main__":
    unittest.main()
