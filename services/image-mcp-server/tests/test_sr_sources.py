"""ImageSR consumes only visible individual images from the dashboard query."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from src.artifacts import ArtifactStore
from src.dashboard import api_query_tasks
from src.tasks import TaskStore


class SourceQueryTests(unittest.TestCase):
    def test_multi_output_with_organization_and_pagination(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "IMAGE_MCP_BEARER_TOKEN": "test-only",
            "IMAGE_PROJECT_SERVICE_URL": "",
            "IMAGE_PROJECT_SERVICE_TOKEN": "",
        }):
            app = Starlette(routes=[Route("/api/tasks/query", api_query_tasks, methods=["POST"])])
            store = app.state.tasks = TaskStore(Path(tmp) / "tasks.db")
            media = app.state.artifacts = ArtifactStore(Path(tmp) / "images")
            app.state.queue_manager = None
            second = media.create_from_bytes("gallery", "second.png", b"second")
            first = media.create_from_bytes("gallery", "first.png", b"first", metadata={
                "extra_artifact_ids": [second.artifact_id], "width": 512, "height": 768,
            })
            for org in ("allowed", "other"):
                task = store.create("gallery", org, "test", {
                    "channel_authority": {"organization_id": org}, "prompt": "sky " + org,
                }, model="sample")
                store.update_status(task.task_id, "completed", artifact_id=first.artifact_id)
            with TestClient(app) as client:
                client.headers.update({"Authorization": "Bearer test-only", "X-User-Id": "user",
                                       "X-Organization-Id": "allowed"})
                query = {"view": "sr-sources", "status": "completed", "limit": 60}
                response = client.post("/api/tasks/query", json=query)
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual([x["id"] for x in data["sr_items"]],
                                 ["im-" + first.artifact_id, "im-" + second.artifact_id])
                self.assertEqual(data["next"], 1)
                self.assertFalse(data["more"])
                self.assertNotIn("sky other", response.text)
                self.assertEqual(data["sr_items"][0]["width"], 512)
                self.assertEqual(client.post("/api/tasks/query", json={**query, "offset": 1}).json()["sr_items"], [])
