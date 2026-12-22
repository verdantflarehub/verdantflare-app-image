from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("IMAGE_ARTIFACT_ROOT", "/tmp/image-wujie-dashboard-test")
os.environ.setdefault("IMAGE_MCP_BEARER_TOKEN", "dash-secret-token")

from PIL import Image
from starlette.testclient import TestClient

from src.artifacts import ArtifactStore
from src.dashboard import STATIC_HTML_PATH, build_wujie_dashboard_bundle
from src.server import app
from src.tasks import TaskStore

CHART_STUDIO_DIR = (
    Path(__file__).resolve().parents[4]
    / "verdantflare-market"
    / "charts"
    / "image-mcp"
    / "studio"
)


class TestImageWujieDashboard(unittest.TestCase):
    def setUp(self) -> None:
        self._old_bearer = os.environ.get("IMAGE_MCP_BEARER_TOKEN")
        self._old_studio = os.environ.get("STUDIO_APP_IMAGE_MCP_TOKEN")
        os.environ["IMAGE_MCP_BEARER_TOKEN"] = "legacy-image-bearer-token-0123456789"
        os.environ["STUDIO_APP_IMAGE_MCP_TOKEN"] = "studio-image-wujie-token-0123456789abcdef"

    def tearDown(self) -> None:
        if self._old_bearer is None:
            os.environ.pop("IMAGE_MCP_BEARER_TOKEN", None)
        else:
            os.environ["IMAGE_MCP_BEARER_TOKEN"] = self._old_bearer
        if self._old_studio is None:
            os.environ.pop("STUDIO_APP_IMAGE_MCP_TOKEN", None)
        else:
            os.environ["STUDIO_APP_IMAGE_MCP_TOKEN"] = self._old_studio

    def test_internal_dashboard_endpoints_require_bearer_and_match_chart_digests(self) -> None:
        bundle = build_wujie_dashboard_bundle()
        client = TestClient(app)
        if True:
            for path in (
                "/internal/dashboard/declaration",
                "/internal/dashboard/index",
                "/internal/dashboard/assets/index.html",
            ):
                unauth = client.get(path)
                self.assertEqual(unauth.status_code, 401, path)
                self.assertEqual(unauth.json().get("code"), "UNAUTHORIZED")

                # Query token must NOT bypass internal dashboard endpoints
                q_attempt = client.get(f"{path}?token={os.environ['STUDIO_APP_IMAGE_MCP_TOKEN']}")
                self.assertEqual(q_attempt.status_code, 401, path)

            studio_headers = {
                "Authorization": f"Bearer {os.environ['STUDIO_APP_IMAGE_MCP_TOKEN']}",
                "X-User-Id": "01960000-0000-7000-8000-000000000001",
                "X-Organization-Id": "01960000-0000-7000-8000-000000000002",
                "X-Station-Id": "01960000-0000-7000-8000-000000000003",
            }
            decl_resp = client.get("/internal/dashboard/declaration", headers=studio_headers)
            self.assertEqual(decl_resp.status_code, 200)
            self.assertEqual(decl_resp.headers["content-type"].split(";")[0], "application/json")
            decl_bytes = decl_resp.content
            decl = json.loads(decl_bytes)
            self.assertEqual(decl["schemaVersion"], 1)
            self.assertEqual(decl["appId"], "image-mcp")
            self.assertEqual(decl["dashboard"]["adapter"], "wujie")
            self.assertEqual(decl["dashboard"]["sdkMajor"], 1)
            self.assertEqual(decl["dashboard"]["entryRef"], "dashboard/index.html")
            self.assertIn("navigation.openApp", decl["dashboard"]["optionalCapabilities"])
            self.assertIn("image.creation", decl["dashboard"]["optionalCapabilities"])

            idx_resp = client.get("/internal/dashboard/index", headers=studio_headers)
            self.assertEqual(idx_resp.status_code, 200)
            idx_bytes = idx_resp.content
            idx = json.loads(idx_bytes)
            self.assertEqual(
                "sha256:" + hashlib.sha256(idx_bytes).hexdigest(),
                decl["dashboard"]["artifactDigest"],
            )

            asset_resp = client.get("/internal/dashboard/assets/index.html", headers=studio_headers)
            self.assertEqual(asset_resp.status_code, 200)
            self.assertEqual(asset_resp.headers["content-type"].split(";")[0], "text/html")
            self.assertEqual(
                hashlib.sha256(asset_resp.content).hexdigest(),
                idx["files"]["index.html"],
            )

            missing_resp = client.get("/internal/dashboard/assets/nonexistent.js", headers=studio_headers)
            self.assertEqual(missing_resp.status_code, 404)
            self.assertEqual(missing_resp.json().get("code"), "ASSET_NOT_FOUND")

            if CHART_STUDIO_DIR.is_dir():
                chart_decl = (CHART_STUDIO_DIR / "dashboard-declaration.json").read_bytes()
                chart_idx = (CHART_STUDIO_DIR / "asset-index.json").read_bytes()
                if json.loads(chart_decl).get("appVersion") == bundle["declaration"]["appVersion"]:
                    self.assertEqual(chart_decl, bundle["declaration_bytes"])
                    self.assertEqual(chart_idx, bundle["index_bytes"])

    def test_wujie_json_query_media_and_cross_org_isolation(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (640, 360), color=(20, 120, 90)).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            art_store = ArtifactStore(Path(tmp) / "artifacts")
            art_store.ensure_ready()
            task_store = TaskStore(Path(tmp) / "tasks.db")
            task_store.ensure_ready()

            art_a = art_store.create_from_bytes("proj-org-a", "a.png", png_bytes, "image/png")
            task_a = task_store.create(
                project_id="proj-org-a",
                idempotency_key="org-a-1",
                engine="codex",
                model="gpt-image-2.6-sunburst",
                request_params={"prompt": "org A image", "channel_authority": {"organization_id": "org-a"}},
            )
            task_store.update_status(task_a.task_id, "completed", artifact_id=art_a.artifact_id)

            failed_a = task_store.create(
                project_id="proj-org-a",
                idempotency_key="org-a-fail",
                engine="codex",
                model="gpt-image-2.6-sunburst",
                request_params={"prompt": "org A fail", "channel_authority": {"organization_id": "org-a"}},
            )
            task_store.update_status(failed_a.task_id, "failed", error="boom")

            orig_tasks, orig_arts = app.state.tasks, app.state.artifacts
            try:
                app.state.tasks = task_store
                app.state.artifacts = art_store
                client = TestClient(app)
                if True:
                    # Unauthenticated direct call with forged headers must be rejected 401
                    forged = client.post(
                        "/api/tasks/query",
                        json={"limit": 10},
                        headers={"X-User-Id": "user-a", "X-Organization-Id": "org-a"},
                    )
                    self.assertEqual(forged.status_code, 401)
                    self.assertEqual(forged.json().get("code"), "UNAUTHORIZED")

                    org_a_headers = {
                        "Authorization": f"Bearer {os.environ['STUDIO_APP_IMAGE_MCP_TOKEN']}",
                        "X-User-Id": "user-a",
                        "X-Organization-Id": "org-a",
                    }
                    org_b_headers = {
                        "Authorization": f"Bearer {os.environ['STUDIO_APP_IMAGE_MCP_TOKEN']}",
                        "X-User-Id": "user-b",
                        "X-Organization-Id": "org-b",
                    }

                    # Org A sees its tasks via Wujie POST /api/tasks/query
                    q_a = client.post("/api/tasks/query", json={"limit": 20, "cleanup_summary": "1"}, headers=org_a_headers)
                    self.assertEqual(q_a.status_code, 200)
                    a_ids = {t["task_id"] for t in q_a.json()["tasks"]}
                    self.assertIn(task_a.task_id, a_ids)
                    self.assertIn(failed_a.task_id, {c["task_id"] for c in q_a.json()["cleanup_candidates"]})
                    self.assertNotIn(os.environ["STUDIO_APP_IMAGE_MCP_TOKEN"], q_a.text)
                    self.assertNotIn(os.environ["IMAGE_MCP_BEARER_TOKEN"], q_a.text)

                    # Org B sees 0 Org A tasks, cannot read detail/media, and cross-org cleanup affects 0
                    q_b = client.post("/api/tasks/query", json={"limit": 20, "cleanup_summary": "1"}, headers=org_b_headers)
                    self.assertEqual(q_b.status_code, 200)
                    self.assertEqual(q_b.json()["tasks"], [])
                    self.assertEqual(q_b.json()["cleanup_candidates"], [])

                    self.assertEqual(client.get(f"/api/tasks/{task_a.task_id}", headers=org_b_headers).status_code, 403)
                    self.assertEqual(
                        client.post(f"/api/tasks/{task_a.task_id}/title", json={"title": "hijack"}, headers=org_b_headers).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.get(f"/api/artifacts/{art_a.artifact_id}/thumbnail/320", headers=org_b_headers).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.get(f"/api/artifacts/{art_a.artifact_id}/chunk/0", headers=org_b_headers).status_code,
                        403,
                    )

                    # Cross-org cleanup without task_ids must affect 0 Org A tasks
                    clean_b = client.post("/api/tasks/cleanup", json={"clean_failed": True}, headers=org_b_headers)
                    self.assertEqual(clean_b.status_code, 200)
                    self.assertEqual(clean_b.json()["cleaned_failed_count"], 0)
                    self.assertEqual(task_store.get(failed_a.task_id).status, "failed")

                    # Cross-org cleanup explicitly targeting Org A task_id must return 403 and affect 0
                    clean_b_explicit = client.post(
                        "/api/tasks/cleanup",
                        json={"clean_failed": True, "task_ids": [failed_a.task_id]},
                        headers=org_b_headers,
                    )
                    self.assertEqual(clean_b_explicit.status_code, 403)
                    self.assertEqual(task_store.get(failed_a.task_id).status, "failed")

                    # Org A can fetch JSON thumbnail & lossless chunk via Wujie proxy endpoints
                    thumb_a = client.get(f"/api/artifacts/{art_a.artifact_id}/thumbnail/320", headers=org_a_headers)
                    self.assertEqual(thumb_a.status_code, 200)
                    self.assertEqual(thumb_a.json()["media_type"], "image/webp")
                    self.assertGreater(len(base64.b64decode(thumb_a.json()["data_b64"])), 16)

                    chunk_a = client.get(f"/api/artifacts/{art_a.artifact_id}/chunk/0", headers=org_a_headers)
                    self.assertEqual(chunk_a.status_code, 200)
                    self.assertEqual(base64.b64decode(chunk_a.json()["data_b64"]), png_bytes)
            finally:
                app.state.tasks = orig_tasks
                app.state.artifacts = orig_arts

    def test_three_local_operator_mappings_and_zero_pod_pollution(self) -> None:
        html = STATIC_HTML_PATH.read_text(encoding="utf-8")
        self.assertNotIn("/api/v1/hub/overview", html)
        fn_match = re.search(
            r"(const IMAGE_SPLIT_OPERATOR_APP_IDS[\s\S]*?function resolveImageOperatorAppId\(channelId, item\)\s*\{[\s\S]*?\n    \})",
            html,
        )
        self.assertIsNotNone(fn_match, "resolveImageOperatorAppId not found in index.html")
        js_snippet = (
            fn_match.group(1)
            + """
const cases = [
  ['local', { modelId: 'kandinsky-imagesr-2.0', displayName: 'Kandinsky ImageSR 2.0', engine: 'image-sr' }, 'image-sr'],
  ['local', { modelId: 'moss-image-sft-int8-convrot', displayName: 'MOSS Image', engine: 'moss-image' }, 'image-moss'],
  ['local', { modelId: 'hyperswap_1a_256', displayName: 'FaceFusion 3.9.0', engine: 'face-fusion' }, 'image-face-fusion'],
  ['local', { modelId: 'comfyui:flux-workflow', displayName: 'ComfyUI Flux', engine: 'comfyui' }, ''],
  ['chatgpt', { modelId: 'gpt-image-2.6-sunburst', displayName: 'GPT Image 2.6 Sunburst', engine: 'codex' }, ''],
  ['google', { modelId: 'gemini-nano-banana-3', displayName: 'Nano Banana 3', engine: 'gemini' }, ''],
  ['midjourney', { modelId: 'midjourney-v9', displayName: 'Midjourney v9', engine: 'midjourney' }, ''],
];
for (const [ch, item, expected] of cases) {
  const actual = resolveImageOperatorAppId(ch, item);
  if (actual !== expected) {
    throw new Error(`Mismatch for ${ch}/${item.modelId}: got ${actual}, expected ${expected}`);
  }
}
console.log('OPERATOR_MAPPING_OK');
"""
        )
        proc = subprocess.run(["node", "-e", js_snippet], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OPERATOR_MAPPING_OK", proc.stdout)

    def test_wujie_dashboard_has_no_inline_dom_event_handlers(self) -> None:
        html = STATIC_HTML_PATH.read_text(encoding="utf-8")
        # Include markup in JS templates, but exclude DOM property assignments.
        handler = re.compile(r"(?<!\.)\bon(?:click|change|input|submit|keydown|keyup|focus|blur)\s*=", re.I)
        self.assertIsNotNone(handler.search('<select onChange = "change()">'))
        self.assertIsNone(handler.search("choice.onchange=change;"))
        inline_handlers = handler.findall(html)
        self.assertEqual(inline_handlers, [], f"Wujie Shadow DOM breaks inline event handlers: {inline_handlers}")
        for required_binding in (
            "getElementById('chkCleanUnknown')?.addEventListener?.('change', syncCleanupDialogState)",
            "getElementById('chkCleanFailed')?.addEventListener?.('change', syncCleanupDialogState)",
            "getElementById('btnCancelCleanup')?.addEventListener?.('click', closeCleanupModal)",
            "getElementById('btnConfirmCleanup')?.addEventListener?.('click', executeCleanupTasks)",
        ):
            self.assertIn(required_binding, html)


if __name__ == "__main__":
    unittest.main()
