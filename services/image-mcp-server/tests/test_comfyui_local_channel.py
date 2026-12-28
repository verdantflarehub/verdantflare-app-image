from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image

from src.artifacts import ArtifactStore
from src.channel_authority import CALLER
from src.providers.codex import CodexProvider
from src.providers.comfyui import ComfyUIWorkflowProvider, validate_internal_origin
from src.providers.gemini import GEMINI_MODEL_CATALOG, GeminiProvider
from src.queue import TaskJob, TaskQueueManager
from src.tasks import TaskStore

ORG_A = "019a8700-0000-7000-8000-000000000001"
ORG_B = "019a8700-0000-7000-8000-000000000002"
USER_A = "019a8700-0000-7000-8000-000000000011"
PROJECT_A = "019a8700-0000-7000-8000-000000000101"
STUDIO_IN_AID = "019a8700-0000-7000-8000-000000000201"
STUDIO_OUT_AID = "019a8700-0000-7000-8000-000000000202"
OUTPUT_VERSION = "019a8700-0000-7000-8000-000000000302"
REMOTE_TASK_ID = "019a8700-0000-7000-8000-000000000301"


def _make_png_bytes(color: tuple[int, int, int] = (32, 160, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _load_golden_spec() -> dict:
    repo_root = Path(__file__).resolve().parents[4]
    golden_path = repo_root / "docs" / "design" / "app" / "comfyui" / "fixtures" / "golden_sdxl_lora_spec.v1.json"
    raw = json.loads(golden_path.read_text(encoding="utf-8"))
    return raw["spec"] if isinstance(raw, dict) and isinstance(raw.get("spec"), dict) else raw


class ComfyUILocalChannelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.artifacts = ArtifactStore(self.root / "artifacts", prewarm_on_create=False)
        self.tasks = TaskStore(self.root / "tasks.db")
        self.golden_spec = _load_golden_spec()
        self.published_active = True
        self.current_worker_digest: str | None = "sha256:" + "a" * 64
        self.published_items_override: list[dict] | None = None
        self.invoke_digest_mismatch = False
        self.output_png = _make_png_bytes((20, 180, 90))
        self.output_sha = hashlib.sha256(self.output_png).hexdigest()
        self.uploaded_inputs: dict[str, bytes] = {}
        self.headless_calls: list[dict] = []
        self.poll_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            path = request.url.path
            auth = request.headers.get("Authorization", "")

            if host == "comfyui-manager.verdantflare-app.svc.cluster.local":
                if auth != "Bearer comfy-internal-secret":
                    return httpx.Response(401, json={"error": "UNAUTHORIZED"})
                if path == "/internal/v1/comfyui/published-channels":
                    body = json.loads(request.content.decode("utf-8"))
                    if set(body.keys()) != {"organization_id", "mount_channel"}:
                        return httpx.Response(400, json={"error": "INVALID_PARAMETERS"})
                    if body["organization_id"] != ORG_A or body["mount_channel"] != "image" or not self.published_active:
                        return httpx.Response(200, json={"items": []})
                    if self.published_items_override is not None:
                        return httpx.Response(
                            200,
                            json={
                                "current_worker_image_digest": self.current_worker_digest,
                                "items": self.published_items_override,
                            },
                        )
                    return httpx.Response(
                        200,
                        json={
                            "current_worker_image_digest": self.current_worker_digest,
                            "items": [
                                {
                                    "published_api_id": "019a8700-0000-7000-8000-000000000999",
                                    "catalog_model_id": "comfyui:sdxl-lora-img2img@1.0.0",
                                    "engine": "comfyui",
                                    "channel_id": "local",
                                    "organization_id": ORG_A,
                                    "project_id": PROJECT_A,
                                    "endpoint_slug": "sdxl-lora-img2img",
                                    "version": "1.0.0",
                                    "display_name": "SDXL Lightning LoRA 图生图",
                                    "output_modality": "image",
                                    "mount_channel": "image",
                                    "reproducibility_level": "strict",
                                    "seed_policy": "caller_or_random",
                                    "vram_budget_mib": 15629,
                                    "source_badge": "本地",
                                    "worker_image_digest": "sha256:" + "a" * 64,
                                    "current_worker_image_digest": self.current_worker_digest,
                                    "spec": self.golden_spec,
                                }
                            ],
                        },
                    )
                if path == "/internal/apps/comfyui-api/call":
                    for hdr in ("X-Organization-Id", "X-User-Id", "X-Request-Id"):
                        if not request.headers.get(hdr):
                            return httpx.Response(400, json={"error": f"MISSING_{hdr}"})
                    call_body = json.loads(request.content.decode("utf-8"))
                    self.headless_calls.append(call_body)
                    tname = call_body["name"]
                    targs = call_body["arguments"]
                    if tname == "api.invoke":
                        if self.invoke_digest_mismatch:
                            return httpx.Response(
                                409,
                                json={
                                    "code": "WORKER_IMAGE_DIGEST_MISMATCH",
                                    "details": {
                                        "published_worker_image_digest": "sha256:" + "1" * 64,
                                        "worker_image_digest": "sha256:" + "2" * 64,
                                    },
                                },
                            )
                        if not self.published_active:
                            return httpx.Response(
                                404,
                                json={
                                    "isError": True,
                                    "structuredContent": {"error": {"code": "PUBLISHED_API_NOT_FOUND"}},
                                },
                            )
                        return httpx.Response(
                            200,
                            json={
                                "task_id": REMOTE_TASK_ID,
                                "project_id": targs["project_id"],
                                "state": "running",
                                "execution_pool": "headless_api",
                                "result": None,
                            },
                        )
                    if tname == "task.get":
                        self.poll_count += 1
                        if self.poll_count < 2:
                            return httpx.Response(
                                200,
                                json={
                                    "task_id": REMOTE_TASK_ID,
                                    "project_id": targs["project_id"],
                                    "state": "running",
                                    "result": None,
                                },
                            )
                        return httpx.Response(
                            200,
                            json={
                                "task_id": REMOTE_TASK_ID,
                                "project_id": targs["project_id"],
                                "state": "succeeded",
                                "result": [
                                    {
                                        "artifact_id": STUDIO_OUT_AID,
                                        "version_id": OUTPUT_VERSION, "store_id": ORG_B,
                                        "node_id": "9",
                                        "filename": "sdxl_out.png",
                                        "mime_type": "image/png",
                                        "size_bytes": len(self.output_png),
                                        "sha256": self.output_sha,
                                    }
                                ],
                            },
                        )
                    if tname == "task.cancel":
                        return httpx.Response(
                            200,
                            json={
                                "task_id": REMOTE_TASK_ID,
                                "project_id": targs["project_id"],
                                "state": "cancelled",
                                "cancel_requested": True,
                            },
                        )

            if host == "artifact.verdantflare-station.svc.cluster.local":
                if auth != "Bearer studio-artifact-secret":
                    return httpx.Response(401, json={"error": "UNAUTHORIZED"})
                if path == "/v2/artifacts/uploads" and request.method == "POST":
                    return httpx.Response(
                        200,
                        json={
                            "upload_id": "upl-1",
                            "artifact_id": STUDIO_IN_AID,
                            "version_id": "v1",
                        },
                    )
                if path == "/v2/artifacts/uploads/upl-1/content" and request.method == "PUT":
                    self.uploaded_inputs["upl-1"] = request.content
                    return httpx.Response(200, json={"ok": True})
                if path == "/v2/artifacts/uploads/upl-1/commit" and request.method == "POST":
                    meta = json.loads(request.content.decode("utf-8"))
                    raw = self.uploaded_inputs["upl-1"]
                    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
                    return httpx.Response(200, json={"artifact_id": STUDIO_IN_AID, "version_id": "v1"})
                if path == "/v2/artifacts/media/resolve":
                    if json.loads(request.content)["artifact_id"] == "vfa1_"+STUDIO_IN_AID:
                        return httpx.Response(200, json=dict(organization_id=ORG_A, store_id=ORG_B,
                            version_id=STUDIO_IN_AID, artifact_id=USER_A, mime="image/png",
                            sha256=self.reference.sha256, size=self.reference.size_bytes,
                            source=dict(project_id=PROJECT_A)))
                    self.assertEqual(json.loads(request.content), dict(project_id=PROJECT_A, artifact_id="vfa1_"+OUTPUT_VERSION))
                    return httpx.Response(200, json=dict(organization_id=ORG_A, created_by=USER_A,
                        store_id=ORG_B, version_id=OUTPUT_VERSION, artifact_id=STUDIO_OUT_AID, mime="image/png",
                        sha256=self.output_sha, size=len(self.output_png),
                        source=dict(kind="task_output", project_id=PROJECT_A, run_id=REMOTE_TASK_ID, service_id="comfyui")))
                if path == f"/v2/artifacts/media/vfa1_{OUTPUT_VERSION}/content" and request.method == "GET":
                    if request.headers["X-Project-Id"] != PROJECT_A or request.url.query:
                        return httpx.Response(403, json={"error": "FORBIDDEN"})
                    return httpx.Response(
                        200,
                        content=self.output_png,
                        headers={"Content-Type": "image/png"},
                    )

            return httpx.Response(404, json={"error": "NOT_FOUND"})

        self.http_client = httpx.Client(transport=httpx.MockTransport(handler))
        self.comfyui = ComfyUIWorkflowProvider(
            origin="http://comfyui-manager.verdantflare-app.svc.cluster.local:8091",
            token="comfy-internal-secret",
            artifact_service_url="https://artifact.verdantflare-station.svc.cluster.local:8094",
            artifact_service_token="studio-artifact-secret",
            poll_interval_seconds=0.01,
            timeout_seconds=10.0,
            http_client=self.http_client,
        )
        def default_project_authorize(pid: str, _auth=None, *, require_write: bool = True) -> dict[str, str]:
            _ = require_write
            caller = CALLER.get()
            if isinstance(caller, dict) and (caller.get("organization_id") or caller.get("user_id")):
                if pid != PROJECT_A or caller.get("organization_id") != ORG_A or not caller.get("user_id"):
                    raise ValueError("project_access_denied")
                return {"organization_id": str(caller["organization_id"]), "user_id": str(caller["user_id"])}
            return {"organization_id": ORG_A, "user_id": USER_A}

        self.queue = TaskQueueManager(
            tasks=self.tasks,
            artifacts=self.artifacts,
            codex_provider=CodexProvider(),
            gemini_provider=GeminiProvider(),
            google_authorize=default_project_authorize,
            comfyui_provider=self.comfyui,
        )

    def tearDown(self) -> None:
        self.http_client.close()
        self.tmp.cleanup()

    def test_workflow_auto_binding_cannot_create_a_control_field(self):
        model = "comfyui:demo@1.0.0"
        entry = dict(catalog_model_id=model, endpoint_slug="demo", version="1.0.0", available=True,
                     spec={"exposed_inputs": [{"name": "approval_id", "param_type": "artifact_image"}]})
        with (patch.object(self.comfyui, "_resolve_execution_principal"),
              patch.object(self.comfyui, "discover_models", return_value=[entry]),
              patch.object(self.comfyui, "_coerce_and_validate_slot_value") as read_input,
              patch.object(self.comfyui, "_call_headless_tool") as remote):
            for quote in (False, True):
                with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
                    self.comfyui.normalize(dict(model=model, source_artifact_id="original"),
                                           PROJECT_A, self.artifacts, _quote_only=quote)
            read_input.assert_not_called()
            remote.assert_not_called()

    def test_workflow_controls_block_invoke_but_allow_original_lookup(self):
        from src.providers.comfyui import ComfyUIProviderError

        journal = self.root / "original.json"
        params = dict(comfyui_authority=dict(organization_id=ORG_A, user_id=USER_A),
                      comfyui_workflow=dict(endpoint_slug="demo", version="1.0.0",
                                            resolved_params={"points": "1", "ref_image": "original"},
                                            media_slot_types={"ref_image": "artifact_image"}))

        def recover():
            self.comfyui.execute_or_recover(task_id="original", project_id=PROJECT_A, params=params,
                                           artifacts=self.artifacts, journal_path=journal)

        with (patch.object(self.comfyui, "_bridge_local_input_to_studio") as bridge,
              patch.object(self.comfyui, "_call_headless_tool", side_effect=LookupError) as remote):
            for submitted in (False, True):
                if submitted:
                    journal.write_text('{"submitted":true}', encoding="utf-8")
                with self.assertRaises(ComfyUIProviderError) as caught:
                    recover()
                self.assertEqual(caught.exception.code, "unsupported_parameter")
                self.assertEqual(caught.exception.uncertain, submitted)
                self.assertEqual(journal.exists(), submitted)
                if submitted:
                    self.assertEqual(journal.read_text(encoding="utf-8"), '{"submitted":true}')
            cancel_journal = self.root / "cancel.json"
            cancel_journal.write_bytes(journal.read_bytes())
            outcome = self.comfyui.cancel_remote_task(task_id="cancel", project_id=PROJECT_A, params=params,
                                                      artifacts=self.artifacts, journal_path=cancel_journal)
            self.assertFalse(outcome.confirmed_terminal)
            self.assertEqual(outcome.reason, "unsupported_parameter")
            self.assertEqual(cancel_journal.read_bytes(), journal.read_bytes())
            remote.assert_not_called()
            bridge.assert_not_called()
            journal.write_text(json.dumps(dict(submitted=True, remote_task_id=REMOTE_TASK_ID)), encoding="utf-8")
            with self.assertRaises(LookupError):
                recover()
            remote.assert_called_once()
            self.assertEqual(remote.call_args.args[1:], ("task.get", {"project_id": PROJECT_A, "task_id": REMOTE_TASK_ID}))
            bridge.assert_not_called()

    def test_image_binding_rejects_unmanaged_and_mismatched_input(self):
        from src.providers.comfyui import _Principal, ComfyUIProviderError
        principal = _Principal(organization_id=ORG_A, user_id=USER_A, caller_verified=True)
        def resolve(asset):
            return self.comfyui._bridge_local_input_to_studio(
                principal=principal, project_id=PROJECT_A, task_id=REMOTE_TASK_ID,
                local_artifact_id=asset.artifact_id, artifacts=self.artifacts)
        self.reference = self.artifacts.create_from_bytes(
            project_id=PROJECT_A, filename="local.png", data=_make_png_bytes(), media_type="image/png")
        with self.assertRaises(ComfyUIProviderError):
            resolve(self.reference)
        other = self.artifacts.create_from_bytes(
            project_id=PROJECT_A, filename="other.png", data=self.output_png, media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)})
        with self.assertRaises(ComfyUIProviderError):
            resolve(other)
        self.assertEqual(self.uploaded_inputs, {})

    def test_origin_allowlist_blocks_external_and_allows_cluster_dns(self) -> None:
        self.assertEqual(
            validate_internal_origin("http://comfyui-manager.verdantflare-app.svc.cluster.local:8091"),
            "http://comfyui-manager.verdantflare-app.svc.cluster.local:8091",
        )
        with self.assertRaisesRegex(ValueError, "comfyui_origin_not_allowed"):
            validate_internal_origin("https://api.example.com")
        with self.assertRaisesRegex(ValueError, "comfyui_origin_not_allowed"):
            validate_internal_origin("http://127.0.0.1:8091", allow_loopback=False)
        with self.assertRaisesRegex(ValueError, "comfyui_origin_invalid"):
            validate_internal_origin("http://user:pass@comfyui-manager.svc.cluster.local:8091")
        with self.assertRaisesRegex(ValueError, "comfyui_origin_invalid"):
            validate_internal_origin("http://comfyui-manager.svc.cluster.local:8091/extra/path")

    def test_dynamic_catalog_org_isolation_and_chinese_local_badge(self) -> None:
        gemini_snapshot_before = tuple(dict(x) for x in GEMINI_MODEL_CATALOG)

        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            caps = self.queue.capabilities()
        finally:
            CALLER.reset(tok)

        comfy_cap = next(e for e in caps["engines"] if e["engine"] == "comfyui")
        self.assertEqual(comfy_cap["channel"], "local")
        self.assertEqual(comfy_cap["channel_name"], "本地")
        self.assertEqual(comfy_cap["source_badge"], "本地")
        self.assertEqual(comfy_cap["supported_models"], ["comfyui:sdxl-lora-img2img@1.0.0"])
        self.assertEqual(comfy_cap["model_catalog"][0]["source_badge"], "本地")
        self.assertEqual(comfy_cap["model_catalog"][0]["operations"], ["edit"])
        t2i_entry = ComfyUIWorkflowProvider._build_catalog_entry(
            {
                "catalog_model_id": "comfyui:sdxl-t2i@1.0.0",
                "endpoint_slug": "sdxl-t2i",
                "version": "1.0.0",
                "spec": {"exposed_inputs": [{"name": "prompt", "value_type": "string", "required": True}]},
            }
        )
        self.assertEqual(t2i_entry["operations"], ["generate"])
        self.assertEqual(GEMINI_MODEL_CATALOG, gemini_snapshot_before)

        # Cross-org caller sees zero ORG_A workflows
        tok_b = CALLER.set({"organization_id": ORG_B, "user_id": USER_A})
        try:
            cached_b = self.queue.capabilities(allow_stale=True)
            self.assertEqual(next(e for e in cached_b["engines"] if e["engine"] == "comfyui")["supported_models"], [])
            caps_b = self.queue.capabilities()
        finally:
            CALLER.reset(tok_b)
        comfy_b = next(e for e in caps_b["engines"] if e["engine"] == "comfyui")
        self.assertEqual(comfy_b["supported_models"], [])

        # Malformed caller organization_id fails closed even if STATION_ORGANIZATION_ID is set
        with patch.dict(os.environ, {"STATION_ORGANIZATION_ID": ORG_A}, clear=False):
            tok_bad = CALLER.set({"organization_id": "not-a-uuid7", "user_id": USER_A})
            try:
                self.assertEqual(self.comfyui.discover_models(), [])
            finally:
                CALLER.reset(tok_bad)

    def test_end_to_end_execution_artifact_bridge_and_unpublish_drain(self) -> None:
        ref_bytes = _make_png_bytes((120, 40, 200))
        ref_art = self.artifacts.create_from_bytes(
            project_id=PROJECT_A,
            filename="ref.png",
            data=ref_bytes,
            media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)},
        )
        self.reference = ref_art

        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            prepared = self.queue.prepare(
                "comfyui",
                PROJECT_A,
                {
                    "action": "edit",
                    "model": "comfyui:sdxl-lora-img2img@1.0.0",
                    "prompt": "cinematic neon alley portrait",
                    "negative_prompt": "blurry, watermark",
                    "source_artifact_id": ref_art.artifact_id,
                    "denoise": 0.55,
                    "steps": 4,
                    "seed": 42,
                    "sampler": "euler",
                },
            )
        finally:
            CALLER.reset(tok)

        rec = self.tasks.create(
            project_id=PROJECT_A,
            idempotency_key="idem-comfy-e2e-1",
            engine="comfyui",
            model=prepared["model"],
            request_params=prepared,
        )
        self.assertTrue(self.tasks.claim_task(rec.task_id))

        # Simulate initial submit + unpublish BEFORE task finishes polling!
        # Override poll behavior so unpublish happens while remote task is already running.
        original_poll = self.comfyui._call_headless_tool

        def intercept_call(principal, tool_name, arguments):
            res = original_poll(principal, tool_name, arguments)
            if tool_name == "api.invoke":
                # Workflow is immediately unpublished right after submission!
                self.published_active = False
            return res

        with patch.object(self.comfyui, "_call_headless_tool", side_effect=intercept_call):
            self.queue._execute_comfyui(
                TaskJob(
                    task_id=rec.task_id,
                    project_id=PROJECT_A,
                    engine="comfyui",
                    action="edit",
                    params=prepared,
                )
            )
            import os
            from contextlib import nullcontext
            from src.order_media import verify_original
            with patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="http://artifact.verdantflare-station.svc.cluster.local",
                            IMAGE_ARTIFACT_SERVICE_TOKEN="studio-artifact-secret"), patch(
                    "src.channel_authority.create_client", side_effect=lambda _: nullcontext(self.http_client)):
                self.queue._finish_local_archive(rec.task_id)
                task = self.tasks.get(rec.task_id)
                actor = prepared["channel_authority"]
                tasks = TaskStore(self.root / "tasks.db")
                pinned = tasks.station_output(task, actor, 0)
                self.assertEqual(verify_original(tasks, task, actor, 0, pinned)["version_id"], OUTPUT_VERSION)
                with tasks._get_conn() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM image_originals").fetchone()[0], 0)
                with self.assertRaises(ValueError):
                    verify_original(tasks, task, actor, 0, dict(pinned, sha256="0"*64))

        # 1. In-flight task drained to completion and verified Studio artifact SHA-256
        done = self.tasks.get(rec.task_id)
        self.assertEqual(done.status, "completed")
        self.assertIsNotNone(done.artifact_id)
        out_art = self.artifacts.get(done.artifact_id, PROJECT_A)
        self.assertEqual(out_art.sha256, self.output_sha)
        self.assertEqual(out_art.metadata["source_badge"], "本地")
        self.assertEqual(out_art.metadata["comfyui_task_id"], REMOTE_TASK_ID)
        self.assertEqual(self.uploaded_inputs, {})

        invoke_call = next(c for c in self.headless_calls if c["name"] == "api.invoke")
        self.assertEqual(invoke_call["arguments"]["params"]["ref_image"], "vfa1_" + STUDIO_IN_AID)
        self.assertEqual(invoke_call["arguments"]["params"]["sampler_name"], "euler")
        self.assertEqual(invoke_call["arguments"]["params"]["seed"], 42)

        # 2. After unpublish, catalog removes workflow & new prepare() calls are immediately rejected
        tok2 = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            self.assertEqual(self.comfyui.capability()["supported_models"], [])
            with self.assertRaisesRegex(ValueError, "comfyui_workflow_unavailable"):
                self.queue.prepare(
                    "comfyui",
                    PROJECT_A,
                    {
                        "action": "generate",
                        "model": "comfyui:sdxl-lora-img2img@1.0.0",
                        "prompt": "rejected after unpublish",
                    },
                )
        finally:
            CALLER.reset(tok2)

    def test_exposed_inputs_rejects_unexposed_params_and_forwards_cancel(self) -> None:
        ref_art = self.artifacts.create_from_bytes(
            project_id=PROJECT_A,
            filename="ref2.png",
            data=_make_png_bytes((60, 80, 100)),
            media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)},
        )
        self.reference = ref_art
        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            with self.assertRaisesRegex(ValueError, "unsupported_workflow_parameter"):
                self.queue.prepare(
                    "comfyui",
                    PROJECT_A,
                    {
                        "action": "generate",
                        "model": "comfyui:sdxl-lora-img2img@1.0.0",
                        "prompt": "valid prompt",
                        "source_artifact_id": ref_art.artifact_id,
                        "workflow_params": {"injected_node_override": "forbidden"},
                    },
                )
            with self.assertRaisesRegex(ValueError, "missing_required_workflow_input:ref_image"):
                self.queue.prepare(
                    "comfyui",
                    PROJECT_A,
                    {
                        "action": "generate",
                        "model": "comfyui:sdxl-lora-img2img@1.0.0",
                        "prompt": "missing ref image",
                    },
                )
            prepared = self.queue.prepare(
                "comfyui",
                PROJECT_A,
                {
                    "action": "edit",
                    "model": "comfyui:sdxl-lora-img2img@1.0.0",
                    "prompt": "cancel me",
                    "source_artifact_id": ref_art.artifact_id,
                },
            )
        finally:
            CALLER.reset(tok)

        rec = self.tasks.create(
            project_id=PROJECT_A,
            idempotency_key="idem-comfy-cancel-1",
            engine="comfyui",
            model=prepared["model"],
            request_params=prepared,
        )
        journal = self.queue._comfyui_journal(rec.task_id)
        journal.write_text(json.dumps({"remote_task_id": REMOTE_TASK_ID}), encoding="utf-8")
        outcome = self.queue.cancel_comfyui_task(rec)
        self.assertTrue(outcome)
        self.assertTrue(outcome.confirmed_terminal)
        self.assertEqual(outcome.terminal_status, "canceled")
        cancel_call = next(c for c in self.headless_calls if c["name"] == "task.cancel")
        self.assertEqual(cancel_call["arguments"]["task_id"], REMOTE_TASK_ID)

    def test_cancel_and_status_enforce_caller_org_and_write_authorization(self) -> None:
        from src import server as server_mod

        ref_art = self.artifacts.create_from_bytes(
            project_id=PROJECT_A,
            filename="ref-auth.png",
            data=_make_png_bytes((70, 90, 110)),
            media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)},
        )
        self.reference = ref_art
        allow_write = True

        def strict_authorize(pid: str, _auth=None, *, require_write: bool = True) -> dict[str, str]:
            caller = CALLER.get() or {}
            if pid != PROJECT_A:
                raise ValueError("project_access_denied")
            if caller.get("organization_id") != ORG_A:
                raise ValueError("project_access_denied")
            if require_write and not allow_write:
                raise ValueError("project_access_denied")
            return {"organization_id": caller["organization_id"], "user_id": caller["user_id"]}

        self.queue.google_authorize = strict_authorize
        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            prepared = self.queue.prepare(
                "comfyui",
                PROJECT_A,
                {
                    "action": "edit",
                    "model": "comfyui:sdxl-lora-img2img@1.0.0",
                    "prompt": "auth guarded cancel",
                    "source_artifact_id": ref_art.artifact_id,
                },
            )
        finally:
            CALLER.reset(tok)

        rec = self.tasks.create(
            project_id=PROJECT_A,
            idempotency_key="idem-comfy-auth-cancel-1",
            engine="comfyui",
            model=prepared["model"],
            request_params=prepared,
        )

        with (
            patch.object(server_mod, "tasks", self.tasks),
            patch.object(server_mod, "artifacts", self.artifacts),
            patch.object(server_mod, "queue_manager", self.queue),
        ):
            # 1. Unauthenticated caller without CALLER cannot cancel or inspect
            with self.assertRaisesRegex(ValueError, "verified_studio_identity_required"):
                server_mod.image_cancel(rec.task_id)
            with self.assertRaisesRegex(ValueError, "verified_studio_identity_required"):
                server_mod.image_status(rec.task_id)

            # 2. Cross-org caller ORG_B cannot cancel, inspect status, or read result
            tok_b = CALLER.set({"organization_id": ORG_B, "user_id": USER_A})
            try:
                with self.assertRaisesRegex(ValueError, "project_access_denied"):
                    server_mod.image_cancel(rec.task_id)
                with self.assertRaisesRegex(ValueError, "project_access_denied"):
                    server_mod.image_status(rec.task_id)
                with self.assertRaisesRegex(ValueError, "project_access_denied"):
                    server_mod.image_result(rec.task_id)
            finally:
                CALLER.reset(tok_b)

            # 3. Same-org caller with read-only access (write revoked) can read status, but cannot cancel
            allow_write = False
            tok_ro = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
            try:
                st_payload = json.loads(server_mod.image_status(rec.task_id).content[0].text)
                self.assertEqual(st_payload["task_id"], rec.task_id)
                with self.assertRaisesRegex(ValueError, "project_access_denied"):
                    server_mod.image_cancel(rec.task_id)
            finally:
                CALLER.reset(tok_ro)
            self.assertEqual(self.tasks.get(rec.task_id).status, "queued")

            # 4. Missing project authorization config MUST fail closed even for a same-org caller (R2-H01)
            from src.channel_authority import authorize as real_project_authorize

            self.queue.google_authorize = lambda pid, auth=None, *, require_write=True: real_project_authorize(
                self.http_client, pid, auth, require_write=require_write
            )
            with patch.dict(
                os.environ,
                {"IMAGE_PROJECT_SERVICE_URL": "", "IMAGE_PROJECT_SERVICE_TOKEN": ""},
                clear=False,
            ):
                tok_unconf = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
                try:
                    with self.assertRaisesRegex(ValueError, "project_authorization_not_configured"):
                        self.comfyui.authorize_task_caller(
                            project_id=PROJECT_A,
                            params=prepared,
                            authorize_fn=self.queue.google_authorize,
                            require_write=True,
                        )
                    with self.assertRaisesRegex(ValueError, "project_authorization_not_configured"):
                        server_mod.image_cancel(rec.task_id)
                    with self.assertRaisesRegex(ValueError, "project_authorization_not_configured"):
                        server_mod.image_status(rec.task_id)
                    with self.assertRaisesRegex(ValueError, "project_authorization_not_configured"):
                        server_mod.image_result(rec.task_id)
                finally:
                    CALLER.reset(tok_unconf)

    def test_unconfirmed_cancel_replays_submit_keeps_journal_and_blocks_delete(self) -> None:
        from starlette.applications import Starlette
        from starlette.routing import Route
        from starlette.testclient import TestClient
        from src import dashboard as dash_mod
        from src import server as server_mod

        ref_art = self.artifacts.create_from_bytes(
            project_id=PROJECT_A,
            filename="ref-unconfirmed.png",
            data=_make_png_bytes((90, 120, 150)),
            media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)},
        )
        self.reference = ref_art
        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            prepared = self.queue.prepare(
                "comfyui",
                PROJECT_A,
                {
                    "action": "edit",
                    "model": "comfyui:sdxl-lora-img2img@1.0.0",
                    "prompt": "unconfirmed cancel test",
                    "source_artifact_id": ref_art.artifact_id,
                },
            )
        finally:
            CALLER.reset(tok)

        rec = self.tasks.create(
            project_id=PROJECT_A,
            idempotency_key="idem-comfy-unconfirmed-1",
            engine="comfyui",
            model=prepared["model"],
            request_params=prepared,
        )
        self.tasks.update_status(rec.task_id, "running", error="submission_unknown", phase="submission_unknown")
        journal = self.queue._comfyui_journal(rec.task_id)
        # Simulate api.invoke transport timeout: submitted=True persisted, remote_task_id missing!
        journal.write_text(
            json.dumps({"submitted": True, "bridged_inputs": {"ref_image": STUDIO_IN_AID}}),
            encoding="utf-8",
        )

        remote_cancel_confirmed = False
        orig_call = self.comfyui._call_headless_tool

        def staged_headless(principal, tool_name, arguments):
            if tool_name == "api.invoke":
                self.assertEqual(arguments["params"]["ref_image"], "vfa1_" + STUDIO_IN_AID)
            if tool_name == "task.cancel" and not remote_cancel_confirmed:
                self.headless_calls.append({"name": tool_name, "arguments": arguments})
                return {
                    "task_id": REMOTE_TASK_ID,
                    "project_id": arguments["project_id"],
                    "state": "reconciling",
                    "cancel_requested": True,
                }
            if tool_name == "task.get" and not remote_cancel_confirmed:
                self.headless_calls.append({"name": tool_name, "arguments": arguments})
                return {
                    "task_id": REMOTE_TASK_ID,
                    "project_id": arguments["project_id"],
                    "state": "reconciling",
                    "result": None,
                }
            if tool_name == "task.get" and remote_cancel_confirmed:
                self.headless_calls.append({"name": tool_name, "arguments": arguments})
                return {
                    "task_id": REMOTE_TASK_ID,
                    "project_id": arguments["project_id"],
                    "state": "cancelled",
                    "result": None,
                }
            return orig_call(principal, tool_name, arguments)

        app = Starlette(routes=[Route("/api/tasks/{task_id}", dash_mod.api_delete_task, methods=["DELETE"])])
        app.state.tasks = self.tasks
        app.state.artifacts = self.artifacts
        app.state.queue_manager = self.queue

        with (
            patch.object(self.comfyui, "_call_headless_tool", side_effect=staged_headless),
            patch.object(server_mod, "tasks", self.tasks),
            patch.object(server_mod, "artifacts", self.artifacts),
            patch.object(server_mod, "queue_manager", self.queue),
            patch.object(dash_mod, "check_auth", return_value=True),
        ):
            tok_c = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
            try:
                cancel_res = json.loads(server_mod.image_cancel(rec.task_id).content[0].text)
            finally:
                CALLER.reset(tok_c)

            # Must replay api.invoke with deterministic idempotency key and keep local status non-terminal!
            self.assertFalse(cancel_res["canceled"])
            self.assertTrue(cancel_res["cancel_pending"])
            self.assertEqual(cancel_res["status"], "running")
            self.assertEqual(cancel_res["phase"], "canceling")
            saved_journal = json.loads(journal.read_text(encoding="utf-8"))
            self.assertEqual(saved_journal["remote_task_id"], REMOTE_TASK_ID)
            self.assertTrue(journal.with_suffix(".cancel").exists())

            # cleanup_tasks must NOT wipe journal or delete task while unconfirmed
            clean_res = self.queue.cleanup_tasks(clean_unknown=True)
            self.assertEqual(clean_res["cleaned_unknown_count"], 0)
            self.assertTrue(journal.exists())

            # DELETE /api/tasks/{id} must reject with 409 while remote cancel is unconfirmed
            with TestClient(app) as client:
                del_pending = client.delete(f"/api/tasks/{rec.task_id}")
                self.assertEqual(del_pending.status_code, 409)
                self.assertEqual(del_pending.json()["error"], "task_cancel_pending")
            self.assertTrue(journal.exists())

            # Once ComfyUI confirms terminal cancelled, status converges to canceled and DELETE succeeds!
            remote_cancel_confirmed = True
            tok_s = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
            try:
                status_res = json.loads(server_mod.image_status(rec.task_id).content[0].text)
            finally:
                CALLER.reset(tok_s)
            self.assertEqual(status_res["status"], "canceled")
            self.assertEqual(status_res["phase"], "canceled")

            with TestClient(app) as client:
                del_ok = client.delete(f"/api/tasks/{rec.task_id}")
                self.assertEqual(del_ok.status_code, 200)
                self.assertTrue(del_ok.json()["deleted"])
            self.assertFalse(journal.exists())
            self.assertFalse(journal.with_suffix(".cancel").exists())

    def test_static_index_derives_capability_badges_from_operations(self) -> None:
        index_html = (Path(__file__).resolve().parents[1] / "src" / "static" / "index.html").read_text(encoding="utf-8")
        dynamic_push_block = index_html.split("const deriveCapsFromOperations = (ops) =>", 1)[1].split("const totalCount =", 1)[0]
        self.assertIn("if (ops.includes('generate') || ops.includes('image.generate')) outCaps.push(['T2I', '文生图']);", dynamic_push_block)
        self.assertIn("if (ops.includes('edit') || ops.includes('image.edit')) outCaps.push(['I2I', '图生图']);", dynamic_push_block)
        self.assertIn("const isComfyUIDynamic = lowerCode.startsWith('comfyui:')", dynamic_push_block)
        self.assertIn("if (isComfyUIDynamic && Array.isArray(catalogItem.operations)", dynamic_push_block)
        self.assertIn("caps: deriveCapsFromOperations(resolvedOps)", dynamic_push_block)

    def test_digest_mismatch_retains_catalog_entry_marks_unavailable_and_rejects_submit(self) -> None:
        from starlette.applications import Starlette
        from starlette.routing import Route
        from starlette.testclient import TestClient
        from src import dashboard as dash_mod
        from src.providers.comfyui import normalize_repo_digest

        old_digest = "sha256:" + "1" * 64
        live_digest = "sha256:" + "2" * 64
        self.current_worker_digest = live_digest
        self.published_items_override = [
            {
                "published_api_id": "019a8700-0000-7000-8000-000000000908",
                "catalog_model_id": "comfyui:sdxl-lora-img2img@1.0.8",
                "engine": "comfyui",
                "channel_id": "local",
                "organization_id": ORG_A,
                "project_id": PROJECT_A,
                "endpoint_slug": "sdxl-lora-img2img",
                "version": "1.0.8",
                "display_name": "SDXL Lightning LoRA 图生图",
                "output_modality": "image",
                "mount_channel": "image",
                "reproducibility_level": "strict",
                "seed_policy": "caller_or_random",
                "vram_budget_mib": 9664,
                "source_badge": "本地",
                "worker_image_digest": old_digest,
                "spec": self.golden_spec,
            },
            {
                "published_api_id": "019a8700-0000-7000-8000-000000000909",
                "catalog_model_id": "comfyui:sdxl-lora-img2img@1.0.9",
                "engine": "comfyui",
                "channel_id": "local",
                "organization_id": ORG_A,
                "project_id": PROJECT_A,
                "endpoint_slug": "sdxl-lora-img2img",
                "version": "1.0.9",
                "display_name": "SDXL Lightning LoRA 图生图",
                "output_modality": "image",
                "mount_channel": "image",
                "reproducibility_level": "strict",
                "seed_policy": "caller_or_random",
                "vram_budget_mib": 9664,
                "source_badge": "本地",
                "worker_image_digest": f"registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app@{live_digest.upper()}",
                "spec": self.golden_spec,
            },
        ]

        self.assertEqual(
            normalize_repo_digest(f"registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app@{live_digest.upper()}"),
            live_digest,
        )
        self.assertIsNone(
            normalize_repo_digest("registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app:comfyui-worker-v0.1.25")
        )

        ref_art = self.artifacts.create_from_bytes(
            project_id=PROJECT_A,
            filename="ref-mismatch.png",
            data=_make_png_bytes((10, 20, 30)),
            media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)},
        )
        self.reference = ref_art

        tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
        try:
            cap = self.comfyui.capability()
            self.assertTrue(cap["enabled"])
            # Mismatched 1.0.8 is excluded from supported_models, while 1.0.9 is ready
            self.assertEqual(cap["supported_models"], ["comfyui:sdxl-lora-img2img@1.0.9"])
            self.assertEqual(cap["model"], "comfyui:sdxl-lora-img2img@1.0.9")

            # Both 1.0.8 and 1.0.9 remain visible in model_catalog / models / published_workflows
            for key in ("model_catalog", "models", "published_workflows"):
                by_id = {entry["model_id"]: entry for entry in cap[key]}
                self.assertEqual(
                    set(by_id.keys()),
                    {"comfyui:sdxl-lora-img2img@1.0.8", "comfyui:sdxl-lora-img2img@1.0.9"},
                )
                entry_108 = by_id["comfyui:sdxl-lora-img2img@1.0.8"]
                self.assertFalse(entry_108["available"])
                self.assertIs(entry_108["digest_compatible"], False)
                self.assertEqual(entry_108["reason"], "worker_image_digest_mismatch")
                self.assertEqual(entry_108["expected_worker_image_digest"], old_digest)
                self.assertEqual(entry_108["current_worker_image_digest"], live_digest)
                self.assertIn("不一致", entry_108["status_detail"])

                entry_109 = by_id["comfyui:sdxl-lora-img2img@1.0.9"]
                self.assertTrue(entry_109["available"])
                self.assertIs(entry_109["digest_compatible"], True)
                self.assertIsNone(entry_109["reason"])
                self.assertEqual(entry_109["expected_worker_image_digest"], live_digest)
                self.assertEqual(entry_109["current_worker_image_digest"], live_digest)

            # Forcing prepare() on mismatched 1.0.8 fails immediately with comfyui_worker_image_digest_mismatch
            with self.assertRaisesRegex(ValueError, "^comfyui_worker_image_digest_mismatch$"):
                self.queue.prepare(
                    "comfyui",
                    PROJECT_A,
                    {
                        "action": "edit",
                        "model": "comfyui:sdxl-lora-img2img@1.0.8",
                        "prompt": "forced mismatch",
                        "source_artifact_id": ref_art.artifact_id,
                    },
                )

            # Dashboard HTTP POST /api/tasks returns 409 comfyui_worker_image_digest_mismatch without creating a task
            dash_app = Starlette(routes=[Route("/api/tasks", dash_mod.api_create_task, methods=["POST"])])
            dash_app.state.tasks = self.tasks
            dash_app.state.queue_manager = self.queue
            with patch.object(dash_mod, "check_auth", return_value=True), TestClient(dash_app) as client:
                http_res = client.post(
                    "/api/tasks",
                    json={
                        "project_id": PROJECT_A,
                        "engine": "comfyui",
                        "model": "comfyui:sdxl-lora-img2img@1.0.8",
                        "prompt": "forced mismatch via dashboard",
                        "source_artifact_id": ref_art.artifact_id,
                    },
                )
                self.assertEqual(http_res.status_code, 409)
                self.assertEqual(http_res.json()["error"], "comfyui_worker_image_digest_mismatch")

            # Compatible 1.0.9 prepares cleanly; if strict 409 occurs at runtime (even on recovery), it fails deterministically
            prepared_109 = self.queue.prepare(
                "comfyui",
                PROJECT_A,
                {
                    "action": "edit",
                    "model": "comfyui:sdxl-lora-img2img@1.0.9",
                    "prompt": "strict runtime check",
                    "source_artifact_id": ref_art.artifact_id,
                },
            )
        finally:
            CALLER.reset(tok)

        rec = self.tasks.create(
            project_id=PROJECT_A,
            idempotency_key="idem-strict-runtime-mismatch",
            engine="comfyui",
            model=prepared_109["model"],
            request_params=prepared_109,
        )
        self.tasks.update_status(rec.task_id, "running", error="submission_unknown", phase="submission_unknown")
        journal = self.queue._comfyui_journal(rec.task_id)
        journal.write_text(
            json.dumps({"submitted": True, "bridged_inputs": {"ref_image": STUDIO_IN_AID}}),
            encoding="utf-8",
        )
        self.invoke_digest_mismatch = True
        self.queue.poll_comfyui_task(rec.task_id)
        failed_rec = self.tasks.get(rec.task_id)
        self.assertEqual(failed_rec.status, "failed")
        self.assertEqual(failed_rec.phase, "failed")
        self.assertEqual(failed_rec.error, "comfyui_worker_image_digest_mismatch")

    def test_digest_unknown_or_mutable_tag_fails_closed(self) -> None:
        ref_art = self.artifacts.create_from_bytes(
            project_id=PROJECT_A,
            filename="ref-unknown.png",
            data=_make_png_bytes((40, 50, 60)),
            media_type="image/png",
            metadata={"origin": "station", "station_id": "vfa1_" + STUDIO_IN_AID,
                      "content_ref": dict(store_id=ORG_B, artifact_id=USER_A, version_id=STUDIO_IN_AID)},
        )
        self.reference = ref_art
        for bad_exec_digest in (
            None,
            "",
            "sha256:" + "0" * 64,
            "registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app:comfyui-worker-v0.1.25",
            "not-a-digest",
        ):
            with self.subTest(bad_exec_digest=bad_exec_digest):
                self.current_worker_digest = bad_exec_digest
                self.published_items_override = [
                    {
                        "published_api_id": "019a8700-0000-7000-8000-000000000910",
                        "catalog_model_id": "comfyui:sdxl-lora-img2img@1.0.8",
                        "engine": "comfyui",
                        "channel_id": "local",
                        "organization_id": ORG_A,
                        "project_id": PROJECT_A,
                        "endpoint_slug": "sdxl-lora-img2img",
                        "version": "1.0.8",
                        "display_name": "SDXL Lightning LoRA 图生图",
                        "output_modality": "image",
                        "mount_channel": "image",
                        "reproducibility_level": "strict",
                        "seed_policy": "caller_or_random",
                        "vram_budget_mib": 9664,
                        "source_badge": "本地",
                        "worker_image_digest": "sha256:" + "1" * 64,
                        "current_worker_image_digest": bad_exec_digest,
                        "reason": "worker_image_digest_unknown" if bad_exec_digest is None else None,
                        "spec": self.golden_spec,
                    }
                ]
                tok = CALLER.set({"organization_id": ORG_A, "user_id": USER_A})
                try:
                    cap = self.comfyui.capability()
                    self.assertFalse(cap["enabled"])
                    self.assertEqual(cap["supported_models"], [])
                    self.assertEqual(len(cap["model_catalog"]), 1)
                    entry = cap["model_catalog"][0]
                    self.assertFalse(entry["available"])
                    self.assertEqual(entry["digest_compatible"], "unknown")
                    self.assertEqual(entry["reason"], "worker_image_digest_unknown")
                    params = dict(action="edit", model="comfyui:sdxl-lora-img2img@1.0.8",
                                  prompt="quote", source_artifact_id="vfa1_" + STUDIO_IN_AID)
                    def read_quote():
                        return self.comfyui.quote(params, PROJECT_A, self.artifacts, lambda *_a, **_kw: CALLER.get())

                    with patch.object(self.comfyui, "_call_headless_tool", return_value={}) as call:
                        if bad_exec_digest is None:
                            read_quote()
                            call.assert_called_once()
                            self.assertEqual(call.call_args.args[1], "measure")
                            self.assertEqual(call.call_args.args[2]["version"], "1.0.8")
                        else:
                            with self.assertRaisesRegex(ValueError, "^comfyui_worker_image_digest_unknown$"):
                                read_quote()
                            call.assert_not_called()
                    with self.assertRaisesRegex(ValueError, "^comfyui_worker_image_digest_unknown$"):
                        self.queue.prepare(
                            "comfyui",
                            PROJECT_A,
                            {
                                "action": "edit",
                                "model": "comfyui:sdxl-lora-img2img@1.0.8",
                                "prompt": "fail closed on unknown digest",
                                "source_artifact_id": ref_art.artifact_id,
                            },
                        )
                finally:
                    CALLER.reset(tok)


if __name__ == "__main__":
    unittest.main()
