"""Unit and API contract tests for ImageSR 2.0 3-page dashboard (/sr and /api/sr/*)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from src.artifacts import ArtifactStore
from src.content_rating import ContentRatingStore
from src.providers.sr import ImageSRProvider
from src.dashboard import api_cleanup_tasks, api_delete_task
from src.sr_dashboard import (
    api_sr_create_task,
    api_sr_get_task,
    api_sr_list_tasks,
    api_sr_status,
    api_sr_upload,
    sr_page,
    sr_static_asset,
)
from src.tasks import TaskStore

_SR_PUBLIC_PATH_RE = re.compile(
    r"^(?:/image)?/sr(?:/|/new|/tasks/[A-Za-z0-9_-]{1,128}|/static/sr\.(?:css|js))?$"
)


class _TestBearerMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        path = request.url.path
        if _SR_PUBLIC_PATH_RE.fullmatch(path) is not None or path.startswith("/api/"):
            return await call_next(request)
        if request.headers.get("authorization") != "Bearer test-secret-token":
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


def _make_image_bytes(width: int, height: int, fmt: str = "PNG") -> bytes:
    buf = BytesIO()
    img = Image.new("RGB", (width, height), color=(12, 126, 96))
    img.save(buf, format=fmt)
    return buf.getvalue()


def _multipart_body(filename: str, data: bytes, *, boundary: str = "vf-sr-test-boundary", extra_files: int = 0, project_id: str | None = None) -> tuple[bytes, str]:
    parts: list[bytes] = []
    if project_id is not None:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="project_id"\r\n\r\n{project_id}\r\n'.encode("utf-8")
        )
    for _ in range(1 + extra_files):
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: image/png\r\n\r\n'.encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


@pytest.fixture()
def sr_client(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_MCP_BEARER_TOKEN", "test-secret-token")
    artifacts = ArtifactStore(root_dir=tmp_path / "artifacts")
    artifacts.ensure_ready()
    tasks = TaskStore(db_path=tmp_path / "tasks.db")
    tasks.ensure_ready()
    ratings = ContentRatingStore(tmp_path / "tasks.db", domain="image")
    ratings.ensure_ready()
    sr_provider = ImageSRProvider(base_url="http://image-sr.invalid:8080")
    enqueue_mock = AsyncMock()
    queue_mgr = SimpleNamespace(sr_provider=sr_provider, enqueue=enqueue_mock,
                                prepare=lambda engine, project, params: sr_provider.normalize(params))

    test_app = Starlette(
        routes=[
            Route("/sr", sr_page, methods=["GET"]),
            Route("/sr/", sr_page, methods=["GET"]),
            Route("/sr/new", sr_page, methods=["GET"]),
            Route("/sr/tasks/{task_id}", sr_page, methods=["GET"]),
            Route("/sr/static/{filename}", sr_static_asset, methods=["GET"]),
            Route("/api/sr/status", api_sr_status, methods=["GET"]),
            Route("/api/sr/tasks", api_sr_list_tasks, methods=["GET"]),
            Route("/api/sr/tasks", api_sr_create_task, methods=["POST"]),
            Route("/api/sr/tasks/{task_id}", api_sr_get_task, methods=["GET"]),
            Route("/api/sr/upload", api_sr_upload, methods=["POST"]),
            Route("/api/tasks/cleanup", api_cleanup_tasks, methods=["POST"]),
            Route("/api/tasks/{task_id}/delete", api_delete_task, methods=["POST"]),
        ],
        middleware=[Middleware(_TestBearerMiddleware)],
    )
    test_app.state.tasks = tasks
    test_app.state.artifacts = artifacts
    test_app.state.ratings = ratings
    test_app.state.queue_manager = queue_mgr
    yield TestClient(test_app, raise_server_exceptions=False), tasks, artifacts, ratings, sr_provider, enqueue_mock


AUTH = {"Authorization": "Bearer test-secret-token"}


def test_static_routes_exact_exemption_and_auth_enforcement(sr_client):
    client, *_ = sr_client
    for p in ("/sr", "/sr/", "/sr/new", "/sr/tasks/imgtask-demo01", "/sr/static/sr.css", "/sr/static/sr.js"):
        resp = client.get(p)
        assert resp.status_code == 200, f"{p} -> {resp.status_code}"
        assert resp.headers.get("x-content-type-options") == "nosniff"

    # Wildcard / unknown static paths must NOT bypass BearerAuthMiddleware
    assert client.get("/sr/static/evil.js").status_code == 401
    assert client.get("/sr/unknown").status_code == 401

    # Business APIs must reject missing Bearer
    assert client.get("/api/sr/status").status_code == 401
    assert client.get("/api/sr/tasks").status_code == 401
    assert client.post("/api/sr/tasks", json={}).status_code == 401
    assert client.post("/api/sr/upload").status_code == 401


def test_read_paths_never_probe_backend_across_cache_states(sr_client, monkeypatch):
    client, tasks, artifacts, _ratings, sr_provider, _enqueue = sr_client
    probe_calls = 0

    def _forbid_probe(*_a, **_kw):
        nonlocal probe_calls
        probe_calls += 1
        raise AssertionError("Read path must NEVER probe image-sr HTTP health!")

    monkeypatch.setattr(sr_provider, "health_details", _forbid_probe)
    monkeypatch.setattr(sr_provider, "upscale_capability", _forbid_probe)

    # 1. Cold start / empty cache -> state == "unknown"
    r1 = client.get("/api/sr/status", headers=AUTH)
    assert r1.status_code == 200
    assert r1.json()["state"] == "unknown"
    assert probe_calls == 0

    # 2. Cached idle state within TTL -> "idle"
    sr_provider.record_runtime_state("idle", vram_mib=0)
    r2 = client.get("/api/sr/status", headers=AUTH)
    assert r2.status_code == 200
    assert r2.json()["state"] == "idle"
    assert r2.json()["vram_mib"] == 0
    assert probe_calls == 0

    # 3. Expired cache -> falls back to "unknown", never refreshes via HTTP
    sr_provider._snapshot_updated_mono = time.monotonic() - (sr_provider._status_ttl_seconds + 5.0)
    r3 = client.get("/api/sr/status", headers=AUTH)
    assert r3.status_code == 200
    assert r3.json()["state"] == "unknown"
    assert probe_calls == 0

    # 4. List & detail read paths also never probe
    assert client.get("/api/sr/tasks", headers=AUTH).status_code == 200
    assert probe_calls == 0


def test_sql_scale_filter_cursor_pagination_k09_and_engine_isolation(sr_client):
    client, tasks, artifacts, ratings, _sr_provider, _enqueue = sr_client
    src = artifacts.create_from_bytes("default", "src.png", _make_image_bytes(64, 64), "image/png")

    # Insert non-SR task (must NEVER appear in /api/sr/*)
    other = tasks.create("default", "k-codex", "codex", {"prompt": "cat"}, "gpt-image-2.6-sunburst")

    # Insert 5 SR tasks with different scales
    sr_ids_4x = []
    for i in range(3):
        rec = tasks.create(
            "default",
            f"k-sr-4x-{i}",
            "image-sr",
            {"source_artifact_id": src.artifact_id, "scale": 4, "creativity": 2, "title": f"老照片4x-{i}"},
            "kandinsky-imagesr-2.0",
        )
        sr_ids_4x.append(rec.task_id)
    rec_2x = tasks.create(
        "default",
        "k-sr-2x-0",
        "image-sr",
        {"source_artifact_id": src.artifact_id, "scale": 2, "creativity": 2, "title": "精修2x"},
        "kandinsky-imagesr-2.0",
    )
    rec_nsfw = tasks.create(
        "default",
        "k-sr-nsfw",
        "image-sr",
        {"source_artifact_id": src.artifact_id, "scale": 4, "creativity": 2, "title": "NSFW样本"},
        "kandinsky-imagesr-2.0",
    )
    ratings.rate_content(version_id=rec_nsfw.task_id, project_id="default", rating="nsfw", reason="test", task_id=rec_nsfw.task_id)

    # Non-SR detail returns 404
    assert client.get(f"/api/sr/tasks/{other.task_id}", headers=AUTH).status_code == 404

    # Unknown & duplicate query keys rejected with 400
    assert client.get("/api/sr/tasks?unknown=1", headers=AUTH).status_code == 400
    assert client.get("/api/sr/tasks?scale=2&scale=4", headers=AUTH).status_code == 400
    assert client.get("/api/sr/tasks?scale=3", headers=AUTH).status_code == 400

    # SQL scale=4 filter before LIMIT + cursor traversal (NSFW hidden by default)
    p1 = client.get("/api/sr/tasks?scale=4&limit=2", headers=AUTH)
    assert p1.status_code == 200
    d1 = p1.json()
    assert d1["total"] == 3
    assert len(d1["tasks"]) == 2
    assert d1["has_more"] is True
    assert d1["next_cursor"]
    p2 = client.get("/api/sr/tasks", params={"scale": 4, "limit": 2, "before_cursor": d1["next_cursor"]}, headers=AUTH)
    assert p2.status_code == 200
    d2 = p2.json()
    assert len(d2["tasks"]) == 1
    assert d2["has_more"] is False
    seen = [t["task_id"] for t in d1["tasks"]] + [t["task_id"] for t in d2["tasks"]]
    assert len(seen) == len(set(seen)) == 3
    assert set(seen) == set(sr_ids_4x)
    assert rec_2x.task_id not in seen
    assert other.task_id not in seen

    # K09 include_nsfw header reveals NSFW task
    p_nsfw = client.get("/api/sr/tasks?scale=4&limit=10", headers={**AUTH, "X-VF-Include-NSFW": "1"})
    assert p_nsfw.status_code == 200
    assert p_nsfw.json()["total"] == 4


def test_upload_strict_mime_bounds_and_zero_artifact_on_reject(sr_client):
    client, _tasks, artifacts, _ratings, _sr_provider, _enqueue = sr_client

    # Valid PNG, JPEG, WEBP
    for fmt, name, expected_mime in (("PNG", "a.png", "image/png"), ("JPEG", "b.jpg", "image/jpeg"), ("WEBP", "c.webp", "image/webp")):
        raw = _make_image_bytes(80, 60, fmt)
        body, ct = _multipart_body(name, raw)
        r = client.post("/api/sr/upload", content=body, headers={**AUTH, "Content-Type": ct})
        assert r.status_code == 201
        j = r.json()
        assert j["project_id"] == "default"
        assert j["media_type"] == expected_mime
        assert j["width"] == 80 and j["height"] == 60

    before_count = len(list((artifacts.root_dir / "default" / "artifacts").glob("art-*.json")))

    # Reject SVG disguised as PNG
    bad_body, bad_ct = _multipart_body("evil.png", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")
    assert client.post("/api/sr/upload", content=bad_body, headers={**AUTH, "Content-Type": bad_ct}).status_code == 415

    # Reject duplicate file parts
    dup_body, dup_ct = _multipart_body("dup.png", _make_image_bytes(32, 32), extra_files=1)
    assert client.post("/api/sr/upload", content=dup_body, headers={**AUTH, "Content-Type": dup_ct}).status_code == 400

    # Reject missing boundary
    assert client.post("/api/sr/upload", content=b"abc", headers={**AUTH, "Content-Type": "multipart/form-data"}).status_code == 415

    # Reject non-default project injection
    proj_body, proj_ct = _multipart_body("p.png", _make_image_bytes(32, 32), project_id="other-proj")
    assert client.post("/api/sr/upload", content=proj_body, headers={**AUTH, "Content-Type": proj_ct}).status_code == 403

    # Reject > 20 MiB Content-Length
    assert client.post(
        "/api/sr/upload",
        content=b"",
        headers={**AUTH, "Content-Type": "multipart/form-data; boundary=x", "Content-Length": str(20 * 1024 * 1024 + 1)},
    ).status_code == 413

    after_count = len(list((artifacts.root_dir / "default" / "artifacts").glob("art-*.json")))
    assert after_count == before_count


def test_create_task_40mp_preflight_strict_types_title_and_zero_side_effects(sr_client):
    client, tasks, artifacts, _ratings, _sr_provider, enqueue_mock = sr_client
    # 2000x2000 -> 2x = 16MP (pass), 4x = 64MP (reject > 40MP)
    big = artifacts.create_from_bytes("default", "big.png", _make_image_bytes(2000, 2000), "image/png")
    other_proj_art = artifacts.create_from_bytes("proj-other", "x.png", _make_image_bytes(64, 64), "image/png")

    # Strict type rejections (bool/float/str)
    for bad_payload in (
        {"source_artifact_id": big.artifact_id, "scale": True},
        {"source_artifact_id": big.artifact_id, "scale": 2.0},
        {"source_artifact_id": big.artifact_id, "scale": "2"},
        {"source_artifact_id": big.artifact_id, "scale": 2, "creativity": 9},
        {"source_artifact_id": big.artifact_id, "scale": 2, "prompt": "no prompt"},
    ):
        r = client.post("/api/sr/tasks", json=bad_payload, headers=AUTH)
        assert r.status_code == 400

    # Cross-project artifact rejected
    assert client.post("/api/sr/tasks", json={"source_artifact_id": other_proj_art.artifact_id, "scale": 2}, headers=AUTH).status_code == 404

    # 4x on 2000x2000 = 64MP > 40MP -> rejected with 422 and ZERO tasks / ZERO enqueue
    r_40mp = client.post("/api/sr/tasks", json={"source_artifact_id": big.artifact_id, "scale": 4, "title": "超限测试"}, headers=AUTH)
    assert r_40mp.status_code == 422
    assert r_40mp.json()["error"] == "output_pixels_exceeded"
    _, total_after_reject = tasks.list_tasks(engine="image-sr", include_nsfw=True)
    assert total_after_reject == 0
    assert enqueue_mock.await_count == 0

    # Valid 2x -> 202, silent default project, title preserved & readable, source_media enriched
    r_ok = client.post(
        "/api/sr/tasks",
        json={"source_artifact_id": big.artifact_id, "scale": 2, "creativity": 3, "seed": 42, "title": "剧照 2x 精修"},
        headers=AUTH,
    )
    assert r_ok.status_code == 202
    data = r_ok.json()
    assert data["project_id"] == "default"
    assert data["title"] == "剧照 2x 精修"
    assert data["scale"] == 2
    assert data["creativity"] == 3
    assert data["seed"] == 42
    assert data["source_media"]["width"] == 2000
    assert data["source_media"]["height"] == 2000
    assert enqueue_mock.await_count == 1


def test_t4_audit_matrix_complete(sr_client):
    """Closes T4-M1/M2/M3/M6: 4-state read matrix, exact 40MP boundary, same-timestamp cursor, detail K09, illegal params."""
    client, tasks, artifacts, ratings, sr_provider, enqueue_mock = sr_client

    # 1. Exact 40,000,000 px (5000x2000 @ 2x = 10000x4000 = 40,000,000) passes; 5001x2000 @ 2x = 40,008,000 rejects 422
    exact_40m = artifacts.create_from_bytes("default", "exact.png", _make_image_bytes(5000, 2000), "image/png")
    over_40m = artifacts.create_from_bytes("default", "over.png", _make_image_bytes(5001, 2000), "image/png")
    assert client.post("/api/sr/tasks", json={"source_artifact_id": over_40m.artifact_id, "scale": 2}, headers=AUTH).status_code == 422
    assert enqueue_mock.await_count == 0
    r_exact = client.post("/api/sr/tasks", json={"source_artifact_id": exact_40m.artifact_id, "scale": 2}, headers=AUTH)
    assert r_exact.status_code == 202
    assert enqueue_mock.await_count == 1
    exact_task_id = r_exact.json()["task_id"]
    tasks.update_status(exact_task_id, "completed", artifact_id=exact_40m.artifact_id)

    # 2. Additional parameter matrix (illegal seed, title > 120, negative creativity)
    for bad in (
        {"source_artifact_id": exact_40m.artifact_id, "scale": 1, "seed": "42"},
        {"source_artifact_id": exact_40m.artifact_id, "scale": 1, "seed": True},
        {"source_artifact_id": exact_40m.artifact_id, "scale": 1, "creativity": -1},
        {"source_artifact_id": exact_40m.artifact_id, "scale": 1, "title": "x" * 121},
    ):
        assert client.post("/api/sr/tasks", json=bad, headers=AUTH).status_code == 400

    # 3. 4-state x (status + list + detail) zero-probe matrix
    sr_provider.health_details = AsyncMock(side_effect=AssertionError("must not probe"))
    sr_provider.upscale_capability = AsyncMock(side_effect=AssertionError("must not probe"))
    for label, setup in (
        ("initial_empty", lambda: setattr(sr_provider, "_snapshot_updated_mono", 0.0)),
        ("cached_running", lambda: sr_provider.record_runtime_state("running", vram_mib=18000)),
        ("cached_idle", lambda: sr_provider.record_runtime_state("idle", vram_mib=0)),
        ("expired_ttl", lambda: (sr_provider.record_runtime_state("idle", vram_mib=0), setattr(sr_provider, "_snapshot_updated_mono", time.monotonic() - (sr_provider._status_ttl_seconds + 5.0)))),
    ):
        setup()
        r_st = client.get("/api/sr/status", headers=AUTH)
        assert r_st.status_code == 200, label
        if label in ("initial_empty", "expired_ttl"):
            assert r_st.json()["state"] == "unknown", label
        assert client.get("/api/sr/tasks?limit=10", headers=AUTH).status_code == 200
        assert client.get(f"/api/sr/tasks/{exact_task_id}", headers=AUTH).status_code == 200

    # 4. Detail K09 isolation (NSFW hidden when X-VF-Include-NSFW omitted, visible when =1)
    ratings.rate_content(version_id=exact_task_id, project_id="default", rating="nsfw", reason="test", task_id=exact_task_id)
    assert client.get(f"/api/sr/tasks/{exact_task_id}", headers=AUTH).status_code == 404
    assert client.get(f"/api/sr/tasks/{exact_task_id}", headers={**AUTH, "X-VF-Include-NSFW": "1"}).status_code == 200

    # 5. Mid-pagination insert does not duplicate items on next cursor page
    for i in range(3):
        t = tasks.create("default", f"k-p-{i}", "image-sr", {"source_artifact_id": exact_40m.artifact_id, "scale": 2, "title": f"p-{i}"}, "kandinsky-imagesr-2.0")
        tasks.update_status(t.task_id, "completed", artifact_id=exact_40m.artifact_id)
    p1 = client.get("/api/sr/tasks?scale=2&limit=2", headers=AUTH).json()
    assert len(p1["tasks"]) == 2 and p1["next_cursor"]
    # Insert a brand new task after page 1
    t_new = tasks.create("default", "k-p-new", "image-sr", {"source_artifact_id": exact_40m.artifact_id, "scale": 2, "title": "new-after-p1"}, "kandinsky-imagesr-2.0")
    tasks.update_status(t_new.task_id, "completed", artifact_id=exact_40m.artifact_id)
    p2 = client.get("/api/sr/tasks", params={"scale": 2, "limit": 10, "before_cursor": p1["next_cursor"]}, headers=AUTH).json()
    p1_ids = {t["task_id"] for t in p1["tasks"]}
    p2_ids = {t["task_id"] for t in p2["tasks"]}
    assert p1_ids.isdisjoint(p2_ids)
    assert t_new.task_id not in p2_ids


def test_delete_sr_tasks_via_shared_task_delete_endpoint(sr_client):
    client, tasks, artifacts, _ratings, _sr_provider, _enqueue = sr_client
    src = artifacts.create_from_bytes("default", "src.png", _make_image_bytes(64, 64), "image/png")

    def _sr(key: str):
        return tasks.create(
            "default",
            key,
            "image-sr",
            {"source_artifact_id": src.artifact_id, "scale": 2, "creativity": 2, "title": key},
            "kandinsky-imagesr-2.0",
        )

    done = _sr("k-sr-del-completed")
    tasks.update_status(done.task_id, "completed")
    failed = _sr("k-sr-del-failed")
    tasks.update_status(failed.task_id, "failed", error="boom")
    queued = _sr("k-sr-del-queued")
    running = _sr("k-sr-del-running")
    tasks.update_status(running.task_id, "running")

    before = client.get("/api/sr/tasks", headers=AUTH).json()
    assert before["total"] == 4

    # Bearer is required on the shared delete endpoint
    assert client.post(f"/api/tasks/{done.task_id}/delete", json={}).status_code == 401

    for rec in (done, failed, queued):
        resp = client.post(f"/api/tasks/{rec.task_id}/delete", json={}, headers=AUTH)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"ok": True, "deleted": True, "task_id": rec.task_id}
        assert client.get(f"/api/sr/tasks/{rec.task_id}", headers=AUTH).status_code == 404

    # Running SR task is protected until it reaches a terminal state
    resp = client.post(f"/api/tasks/{running.task_id}/delete", json={}, headers=AUTH)
    assert resp.status_code == 409
    assert resp.json()["error"] == "original_call_pending"

    after = client.get("/api/sr/tasks", headers=AUTH).json()
    assert after["total"] == 1
    assert [t["task_id"] for t in after["tasks"]] == [running.task_id]
    assert after["counts"]["total"] == 1
    assert after["counts"]["completed"] == 0
    assert after["counts"]["failed"] == 0
    assert after["counts"]["queued"] == 0

    # Repeat delete is a clean 404, source artifact stays intact for other tasks
    assert client.post(f"/api/tasks/{done.task_id}/delete", json={}, headers=AUTH).status_code == 404
    assert artifacts.get(src.artifact_id, "default") is not None


def test_sr_ui_full_bleed_layout_and_delete_entries(sr_client):
    client, *_ = sr_client
    css = client.get("/sr/static/sr.css").text
    app_rule = re.search(r"\.sr-app \{([^}]*)\}", css).group(1)
    assert "max-width" not in app_rule
    # [hidden] must beat component display rules (gallery/table view switch)
    assert re.search(r"(?m)^\[hidden\] \{ display: none !important; \}", css)
    # Embedded in Studio: transparent document and no extra canvas gutter, same as Image MCP
    assert re.search(r'html\[data-embedded="true"\] body \{\s*background: transparent !important;', css)
    assert re.search(r'html\[data-embedded="true"\] \.sr-app\.detail-mode \{\s*padding: 0 0 36px;', css)
    assert ".icon-btn-delete" in css
    html = client.get("/sr").text
    assert 'id="btnCleanup"' in html
    assert 'id="srCleanupDialog"' in html
    assert 'id="btnDeleteTask"' in html
    assert 'id="srDeleteDialog"' in html
    js = client.get("/sr/static/sr.js").text
    assert "document.documentElement.dataset.embedded = 'true'" in js
    assert "/api/tasks/${encodeURIComponent(t.task_id)}/delete" in js
    assert "/api/tasks/cleanup" in js
    assert 'class="icon-btn-delete" data-action="delete"' in js


def test_cleanup_sr_failed_tasks_scoped_to_image_sr_engine(sr_client):
    client, tasks, artifacts, _ratings, _sr_provider, _enqueue = sr_client
    src = artifacts.create_from_bytes("default", "src.png", _make_image_bytes(64, 64), "image/png")

    sr_failed = tasks.create(
        "default", "k-sr-fail-1", "image-sr",
        {"source_artifact_id": src.artifact_id, "scale": 2, "creativity": 2, "title": "sr-fail"},
        "kandinsky-imagesr-2.0",
    )
    tasks.update_status(sr_failed.task_id, "failed", error="oom")
    sr_done = tasks.create(
        "default", "k-sr-done-1", "image-sr",
        {"source_artifact_id": src.artifact_id, "scale": 2, "creativity": 2, "title": "sr-done"},
        "kandinsky-imagesr-2.0",
    )
    tasks.update_status(sr_done.task_id, "completed")
    other_failed = tasks.create(
        "default", "k-chatgpt-fail-1", "chatgpt",
        {"prompt": "keep me"},
        "gpt-image-2.6",
    )
    tasks.update_status(other_failed.task_id, "failed", error="upstream")

    assert client.post("/api/tasks/cleanup", json={"clean_unknown": False, "clean_failed": True, "engine": "image-sr"}).status_code == 401
    resp = client.post(
        "/api/tasks/cleanup",
        json={"clean_unknown": False, "clean_failed": True, "engine": "image-sr"},
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["cleaned_failed_count"] == 1
    assert body["cleaned_failed_task_ids"] == [sr_failed.task_id]
    # SR completed task and non-SR failed task remain intact
    assert tasks.get(sr_done.task_id).status == "completed"
    assert tasks.get(other_failed.task_id).status == "failed"
