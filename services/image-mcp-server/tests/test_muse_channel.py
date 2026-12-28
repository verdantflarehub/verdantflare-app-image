"""Unpriced personal Muse must never fall through to another provider."""
import asyncio
import json
from unittest.mock import Mock, patch

import pytest

from src import muse, server


def call(name, args):
    return asyncio.run(server.mcp.call_tool(name, args))


@pytest.mark.parametrize("selector", [
    {"engine": "muse"},
    {"model": "muse-image-2"},
    {"engine": "muse", "model": "muse-image-2"},
    {"model": "Muse Image 2"},
])
def test_unpriced_and_closed(selector):
    args = dict(project_id="project", prompt="private text", **selector)
    target = "image.create"
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server, "_channel_for_engine") as provider,
          patch.object(server, "_submit_task") as submit):
        quote = call("image.budget", {"tool": target, "arguments": args}).structured_content
        assert quote["basis"]["engine"] == "muse"
        assert quote["status"] == "unknown" and quote["points"] is None
        assert quote["items"] == [dict(source="muse", amount=None, unit=None)]
        assert "private text" not in json.dumps(quote)
        for tool in ("image.create", "image.generate", "image.edit", "image.inpaint", "image.create_set"):
            request = dict(args)
            if tool == "image.create_set":
                request["prompts"] = [request.pop("prompt")]
            reply = call(tool, request)
            assert reply.is_error and reply.structured_content == muse.unavailable()
        assert not provider.mock_calls
        submit.assert_not_called()


def test_no_quote_on_denied_project_or_legacy_limit():
    args = dict(project_id="p", prompt="p", engine="muse")
    with patch.object(server, "authorize", side_effect=ValueError("denied")):
        def code(a):
            return call("image.budget", {"tool": "image.create", "arguments": a}).structured_content["error"]["code"]
        assert code(args) == "project_access_denied"
        assert code(dict(args, budget_limit=0)) == "unsupported_parameter"


def test_order_adapter_rejects_wrong_domain_and_route():
    orders = Mock(media="video")
    args = dict(task="t", key="k", account="a", operation="generate",
                model="muse-image-2", parameters={"engine": "muse", "model": "muse-image-2"})
    with pytest.raises(ValueError, match="wrong_domain"):
        muse.submit_intent(orders, **args)
    orders.media = "image"
    args["parameters"]["engine"] = "apimart"
    with pytest.raises(ValueError, match="wrong_channel"):
        muse.submit_intent(orders, **args)
    args["parameters"]["engine"] = "muse"
    with pytest.raises(ValueError, match="unsupported_parameter"):
        muse.submit_intent(orders, **dict(args, parameters=dict(args["parameters"], approved=True)))
    args["model"] = args["parameters"]["model"] = "muse-video-2"
    with pytest.raises(ValueError, match="wrong_model"):
        muse.submit_intent(orders, **args)
    orders.submit.assert_not_called()

def test_queue_rejects_muse_even_outside_mcp():
    with pytest.raises(ValueError, match="channel_unavailable"):
        server.queue_manager.prepare("codex", "p", {"model": "muse-image-2"})


@pytest.mark.parametrize("operation", ["generate", "edit"])
@pytest.mark.parametrize("field", [
    "budget_limit", "budget_unit", "price_ceiling", "budget_per_call", "total_budget",
    "points", "platform_points", "budget", "approval", "approved", "approval_id",
    "quote_id", "budget_approved",
])
def test_no_pricing_controls_reach_private_orders(field, operation):
    orders = Mock(media="image")
    model = "muse-image-2"
    parameters = {"engine": "muse", "model": model, field: None}
    with pytest.raises(ValueError, match="unsupported_parameter"):
        muse.submit_intent(orders, task="t", key="k", account="a", model=model,
                           operation=operation, parameters=parameters)
    orders.submit.assert_not_called()


@pytest.mark.parametrize("phase", ["muse_acceptance_unknown", "muse_collection_failed", "muse_running"])
def test_muse_wait_attention(tmp_path, phase):
    from src.tasks import TaskStore
    owner = dict(organization_id="org", user_id="owner")
    store = TaskStore(tmp_path / "image.db")
    params = dict(engine="muse", model="muse-image-2", prompt="secret", channel_authority=owner)
    rec = store.create("project", "key", "muse", params, params["model"])
    store.update_status(rec.task_id, "running", phase=phase)
    with (patch.object(server, "tasks", store), patch.object(server, "_is_task_nsfw", return_value=False),
          patch.object(server, "authorize", return_value=owner) as auth,
          patch.object(server, "queue_manager") as queue):
        args = dict(task_id=rec.task_id, timeout_seconds=0)
        reply = call("image.wait", args)
        assert not reply.is_error
        assert reply.structured_content["phase"] == phase
        payload = asyncio.run(server._wait_for_task(**args))
        assert payload["timed_out"] is (phase == "muse_running")
        auth.side_effect = [owner, dict(owner, user_id="other")]
        assert call("image.wait", args).is_error
        assert not queue.mock_calls


def test_local_muse_history_is_owner_only_and_read_only(tmp_path):
    from src.tasks import TaskStore
    owner = dict(organization_id="org", user_id="owner")
    store = TaskStore(tmp_path / "image.db")
    params = dict(engine="muse", model="muse-image-2", prompt="secret", channel_authority=owner)
    rec = store.create("project", "key", "muse", params, params["model"])
    with (patch.object(server, "tasks", store), patch.object(server, "_is_task_nsfw", return_value=False) as hidden,
          patch.object(server, "authorize", return_value=owner) as auth,
          patch.object(server, "queue_manager") as queue):
        by_id = dict(task_id=rec.task_id)
        by_key = dict(project_id="project", idempotency_key="key")
        for selector in (by_id, by_key):
            reply = call("image.status", selector)
            assert not reply.is_error and reply.structured_content["task_id"] == rec.task_id
            assert "secret" not in json.dumps(reply.structured_content)
        for tool in ("image.cancel", "image.result"):
            reply = call(tool, by_id)
            assert reply.is_error and reply.structured_content["error"]["code"] == "channel_unavailable"
            assert reply.structured_content["error"]["retryable"] is False
        assert store.get(rec.task_id).status == "queued"
        for actor in (dict(owner, user_id="other"), dict(owner, organization_id="other"), {}):
            auth.return_value = actor
            for selector in (by_id, by_key):
                assert call("image.status", selector).is_error
            with pytest.raises(server.TaskNotFound):
                server.image_cancel(rec.task_id)
            with pytest.raises(server.TaskNotFound):
                server.image_result(rec.task_id)
        auth.return_value = owner
        hidden.return_value = True
        assert call("image.status", by_id).is_error
        assert not queue.mock_calls


def test_muse_never_enters_generic_workers():
    from src.queue import TaskQueueManager
    queue = Mock()
    with pytest.raises(ValueError, match="channel_unavailable"):
        asyncio.run(TaskQueueManager.enqueue(queue, "task", "project", "muse", "generate", {}))
    TaskQueueManager._recover_channel_unknown(queue, Mock(engine="muse"))
    assert not queue.mock_calls


def test_restart_only_requeues_other_channels(tmp_path):
    from unittest.mock import AsyncMock
    from src.artifacts import ArtifactStore
    from src.tasks import TaskStore
    from src.queue import TaskQueueManager

    store = TaskStore(tmp_path / "tasks.db")
    personal = store.create("project", "original", "muse", {"model": "muse-image-2"})
    ordinary = store.create("project", "another", "gemini", {"prompt": "test"})
    manager = TaskQueueManager(store, ArtifactStore(tmp_path / "artifacts"), Mock(), Mock())

    async def restart():
        with patch.object(manager, "enqueue", new_callable=AsyncMock) as enqueue:
            try:
                await manager.start()
                enqueue.assert_awaited_once()
                assert enqueue.await_args.args[0] == ordinary.task_id
            finally:
                await manager.stop()

    asyncio.run(restart())
    assert store.get(personal.task_id).status == "queued"


def test_muse_key_cannot_be_reused_by_other_engines(tmp_path):
    from src.tasks import TaskConflict, TaskStore

    path = tmp_path / "tasks.db"
    params = {"model": "muse-image-2"}
    original = TaskStore(path).create("project", "original", "muse", params)
    reopened = TaskStore(path)
    for engine in ("gemini", "codex"):
        with pytest.raises(TaskConflict, match="idempotency_conflict"):
            reopened.create("project", "original", engine, {"prompt": "changed"})
    assert reopened.create("project", "original", "muse", params).task_id == original.task_id
    assert reopened.create("other", "original", "gemini", {"prompt": "ok"}).task_id != original.task_id


def test_muse_fixed_result_rejects_modified_index(tmp_path):
    from src.tasks import TaskStore

    owner = dict(user_id="user", organization_id="org")
    store = TaskStore(tmp_path / "image.db")
    task = store.create("project", "key", "muse", dict(channel_authority=owner, engine="muse"))
    outputs = [dict(content_ref=dict(version_id=str(i)), sha256=str(i)*64, write_id=str(i),
                    upload_id=str(i), info=dict(width=16, height=9, mime="image/png", size=64, output_count=2,
                                              orientation=1, aspect_ratio="16:9"))
               for i in range(2)]
    store.sync_muse_history(task.task_id, lambda _: ("completed", "muse_registered", outputs))
    with store.short_transaction() as db:
        db.execute("UPDATE task_outputs SET artifact_id='vfa1_unrelated' WHERE output_index=1")
    ratings = Mock()
    ratings.is_nsfw.return_value = False
    with (patch.object(server, "tasks", store), patch.object(server, "authorize", return_value=owner),
          patch.object(server, "_active_ratings", return_value=ratings),
          patch("src.order_media.verify_original") as resolve):
        with pytest.raises(server.TaskNotFound):
            server.image_result(task.task_id, output_index=1)
        resolve.assert_not_called()


def test_muse_image_display_after_restart(tmp_path):
    from src.tasks import TaskStore

    owner = dict(user_id="user", organization_id="org")
    store = TaskStore(tmp_path / "image.db")
    task = store.create("project", "key", "muse", dict(channel_authority=owner, engine="muse"))
    from src.providers.comfyui import new_uuid7
    outputs = [dict(content_ref=dict(version_id=new_uuid7()), sha256=str(idx)*64, write_id=str(idx),
                    upload_id=str(idx), info=dict(width=16, height=9, mime="image/jpeg", size=64,
                    orientation=orientation, aspect_ratio=ratio, output_count=2))
               for idx, (orientation, ratio) in enumerate([(1, "16:9"), (6, "9:16")])]
    store.sync_muse_history(task.task_id, lambda _: ("completed", "muse_registered", outputs))
    store = TaskStore(tmp_path / "image.db")
    ratings = Mock()
    ratings.is_nsfw.return_value = False
    with (patch.object(server, "tasks", store), patch.object(server, "authorize", return_value=owner),
          patch.object(server, "_active_ratings", return_value=ratings),
          patch("src.order_media.verify_original", side_effect=lambda *a: a[-1]["content_ref"])):
        result = call("image.result", dict(task_id=task.task_id)).structured_content
        assert result["aspect_ratio"] == "16:9"
        assert [item["orientation"] for item in result["outputs"]] == [1, 6]
        single = call("image.result", dict(task_id=task.task_id, original=True, output_index=1)).structured_content
        assert single["aspect_ratio"] == "9:16" and single["orientation"] == 6
        assert (single["width"], single["height"]) == (16, 9)
        assert single["outputs"] == result["outputs"][1:]
        ratings.is_nsfw.side_effect = lambda key, **kw: key == single["artifact_id"]
        filtered = call("image.result", dict(task_id=task.task_id)).structured_content
        assert filtered["outputs"] == result["outputs"][:1]
        assert "9:16" not in json.dumps(filtered)
        ratings.is_nsfw.side_effect = None
        with store.short_transaction() as db:
            db.execute("UPDATE task_outputs SET width=32, height=18 WHERE output_index=1")
        with pytest.raises(server.TaskNotFound):
            server.image_result(task.task_id, output_index=1)
        assert server.image_result(task.task_id, output_index=0).structured_content["orientation"] == 1
        with store.short_transaction() as db:
            db.execute("UPDATE task_outputs SET width=16, height=9 WHERE output_index=1")
            db.execute("DELETE FROM muse_image_specs WHERE output_index=1")
        with pytest.raises(server.TaskNotFound):
            server.image_result(task.task_id)
        # A pre-upgrade task has no measurements at any index.
        with store.short_transaction() as db:
            db.execute("DELETE FROM muse_image_specs")
        legacy = server.image_result(task.task_id).structured_content
        assert legacy["received_count"] == 2 and "orientation" not in legacy
        assert all("aspect_ratio" not in item for item in legacy["outputs"])


def test_public_specs_require_fixed_receipt_and_consistent_dimensions():
    from src.media_input import public_result
    from src.providers.comfyui import new_uuid7

    fields = dict(width=40, height=30, orientation=5, aspect_ratio="3:4", exif="private")
    receipt = dict(artifact_id="vfa1_" + new_uuid7())
    assert "aspect_ratio" not in public_result(fields)
    for change in [dict(orientation=True), dict(aspect_ratio="4:3"), dict(width="40")]:
        public = public_result({**fields, **change, "station_receipt": receipt})
        assert {"orientation", "aspect_ratio", "exif"}.isdisjoint(public)


def test_muse_image_registration_is_atomic(tmp_path):
    from src.tasks import TaskStore

    store = TaskStore(tmp_path / "image.db")
    task = store.create("project", "key", "muse", dict(
        channel_authority=dict(user_id="user", organization_id="org"), engine="muse"))
    outputs = [dict(content_ref=dict(version_id=str(idx)), sha256=str(idx)*64, write_id=str(idx),
                    upload_id=str(idx), info=dict(width=40, height=30, mime="image/jpeg", size=64,
                    orientation=orientation, aspect_ratio="4:3", output_count=2))
               for idx, orientation in enumerate((1, 8))]
    with pytest.raises(ValueError, match="invalid_image_specs"):
        store.sync_muse_history(task.task_id, lambda _: ("completed", "muse_registered", outputs))
    assert store.muse_output_count(task.task_id) == 0
    assert store.muse_image_specs(task.task_id) == {}
    assert store.list_task_outputs(task.task_id) == []
    assert store.get(task.task_id).status == task.status
    outputs[1]["info"]["aspect_ratio"] = "3:4"
    store.sync_muse_history(task.task_id, lambda _: ("completed", "muse_registered", outputs))
    assert store.muse_output_count(task.task_id) == 2


@pytest.mark.parametrize("orientation", range(1, 9))
def test_muse_exif_axes(orientation):
    ratio = "3:2" if orientation <= 4 else "2:3"
    metadata = dict(width=120, height=80, orientation=orientation, aspect_ratio=ratio, private="metadata")
    assert muse.display_specs(metadata) == dict(orientation=orientation, aspect_ratio=ratio)
    for bad in (dict(width=True), dict(height=0), dict(orientation=False), dict(orientation=9),
                dict(aspect_ratio="1:1")):
        with pytest.raises(ValueError, match="invalid_image_specs"):
            muse.display_specs({**metadata, **bad})


def test_capabilities_notice_is_not_an_engine():
    caps = {"engines": [{"engine": "codex"}], "default_engine": "codex"}
    with patch.object(server.queue_manager, "capabilities", return_value=caps):
        body = call("image.capabilities", {}).structured_content
    assert body["catalog_notices"] == [dict(channel_id="muse", media="image", state="website_only")]
    assert "catalog_notices" not in caps and body["engines"] == caps["engines"]
    assert body["default_engine"] == "codex"

def test_http_capabilities_respects_visibility_and_registration():
    request = Mock()
    with patch("src.dashboard.check_auth", return_value=False), patch.object(server.queue_manager, "capabilities") as read:
        assert asyncio.run(server.api_capabilities(request)).status_code == 401
        read.assert_not_called()
    for caps, visible in [
        ({"engines": []}, True),
        ({"engines": [], "catalog_notices": []}, False),
        ({"engines": [{"engine": "muse", "supported_models": []}]}, True),
        ({"engines": [{"engine": "muse", "model_catalog": [{"model_id": "photo"}]}]}, False),
        ({"engines": [{"engine": "apimart", "model": "muse-image-2"}]}, True),
    ]:
        with patch("src.dashboard.check_auth", return_value=True), patch.object(
                server.queue_manager, "capabilities", return_value=caps):
            response = asyncio.run(server.api_capabilities(request))
        assert response.status_code == 200
        assert bool(json.loads(response.body)["catalog_notices"]) is visible

def test_catalog_invalid_snapshot_and_stale_notice():
    assert muse.catalog_notices(None) == []
    assert muse.catalog_notices({"engines": 42}) == []
    other = {"channel_id": "other", "media": "image"}
    notices = [other, {"channel_id": "muse", "media": "image", "state": "website_only"}]
    caps = {"catalog_notices": notices, "engines": [{"engine": "Muse", "model": "photo"}]}
    assert muse.catalog_notices(caps) == [other]
    assert len(notices) == 2


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("endpoint", ["mcp", "dashboard"])
def test_muse_history_scope_before_pagination(tmp_path, monkeypatch, reverse, endpoint):
    from types import SimpleNamespace
    from src import dashboard
    from src.tasks import TaskStore

    path = tmp_path / "image.db"
    store = TaskStore(path)
    owner = dict(organization_id="org", user_id="owner")
    actors = [dict(owner, user_id="peer"), owner, {}, dict(owner, organization_id="other"), owner]
    if reverse:
        actors.reverse()
    mine = []
    for n, actor in enumerate(actors):
        rec = store.create("project", str(n), "muse", dict(channel_authority=actor, prompt="private"))
        if actor == owner:
            mine.insert(0, rec.task_id)
        else:
            other = rec
    store = TaskStore(path)
    monkeypatch.setenv("IMAGE_PROJECT_SERVICE_URL", "https://offline.invalid")
    monkeypatch.setenv("IMAGE_PROJECT_SERVICE_TOKEN", "test-only")
    context = server.CALLER.set(owner)
    try:
        if endpoint == "mcp":
            with (patch.object(server, "tasks", store), patch.object(server, "authorize", return_value=owner),
                  patch.object(server, "_is_task_nsfw", return_value=False)):
                for offset in (0, 1):
                    reply = call("image.list", dict(project_id="project", limit=1, offset=offset))
                    result = reply.structured_content
                    assert result["total"] == 2
                    assert [r["task_id"] for r in result["tasks"]] == mine[offset:offset+1]
        else:
            state = SimpleNamespace(tasks=store, authority_client=Mock())
            request = SimpleNamespace(app=SimpleNamespace(state=state), headers={}, path_params={"task_id": other.task_id})
            with (patch.object(dashboard, "authorize", return_value=owner), patch.object(dashboard, "check_auth", return_value=True)):
                scope = dashboard._history_scope(request)
                records, count = store.list_tasks(limit=1, **scope)
                assert count == 2 and [r.task_id for r in records] == mine[:1]
                second, count = store.list_tasks(limit=1, offset=1, **scope)
                assert count == 2 and [r.task_id for r in second] == mine[1:]
                assert asyncio.run(dashboard.api_get_task(request)).status_code in (403, 404)
    finally:
        server.CALLER.reset(context)


def test_muse_original_key_survives_cleanup_and_restart(tmp_path):
    from src.tasks import TaskStore, TaskConflict
    path = tmp_path / "image.db"
    store = TaskStore(path)
    rec = store.create("project", "key", "muse", {"prompt": "test"})
    store.update_status(rec.task_id, "running")
    store = TaskStore(path)
    store.recover_hanging_tasks()
    assert store.get(rec.task_id).phase is None
    for status in ("running", "failed", "completed"):
        store.update_status(rec.task_id, status)
        with pytest.raises(TaskConflict, match="generation_order_retained"):
            store.delete_task(rec.task_id, confirmed_terminal=True)
        assert store.get(rec.task_id).status == status
        assert store.list_tasks(cleanup_only=True)[1] == 0


def test_muse_dashboard_requires_verified_bearer_and_project(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from src import dashboard
    from src.artifacts import ArtifactStore
    from src.tasks import TaskStore

    monkeypatch.setenv("IMAGE_MCP_BEARER_TOKEN", "dashboard-test")
    monkeypatch.setenv("IMAGE_PROJECT_SERVICE_URL", "https://offline.invalid")
    monkeypatch.setenv("IMAGE_PROJECT_SERVICE_TOKEN", "project-test")
    owner = dict(organization_id="org", user_id="owner")
    headers = {"X-Organization-Id": "org", "X-User-Id": "owner"}
    verified = dict(headers, Authorization="Bearer dashboard-test")
    app = Starlette(routes=[
        Route("/api/tasks", dashboard.api_list_tasks),
        Route("/api/stats", dashboard.api_task_stats),
        Route("/api/tasks/{task_id}", dashboard.api_get_task),
        Route("/api/tasks/{task_id}", dashboard.api_delete_task, methods=["DELETE"]),
    ])
    app.add_middleware(server.BearerAuthMiddleware)
    store = app.state.tasks = TaskStore(tmp_path / "images.db")
    app.state.authority_client = Mock()
    app.state.artifacts = ArtifactStore(tmp_path / "artifacts")
    app.state.queue_manager = Mock()
    app.state.queue_manager.capabilities.return_value = {}
    rec = store.create("project", "key", "muse", dict(prompt="private lake", channel_authority=owner))
    path = "/api/tasks/" + rec.task_id
    with TestClient(app) as client, patch.object(dashboard, "authorize", side_effect=lambda _, p, actor, **kw: actor):
        assert client.get(path, headers=verified).status_code == 200
        assert client.get("/api/tasks", headers=verified).json()["total"] == 1
        assert client.get("/api/stats", headers=verified).json()["total"] == 1
        assert client.delete(path, headers=verified).status_code == 409
        for caller in (headers, {**verified, "X-User-Id": "peer"}):
            assert client.get(path + "?token=dashboard-test", headers=caller).status_code == 403
            assert client.delete(path + "?token=dashboard-test", headers=caller).status_code == 403
            reply = client.get("/api/tasks?token=dashboard-test&q=private", headers=caller)
            assert reply.json()["total"] == 0 and "private lake" not in reply.text
        monkeypatch.delenv("IMAGE_PROJECT_SERVICE_URL")
        monkeypatch.delenv("IMAGE_PROJECT_SERVICE_TOKEN")
        assert client.get("/api/tasks", headers=verified).json()["total"] == 0
        assert client.get("/api/stats?token=dashboard-test").json()["total"] == 0
        assert client.get(path, headers=verified).status_code == 403
        assert store.get(rec.task_id).status == "queued"
