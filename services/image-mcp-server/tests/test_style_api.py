import asyncio
import subprocess
import sys
import uuid

import pytest
from starlette.testclient import TestClient

from src import server
from src.channel_authority import CALLER
from src.style_api import ImageServer, StyleAPI
from src.tasks import TaskStore


@pytest.fixture
def api(tmp_path, monkeypatch):
    for name in ("UI", "WRITE", "MCP"):
        monkeypatch.setenv("IMAGE_STYLES_" + name, "1")
    tasks = TaskStore(tmp_path / "tasks.db")
    service = StyleAPI(tasks, None, None)
    mcp = ImageServer("test")
    schemas = []
    service.register(mcp, schemas)
    assert {t.name for t in asyncio.run(mcp.list_tools())} == {s["name"] for s in schemas}
    monkeypatch.setattr(server, "expected_dashboard_tokens", lambda: ["test-internal"])
    for attr in ("tasks", "library", "ui", "write"):
        monkeypatch.setattr(server.style_api, attr, getattr(service, attr))
    return service, mcp, TestClient(server.app, headers={
        "Authorization":"Bearer test-internal", "X-User-Id":"alice", "X-Organization-Id":"org"})


def invoke(mcp, name, **args):
    token = CALLER.set({"organization_id": "org", "user_id": "alice"})
    try:
        return asyncio.run(mcp.call_tool("image.style_" + name, args))
    finally:
        CALLER.reset(token)


def test_round_trip(api):
    service, mcp, web = api
    item = dict(kind="profile", name="东方仙侠", code="729ga9i", starred=True)
    result = invoke(mcp, "create", operation_id="add", item=item)
    assert not result.is_error, result
    key = result.structured_content["id"]
    rows = web.post("/internal/styles/list", json={}).json()["items"]
    assert len(rows) == 1 and rows[0]["id"] == key
    update = dict(operation_id="rename", id=key, expected_version=1, patch={"name":"云海"})
    assert web.post("/internal/styles/update", json=update).json()["version"] == 2
    conflict = invoke(mcp, "update", **dict(update, operation_id="old"))
    assert conflict.is_error and conflict.structured_content["current_version"] == 2
    assert invoke(mcp, "get", id=key).structured_content["name"] == "云海"
    assert invoke(mcp, "list", q="729ga9i").structured_content["items"][0]["starred"]
    assert web.post("/internal/styles/get", json={"id":key}, headers={"X-User-Id":"bob"}).status_code == 404


def test_entry_auth_and_drain(api):
    service, mcp, web = api
    assert web.post("/internal/styles/list?token=test-internal", json={}).status_code == 401
    assert web.post("/internal/styles/list", json={}, headers={"Authorization":""}).status_code == 401
    assert web.post("/internal/styles/list", json={"user_id":"alice"}).status_code == 400
    assert asyncio.run(mcp.call_tool("image.style_list", {})).is_error
    operation = str(uuid.uuid4())
    service.tasks.upgrade_admission(operation)
    request = dict(operation_id="a", item=dict(kind="profile", name="山", code="abc"))
    assert web.post("/internal/styles/create", json=request).status_code == 503
    service.tasks.upgrade_admission(operation, release=True)
    assert web.post("/internal/styles/create", json=request).status_code == 200


def test_exclusive_owner(tmp_path):
    path = tmp_path / "tasks.db"
    cmd = [sys.executable, "-c", """
import sys
from pathlib import Path
from src.tasks import TaskStore
store = TaskStore(Path(sys.argv[1]))
try:
    with store.execution_owner():
        pass
except (BlockingIOError, PermissionError):
    sys.exit(42)
""", str(path)]
    with TaskStore(path).execution_owner():
        assert subprocess.run(cmd).returncode == 42
    assert subprocess.run(cmd).returncode == 0


def test_spoof(api):
    _, mcp, _ = api
    assert invoke(mcp, "list", user_id="other").is_error


def test_cover_lifecycle(api, tmp_path, monkeypatch):
    from src.artifacts import ArtifactStore
    service, mcp, web = api
    store = ArtifactStore(tmp_path / "assets")
    service.artifacts = store
    monkeypatch.setattr(server.style_api, "artifacts", store)
    from src.providers.comfyui import new_uuid7
    fixed = "vfa1_" + new_uuid7()

    def check(client, project, caller, require_write):
        assert project == "project" and caller["user_id"] == "alice" and not require_write
        return caller

    def bind(imports, client, caller, recheck, project, filename, sha256, artifact):
        assert project == "project" and artifact == fixed
        recheck()

    monkeypatch.setattr("src.imports.ImportStore.bind_station", bind)
    monkeypatch.setattr("src.style_api.authorize", check)
    item = dict(kind="profile", name="cloud", code="729ga9i", starred=True)
    key = invoke(mcp, "create", operation_id="add", item=item).structured_content["id"]
    patch = dict(cover_artifact_id=fixed, cover_source_project_id="project")
    body = dict(id=key, operation_id="cover", expected_version=1, patch=patch)
    assert web.post("/internal/styles/update", json=body).json()["version"] == 2
    detail = invoke(mcp, "get", id=key).structured_content
    assert detail["cover_artifact_id"] == fixed and detail["starred"]
    def deny(*args, **kwargs):
        raise ValueError("project_access_denied")
    monkeypatch.setattr("src.style_api.authorize", deny)
    hidden = invoke(mcp, "get", id=key).structured_content
    assert hidden["cover_unavailable"] and fixed not in str(hidden)
    body.update(operation_id="again", expected_version=2)
    assert web.post("/internal/styles/update", json=body).status_code == 422


def test_switches(api, monkeypatch):
    service, mcp, web = api
    for flag in ("UI", "WRITE", "MCP"):
        monkeypatch.delenv("IMAGE_STYLES_" + flag)
    off = StyleAPI(service.tasks, None, None)
    disabled = ImageServer("off")
    schemas = []
    off.register(disabled, schemas)
    assert not schemas and not asyncio.run(disabled.list_tools())
    monkeypatch.setattr(server.style_api, "ui", off.ui)
    assert web.post("/internal/styles/list", json={}).status_code == 404
    service.write = off.write
    result = invoke(mcp, "create", operation_id="a", item=dict(kind="sref", code="123", name="a"))
    assert result.structured_content["code"] == "style_library_write_disabled"
    assert invoke(mcp, "list").structured_content["items"] == []



def test_snapshot_survives_changes_and_restart(api):
    service, mcp, _ = api
    combo = {"model":"midjourney-v9", "profile":"729ga9i", "sw":100}
    created = invoke(mcp, "create", operation_id="save", item=dict(kind="combo", name="test", combo=combo))
    key = created.structured_content["id"]
    params = {"prompt":"cloud", "model":combo["model"], "personalize":combo["profile"]}
    task = service.tasks.create("demo", "once", "midjourney", params, model=combo["model"])
    assert not invoke(mcp, "update", id=key, operation_id="change", expected_version=1,
                      patch={"combo":dict(combo, profile="new")}).is_error
    restarted = StyleAPI(TaskStore(service.tasks.db_path), None, None)
    fresh = ImageServer("test")
    restarted.register(fresh, [])
    assert invoke(fresh, "get", id=key).structured_content["combo"]["profile"] == "new"
    assert restarted.tasks.get(task.task_id).request_params == params


def test_http_mcp_transport(api):
    service, mcp, _ = api
    from starlette.applications import Starlette
    from starlette.routing import Mount
    import contextlib
    import json
    transport = mcp.streamable_http_app(json_response=True, stateless_http=True)
    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with mcp.session_manager.run():
            yield
    app = Starlette(routes=[Mount("/", app=transport)], lifespan=lifespan)
    app.add_middleware(server.BearerAuthMiddleware)
    with TestClient(app, base_url="http://localhost:8000", headers={
        "Authorization":"Bearer test-internal", "X-User-Id":"alice", "X-Organization-Id":"org",
        "Accept":"application/json, text/event-stream"}) as client:
        def rpc(method, params):
            resp = client.post("/mcp", json=dict(jsonrpc="2.0", method=method, params=params, id=1))
            assert resp.status_code == 200
            return resp.json()["result"]
        tools = rpc("tools/list", {})["tools"]
        assert len(tools) == 4
        size = len(json.dumps([t["description"] for t in tools]).encode())
        assert size < 2048
        print("description bytes", size, "tools bytes", len(json.dumps(tools).encode()))
        result = rpc("tools/call", dict(name="image.style_list", arguments={}))
        assert result["structuredContent"]["items"] == []
        rejected = rpc("tools/call", dict(name="image.style_list", arguments={"user_id":"bob"}))
        assert rejected["isError"]
        assert rejected["structuredContent"]["request_id"] == "1"


def test_market_registration_in_workspace(api):
    import json
    from pathlib import Path
    release = Path(__file__).resolve().parents[4] / "verdantflare-market/charts/image-mcp/studio/registration.json"
    if not release.exists():
        pytest.skip("sibling Market checkout required")
    _, mcp, _ = api
    names = json.loads(release.read_text(encoding="utf-8"))["mcp"]["tools"]
    assert {x for x in names if x.startswith("image.style_")} == {t.name for t in asyncio.run(mcp.list_tools())}
