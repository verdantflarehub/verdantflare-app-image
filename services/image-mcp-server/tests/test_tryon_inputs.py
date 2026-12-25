import base64
import hashlib
import io
import json
from unittest.mock import Mock

import httpx
from PIL import Image
import pytest

from src import tryon_inputs
from src.artifacts import ArtifactStore
from src.providers.comfyui import new_uuid7
from src.queue import TaskJob, TaskQueueManager
from src.tasks import TaskStore


@pytest.mark.parametrize("channel", [False, True])
@pytest.mark.parametrize("failure", ["", "revoked", "after_read", "changed", "bad_body", "reordered"])
def test_current_authority_and_memory_only_edit(tmp_path, monkeypatch, failure, channel):
    for key, value in dict(IMAGE_TRYON_URL="https://tryon.example",
                           IMAGE_ARTIFACT_SERVICE_URL="https://station.example",
                           IMAGE_TRYON_EXECUTION_TOKEN="t"*32, IMAGE_ARTIFACT_SERVICE_TOKEN="s"*32,
                           IMAGE_ARTIFACT_PHOTO_TOKEN="p"*32).items():
        monkeypatch.setenv(key, value)
    project = new_uuid7()
    actor = {"organization_id": new_uuid7(), "user_id": new_uuid7()}
    key = "tryon:00000000-0000-4000-8000-000000000001:0:0"
    scope = dict(project_id=project, consent_id=new_uuid7(), deletion_id=new_uuid7())
    source, cloth = ["vfa1_" + new_uuid7() for _ in range(2)]
    access = dict(asset_id=new_uuid7(), asset_version_id=new_uuid7())
    ref = dict(store_id=new_uuid7(), artifact_id=new_uuid7(), version_id=cloth[5:])
    args = dict(engine="codex", model="gpt-image-2.6-sunburst", prompt="test 试装",
                source_artifact_id=source, reference_artifact_ids=[cloth], project_id=project, idempotency_key=key)
    digest = hashlib.sha256(json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    def png(color):
        out = io.BytesIO()
        Image.new("RGB", (40, 40), color).save(out, "PNG")
        return out.getvalue()
    originals = [png("red"), png("blue")]
    phases, reads = [], []
    def respond(req):
        assert req.headers["X-User-Id"] == actor["user_id"]
        assert req.headers["X-Organization-Id"] == actor["organization_id"]
        if req.url.host == "tryon.example":
            assert req.url.path == "/internal/tryon/authorize_edit"
            assert req.headers["Authorization"] == "Bearer " + "t"*32
            body = json.loads(req.content)
            assert body["request_sha256"] == digest
            phase = body["phase"]
            phases.append(phase)
            if (failure, phase) in (("revoked", "read"), ("after_read", "dispatch")):
                return httpx.Response(403)
            entries = [dict(artifact_id=fixed, mime="image/png", size=len(data),
                       sha256=hashlib.sha256(data).hexdigest()) for fixed, data in zip([source, cloth], originals)]
            entries[1].update(access=access, content_ref=ref)
            if phase == "read":
                entries[0]["scope"] = scope
                if failure == "changed":
                    entries[1]["sha256"] = "a"*64
                if failure == "reordered":
                    entries.reverse()
            return httpx.Response(200, json=dict(body, inputs=entries),
                                  headers={"X-Request-Id": req.headers["X-Request-Id"]})
        assert req.url.host == "station.example" and req.method == "GET"
        if req.url.path == f"/v2/artifacts/tryon-photos/{source}/content":
            assert req.headers["Authorization"] == "Bearer " + "p"*32
            assert req.headers["X-Consent-Id"] == scope["consent_id"]
            assert req.headers["X-Deletion-Id"] == scope["deletion_id"]
            assert req.headers["X-Project-Id"] == project
            reads.append(source)
            return httpx.Response(200, content=originals[0] if failure != "bad_body" else b"x")
        assert req.url.path == f"/v2/artifacts/{cloth[5:]}/content"
        assert req.headers["Authorization"] == "Bearer " + "s"*32
        assert "X-Consent-Id" not in req.headers and "X-Deletion-Id" not in req.headers
        assert req.url.params["asset_version_id"] == access["asset_version_id"]
        reads.append(cloth)
        return httpx.Response(200, content=originals[1])

    monkeypatch.setattr(tryon_inputs, "create_client", lambda: httpx.Client(transport=httpx.MockTransport(respond)))
    tasks = TaskStore(tmp_path / "tasks.db")
    store = ArtifactStore(tmp_path / "artifacts")
    provider = Mock()
    provider.edit.return_value = png("green")
    remote = Mock()
    remote.submit.return_value = {"accepted": True, "state": "completed", "call_id": "call"}
    remote.result.return_value = (png("green"), "image/png")
    queue = TaskQueueManager(tasks, store, provider, Mock(), google_authorize=Mock(return_value=actor),
                             chatgpt_channel=remote if channel else None)
    raw = {k: v for k, v in args.items() if k not in ("project_id", "engine", "idempotency_key")}
    execute = queue._execute_channel if channel else queue._execute_edit
    prepared = queue.prepare("codex", project, dict(raw, action="edit"), tryon_key=key)
    assert not reads and phases == ["prepare"]
    assert "scope" not in json.dumps(prepared)
    record = tasks.create(project, key, "codex", prepared)
    tasks.claim_task(record.task_id)
    job = TaskJob(record.task_id, project, "codex", "edit", tasks.get(record.task_id).request_params)
    if failure:
        with pytest.raises(ValueError, match="tryon_input_unavailable"):
            execute(job)
        provider.edit.assert_not_called()
        remote.submit.assert_not_called()
        if failure in ("revoked", "changed", "reordered"):
            assert not reads
    else:
        execute(job)
        assert phases == ["prepare", "read", "dispatch"] and reads == [source, cloth]
        if channel:
            images = remote.submit.call_args.args[4]["images"]
            assert [base64.b64decode(entry["data"]) for entry in images] == originals
            provider.edit.assert_not_called()
        else:
            assert provider.edit.call_args.kwargs["source_bytes"] == originals
    for path in tmp_path.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert all(original not in data for original in originals)
            assert scope["deletion_id"].encode() not in data


def test_edit_requires_exact_parameters_and_distinct_credentials(monkeypatch):
    key = "tryon:00000000-0000-4000-8000-000000000001:0:0"
    args = dict(engine="codex", model="gpt-image-2.6-sunburst", prompt="test",
                source_artifact_id="vfa1_" + new_uuid7(), reference_artifact_ids=["vfa1_" + new_uuid7()],
                project_id=new_uuid7(), idempotency_key=key)
    assert tryon_inputs.is_edit("image.edit", args)
    for extra in (dict(mask_artifact_id=args["source_artifact_id"]), dict(channel_account_id=new_uuid7()),
                  dict(session_id="another"), dict(engine="comfyui"), dict(reference_artifact_ids=[])):
        with pytest.raises(ValueError):
            tryon_inputs.is_edit("image.edit", args | extra)
    for key, value in dict(IMAGE_TRYON_URL="https://tryon.example",
                           IMAGE_ARTIFACT_SERVICE_URL="https://station.example",
                           IMAGE_TRYON_EXECUTION_TOKEN="t"*32, IMAGE_ARTIFACT_SERVICE_TOKEN="s"*32,
                           IMAGE_ARTIFACT_PHOTO_TOKEN="s"*32).items():
        monkeypatch.setenv(key, value)
    assert not tryon_inputs.configured()
    monkeypatch.setenv("IMAGE_ARTIFACT_PHOTO_TOKEN", "p"*32)
    assert tryon_inputs.configured()
    monkeypatch.setenv("IMAGE_TRYON_URL", "http://tryon.example")
    assert not tryon_inputs.configured()
