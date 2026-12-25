import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from mcp.server.mcpserver import MCPServer

from src import server
from src.media_input import bind_inputs
from src.providers.comfyui import new_uuid7


def test_fixed_references_preserve_roles_and_order():
    a, b = ("vfa1_" + new_uuid7() for _ in range(2))
    resolve = Mock(return_value={a: "native1", b: "native2"})
    args = dict(project_id="p", source_artifact_id=a, mask_artifact_id=b,
                reference_artifact_ids=[b, a], style_references=[dict(artifact_id=a, weight=5)])
    bound = bind_inputs(args, resolve)
    resolve.assert_called_once_with("p", {a: None, b: None})
    assert bound["mask_artifact_id"] == "native2"
    assert bound["reference_artifact_ids"] == ["native2", "native1"]
    assert bound["style_references"] == [dict(artifact_id="native1", weight=5)]
    assert args["source_artifact_id"] == a


@pytest.mark.parametrize("name,extra", [
    ("image.create", dict(source_artifact_id="art-1234567890abcdef")),
    ("image.edit", dict(mask_artifact_id="https://example.test")),
    ("image.generate", dict(layout={"items": [{"url": "https://example.test"}]})),
    ("image.generate", dict(workflow_params={"x": {"source_content_ref": {}}})),
    ("image.create", dict(style_references=[{"artifact_id": "art-native", "weight": 3}])),
    ("image.create_set", dict(reference_artifact_ids=["data:image/png;base64,eA=="])),
    ("image.generate", dict(cref="https://example.test")),
    ("image.create_set", dict(prompts=["--sref https://example.test"])),
    ("image.create", dict(prompt="--cref https://example.test")),
    ("image.create", dict(sref="https://example.test")),
    ("image.upscale", dict(content_base64="eA==")),
    ("image.result", dict(content_base64="eA==")),
    ("image.status", dict(preview={"url": "https://example.test"})),
    ("image.faceswap", dict(source_identity_artifact_id="file:///a.png")),
])
def test_forbidden_arguments_never_resolve(name, extra):
    args = dict(project_id="p", **extra)
    with patch.object(server.mcp, "resolve_inputs") as resolve, patch.object(MCPServer, "call_tool") as submit:
        reply = asyncio.run(server.mcp.call_tool(name, args))
        assert reply.is_error
        resolve.assert_not_called()
        submit.assert_not_called()


def test_mcp_original_projects_each_slot_without_local_data():
    fixed = ["vfa1_" + new_uuid7() for _ in range(2)]
    slots = [dict(index=i, artifact_id="art-1234567890abcdef", content_ref={"version_id": new_uuid7()},
                  station_receipt=dict(artifact_id=f), download_path="/local", preview="data:image")
             for i, f in enumerate(fixed)]
    raw = server._result(dict(status="completed", outputs=slots, metadata={"secret": "x"}))
    with patch.object(MCPServer, "call_tool", new=AsyncMock(return_value=raw)):
        reply = asyncio.run(server.mcp.call_tool("image.result", dict(task_id="t", original=True)))
    expected = dict(status="completed", outputs=[dict(index=i, artifact_id=f) for i, f in enumerate(fixed)])
    assert reply.structured_content == json.loads(reply.content[0].text) == expected


@pytest.mark.parametrize("original", [False, True])
def test_mcp_result_does_not_deliver_partially_registered_slots(original):
    fixed = "vfa1_" + new_uuid7()
    raw = server._result(dict(task_id="original", status="completed", outputs=[
        dict(index=0, station_receipt={"artifact_id": fixed}),
        dict(index=1, artifact_id="art-1234567890abcdef", preview="file:///private"),
    ]))
    with patch.object(MCPServer, "call_tool", new=AsyncMock(return_value=raw)):
        reply = asyncio.run(server.mcp.call_tool("image.result", dict(task_id="original", original=original)))
    assert reply.is_error
    assert reply.structured_content == json.loads(reply.content[0].text) == dict(
        task_id="original", status="collection_failed", code="original_receipt_required", can_recover=True)


@pytest.mark.parametrize("key", ["mime", "media_type"])
def test_image_type_survives_projection_without_paths(key):
    from src.media_input import public_result
    for mime in ("image/png", "image/jpeg", "image/webp"):
        assert public_result({key: mime}) == {key: mime}
    for value in ("file:///tmp/result", "https://example.test/result", "image/private/result"):
        assert public_result({key: value}) == {}
