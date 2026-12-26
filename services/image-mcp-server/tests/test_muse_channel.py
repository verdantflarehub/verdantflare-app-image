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
