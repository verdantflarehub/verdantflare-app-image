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
