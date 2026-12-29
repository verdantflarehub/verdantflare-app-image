import asyncio
import json
import os
from unittest.mock import Mock, patch

from src import server
from src.budget import LIMITS
from src.providers.channel import ChannelUnavailable


def call(tool, **args):
    reply = asyncio.run(server.mcp.call_tool("image.budget", {"tool": tool, "arguments": args}))
    return reply.structured_content


def test_upscale_budget_reads_only_matching_metadata(tmp_path):
    src = "vfa1_01990000-0000-7000-8000-000000000001"
    path = tmp_path / "p" / "artifacts" / (src + ".json")
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}) as auth,
          patch.object(server.artifacts, "root_dir", tmp_path),
          patch.object(server.artifacts, "get", side_effect=AssertionError("media probe"))):
        def quote():
            return call("image.upscale", project_id="p", source_artifact_id=src, scale=4)
        assert quote()["basis"]["input_pixels"] is None and not path.parent.exists()
        auth.assert_called_once_with(server.authority_client, "p", None, require_write=True, quote=True)
        path.parent.mkdir(parents=True)
        record = dict(project_id="p", artifact_id=src, metadata=dict(width=400, height=200))
        for patch_data in ({"project_id": "other"}, {"artifact_id": "other"}, {"metadata": {"width": True, "height": 1}}):
            path.write_text(json.dumps(record | patch_data))
            assert quote()["basis"]["input_pixels"] is None
        path.write_text(json.dumps(record))
        assert quote()["basis"]["input_pixels"] == 80000
        auth.side_effect = ValueError("denied")
        with patch("src.budget.input_pixels", side_effect=AssertionError("unauthorized read")):
            assert "error" in quote()


def test_local_operator_budget_specs():
    src = "vfa1_01990000-0000-7000-8000-000000000001"
    target = "vfa1_01990000-0000-7000-8000-000000000002"
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.tasks, "create") as create,
          patch.object(server.queue_manager, "enqueue") as enqueue):
        def check(tool, source, expected, **args):
            quote = call(tool, project_id="p", **args)
            assert quote["status"] == "free" and quote["reason"] is None and quote["items"] == []
            env = {"image-moss": "IMAGEMOSS_OPERATOR_MCP_URL", "image-sr": "IMAGESR_OPERATOR_MCP_URL",
                   "image-face-fusion": "FACEFUSION_OPERATOR_MCP_URL"}[source]
            with patch.dict(os.environ, {env: "https://outside.invalid/mcp"}):
                external = call(tool, project_id="p", **args)
                assert external["status"] == "unknown" and external["reason"] == "rate_unknown"
                assert external["items"] == [dict(source=source, amount=None, unit=None)]
            with patch.dict(os.environ, {env: f"http://{source}-control.verdantflare-app.svc.cluster.local:8080/mcp"}):
                assert call(tool, project_id="p", **args)["status"] == "free"
            assert quote["points"] is None and quote["basis"]["count"] == 1
            assert expected.items() <= quote["basis"].items()
            assert all(s not in json.dumps(quote) for s in (src, target, "private"))
            return quote["basis"]

        for options in ({}, {"scale": 1}, {"scale": 4}):
            check("image.upscale", "image-sr",
                  dict(scale=options.get("scale", 2), repeat_passes=1, input_pixels=None),
                  source_artifact_id=src, **options)
        for options in ({}, {"restore_face": False}):
            check("image.faceswap", "image-face-fusion",
                  dict(swaps=1, restore_face=options.get("restore_face", True)),
                  target_artifact_id=target, source_identity_artifact_id=src, **options)
        for opts, width, height in [({}, 1792, 1024), (dict(resolution="1k", aspect_ratio="3:4"), 864, 1152),
                                    (dict(width=1024, height=1536), 1024, 1536)]:
            basis = check("image.create", "image-moss", dict(width=width, height=height),
                          engine="moss-image", prompt="private", **opts)
            if "width" in opts:
                assert "resolution" not in basis and "aspect_ratio" not in basis
        for opts in (dict(width=512), dict(width=513, height=512), dict(resolution="4k"),
                     dict(width=2048, height=2048)):
            assert "error" in call("image.create", project_id="p", engine="moss-image", prompt="private", **opts)
        create.assert_not_called()
        enqueue.assert_not_called()


def rate_channel(channel, source, model, unit):
    def reply(method, path, org, data, **kw):
        if data["action"] == "list":
            row = dict(model_id=model, operation=data["operation"], unit=unit)
            if source in ("chatgpt", "google"):
                row["reference_count"] = [0] if data["operation"] == "image.generate" else list(range(1, 13))
            if source == "chatgpt":
                row["quality"] = ["high", "auto"]
            if source in ("google", "grok"):
                row.update(resolution=["1k", "2k"], aspect_ratio=["16:9"])
            if source in ("midjourney", "apimart"):
                row.update(speed=["relax", "fast", "turbo"], stealth=[False, True])
            return dict(source=source, models=[row])
        result = dict(source=source, model_id=model, operation=data["operation"], count=data["count"],
                      status="estimated", reason=None, unit=unit)
        result.update(channel._request.return_value)
        return result
    channel._request.side_effect = reply


def test_shared_budget_transport_stops_at_denial():
    import httpx
    from src.providers.channel import ImageChannel

    for status, code in [(401, "authorization_required"), (403, "forbidden")]:
        def deny(req):
            assert req.url.path == "/v1/budget"
            assert json.loads(req.content)["action"] == "list"
            return httpx.Response(status, text="private")

        with httpx.Client(transport=httpx.MockTransport(deny)) as client:
            channel = ImageChannel("https://gateway.invalid", "x" * 32, client)
            with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
                  patch.object(server.queue_manager, "midjourney_channel", channel)):
                assert call("image.create", engine="midjourney", project_id="p", prompt="secret",
                            speed="fast") == {"error": {"code": code}}


def test_fixed_style_references_only_validate_quote_dimensions():
    from src.providers import apimart, midjourney
    import pytest

    ref = dict(artifact_id="vfa1_01990000-0000-7000-8000-000000000001", weight=50)
    for engine, unit, amount, normalize in [
        ("midjourney", "gpu_minutes", "0", midjourney.normalize),
        ("apimart", "USD", "0.041", apimart.normalize_apimart_params),
    ]:
        channel = Mock()
        rate_channel(channel, engine, "midjourney-v9", unit)
        channel._request.return_value = dict(amount=amount)
        args = dict(model="midjourney-v9", prompt="private", speed="relax")
        with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
              patch.object(server.queue_manager, engine + "_channel", channel),
              patch.object(server.queue_manager, "enqueue") as enqueue):
            def quote(refs):
                return call("image.create", engine=engine, project_id="p", style_references=refs, **args)

            result = quote([ref])
            assert result["items"] == [dict(source=engine, unit=unit, amount=amount)]
            assert ref["artifact_id"] not in json.dumps(result)
            requests = [c.args[3] for c in channel._request.call_args_list]
            assert requests == [
                dict(action="list", operation="image.generate"),
                dict(action="quote", operation="image.generate", model_id=args["model"],
                     count=1, spec={"speed": "relax"}),
            ]
            for invalid in ([ref, ref], [dict(ref, weight=0)], [dict(ref, artifact_id="art-" + "a" * 16)]):
                assert quote(invalid)["error"]["code"] == "invalid_argument"
            assert channel._request.call_count == 2
            enqueue.assert_not_called()
        with pytest.raises(ValueError, match="invalid_style_references"):
            normalize(dict(args, action="generate", style_references=[ref]))


def test_midjourney_catalog_evidence_before_quote():
    channel = Mock()
    row = dict(model_id="midjourney-v8.2", operation="image.generate", unit="gpu_minutes",
               speed=["fast", "relax"], stealth=[False, True])
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "midjourney_channel", channel),
          patch.object(server.tasks, "create") as create,
          patch.object(server.queue_manager, "enqueue") as enqueue):
        def query(rows, model="midjourney-v9", speed="fast"):
            channel._request.reset_mock()
            channel._request.return_value = dict(source="midjourney", models=rows)
            reply = call("image.create", engine="midjourney", model=model, project_id="p",
                         prompt="private", speed=speed)
            channel._request.assert_called_once_with("POST", "/v1/budget", "org",
                                                     dict(action="list", operation="image.generate"), timeout=3)
            return reply

        empty = query([])
        assert empty["reason"] == "budget_catalog_empty" and empty["status"] == "unknown"
        assert empty["items"] == [dict(source="midjourney", unit="gpu_minutes", amount=None)]
        assert empty["points"] is None
        assert query([row])["error"] == {"code": "capability_not_supported", "field": "arguments.model"}
        assert query([row], row["model_id"], "turbo")["error"]["field"] == "arguments.speed"
        for rows in ([row, row], [None], [dict(row, operation="image.edit")], [dict(row, unit="USD")],
                     [dict(row, speed=["fast", "fast"])], [dict(row, stealth=[0, 1])],
                     [dict(row, extra=True)], [dict(row, model_id="")], [dict(row, speed=[{}])]):
            assert query(rows)["reason"] == "estimate_unavailable"
        create.assert_not_called()
        enqueue.assert_not_called()


def test_midjourney_inpaint_uses_its_own_catalog_without_speed():
    channel = Mock()
    src, guide, mask = [f"vfa1_01990000-0000-7000-8000-00000000000{i}" for i in (1, 2, 3)]
    args = dict(project_id="p", engine="midjourney", model="midjourney-v8.2", prompt="private",
                source_artifact_id=src, reference_artifact_ids=[guide], mask_artifact_id=mask, wait_seconds=0)
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "midjourney_channel", channel)):
        assert "error" in call("image.inpaint", **args, speed="fast")
        channel._request.assert_not_called()
        channel._request.return_value = dict(source="midjourney", models=[])
        assert call("image.inpaint", **args)["reason"] == "budget_catalog_empty"
        channel._request.assert_called_once_with("POST", "/v1/budget", "org",
                                                 dict(action="list", operation="image.inpaint"), timeout=3)
        rate_channel(channel, "midjourney", args["model"], "gpu_minutes")
        channel._request.return_value = dict(amount="0")
        result = call("image.inpaint", **args)
        assert result["items"] == [dict(source="midjourney", unit="gpu_minutes", amount="0")]
        assert channel._request.call_args.args[3] == dict(action="quote", operation="image.inpaint",
                                                          model_id=args["model"], count=1, spec={})
        channel.submit.assert_not_called()


def test_read_only_midjourney_budget():
    channel = Mock()
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "midjourney_channel", channel),
          patch.object(server.tasks, "create") as create,
          patch.object(server.queue_manager, "enqueue") as enqueue):
        for speed, amount in [("relax", "0"), ("fast", None), ("turbo", "2.75")]:
            rate_channel(channel, "midjourney", "midjourney-v9", "gpu_minutes")
            channel._request.return_value = dict(amount=amount, status="unknown" if amount is None else "estimated",
                                                 reason="estimate_unavailable" if amount is None else None)
            result = call("image.create", engine="midjourney", project_id="p", prompt="secret", speed=speed)
            assert result["status"] == ("estimated" if amount is not None else "unknown")
            assert result["points"] is None
            assert result["items"] == [dict(source="midjourney", unit="gpu_minutes", amount=amount)]
            assert "secret" not in json.dumps(result)
            channel._request.assert_called_with("POST", "/v1/budget", "org", {
                "model_id": "midjourney-v9", "operation": "image.generate", "action": "quote", "count": 1, "spec": {"speed": speed}}, timeout=3)
        channel._request.side_effect = ChannelUnavailable("offline")
        result = call("image.create", engine="midjourney", project_id="p", prompt="secret")
        assert result["status"] == "unknown"
        assert "speed" not in channel._request.call_args.args[3]
        create.assert_not_called()
        enqueue.assert_not_called()
        channel.submit.assert_not_called()


def test_proxy_set_and_free():
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "chatgpt_channel", None),
          patch.object(server.queue_manager, "apimart_channel", None)):
        result = call("image.create", model="midjourney-v9", project_id="p", prompt="secret")
        assert result["items"] == [dict(source="apimart", unit="USD", amount=None)]
        result = call("image.create_set", project_id="p", prompts=["abc", "def"])
        assert result["basis"]["count"] == 2
        assert result["status"] == "unknown"
    assert call("image.capabilities")["status"] == "free"


def test_codex_explicit_budget_is_local_and_not_free():
    ref = "vfa1_01990000-0000-7000-8000-000000000001"
    channel = Mock()
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "chatgpt_channel", channel),
          patch.object(server.tasks, "create") as create,
          patch.object(server.artifacts, "get", side_effect=AssertionError("media read"))):
        for tool, args in [
            ("image.create", dict(prompt="private")),
            ("image.generate", dict(prompt="private", engine="codex")),
            ("image.create_set", dict(prompts=["private"] * 12, reference_artifact_ids=[ref])),
            ("image.edit", dict(prompt="private", source_artifact_id=ref)),
            ("image.inpaint", dict(prompt="private", source_artifact_id=ref, mask_artifact_id=ref[:-1] + "2")),
        ]:
            result = call(tool, project_id="p", **args)
            assert result.get("reason") == "chatgpt_budget_exempt", (tool, result)
            assert result["status"] == "unknown" and result["points"] is None
            assert result["items"] == [dict(source="chatgpt", unit=None, amount=None)]
            assert result["basis"]["count"] == (12 if tool == "image.create_set" else 1)
            assert "private" not in str(result) and ref not in str(result)
        assert not channel.mock_calls
        create.assert_not_called()


def test_reference_creation_uses_edit_price_and_counts_each_input_once():
    from src.providers.gemini import DEFAULT_GEMINI_MODEL
    ref = "vfa1_01990000-0000-7000-8000-000000000001"
    for engine, source, model in [("gemini", "google", DEFAULT_GEMINI_MODEL)]:
        channel = Mock()
        rate_channel(channel, source, model, "USD")
        channel._request.return_value = dict(amount="0.002")
        with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
              patch.object(server.queue_manager, source + "_channel", channel),
              patch.object(server.artifacts, "get", side_effect=AssertionError("media read"))):
            args = dict(engine=engine, project_id="p", prompt="private", reference_artifact_ids=[ref, ref])
            for tool, extra in [("image.create", {}), ("image.edit", {"source_artifact_id": ref})]:
                channel._request.reset_mock()
                result = call(tool, **args, **extra)
                requests = [c.args[3] for c in channel._request.call_args_list]
                assert [q["action"] for q in requests] == ["list", "quote"]
                assert all(q["operation"] == "image.edit" for q in requests)
                assert requests[1]["spec"]["reference_count"] == 1
                if source == "google":
                    assert requests[1]["spec"]["resolution"] == "2k"
                assert result["items"][0]["amount"] == "0.002"
                assert ref not in str(requests) and "private" not in str(requests)
            channel.submit.assert_not_called()


def test_channel_account_and_upscale_are_checked_before_pricing():
    channel = Mock()
    args = dict(project_id="p", prompt="secret")
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "chatgpt_channel", channel),
          patch.object(server.queue_manager, "apimart_channel", channel),
          patch.object(server.queue_manager, "midjourney_channel", channel),
          patch.object(server.queue_manager, "flow_channel", channel),
          patch.object(server.queue_manager, "google_channel", channel),
          patch.object(server.queue_manager, "grok_channel", channel)):
        for engine in ("codex", "gemini", "grok", "apimart", "midjourney", "google-flow"):
            result = call("image.create", **args, engine=engine, channel_account_id="bad account")
            assert result == {"error": {"code": "invalid_argument", "field": "arguments.channel_account_id"}}, (engine, result)
        for engine in ("codex", "gemini", "grok", "midjourney"):
            result = call("image.create", **args, engine=engine, upscale="2k")
            assert result == {"error": {"code": "invalid_argument", "field": "arguments.upscale"}}, (engine, result)
        assert not channel.mock_calls
        for engine, source, unit, account in (
                ("midjourney", "midjourney", "gpu_minutes", "acct_12345678"),
                ("apimart", "apimart", "USD", "11111111-1111-4111-8111-111111111111")):
            rate_channel(channel, source, "midjourney-v9", unit)
            channel._request.return_value = dict(amount="0.1")
            result = call("image.create", **args, engine=engine, model="midjourney-v9", speed="fast", channel_account_id=account)
            assert result["items"] == [dict(source=source, unit=unit, amount="0.1")]
            assert account not in json.dumps(result) and account not in str(channel.mock_calls)
        channel.submit.assert_not_called()


def test_proxy_usd_by_speed():
    channel = Mock()
    rate_channel(channel, "apimart", "midjourney-v9", "USD")
    channel._request.return_value = dict(amount="0.112")
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "apimart_channel", channel)):
        result = call("image.create", model="midjourney-v9", project_id="p", prompt="secret", speed="turbo")
        assert result["items"] == [dict(source="apimart", unit="USD", amount="0.112")]
        channel._request.assert_called_with("POST", "/v1/budget", "org", {
            "model_id": "midjourney-v9", "count": 1, "spec": {"speed": "turbo"}, "operation": "image.generate", "action": "quote"}, timeout=3)


def test_budget_failures():
    assert call("video.create")["error"]["code"] == "tool_not_found"
    assert call("image.budget")["error"]["code"] == "tool_not_found"
    assert call("image.create")["error"]["field"] == "arguments.prompt"
    with patch.object(server, "authorize", side_effect=ValueError("private")):
        result = call("image.create", project_id="p", prompt="private")
        assert result == {"error": {"code": "project_access_denied"}}
    for key in LIMITS:
        assert call("image.create", **{key: None})["error"]["field"] == key
        reply = asyncio.run(server.mcp.call_tool("image.create", {key: "1"}))
        assert reply.is_error and reply.structured_content["error"]["field"] == key


def test_workflow_controls_rejected_before_quotation_and_submission():
    from unittest.mock import AsyncMock
    from src import dashboard

    with (patch.object(server, "authorize") as auth,
          patch.object(dashboard, "check_auth", return_value=True),
          patch.object(server.queue_manager.comfyui_provider, "normalize") as normalize):
        for key in LIMITS:
            args = dict(project_id="project", prompt="private", engine="comfyui",
                        model="comfyui:demo@1.0.0", workflow_params={key: None})
            result = call("image.create", **args)
            assert result["error"]["code"] == "unsupported_parameter" and result["error"]["field"] == key
            for tool in ("image.create", "image.generate", "image.edit"):
                reply = asyncio.run(server.mcp.call_tool(tool, args))
                assert reply.is_error and reply.structured_content["error"]["field"] == key
            request = Mock(json=AsyncMock(return_value=args))
            response = asyncio.run(dashboard.api_create_task(request))
            assert response.status_code == 400 and json.loads(response.body)["field"] == key
            assert b"private" not in response.body
        auth.assert_not_called()
        normalize.assert_not_called()


def test_discovery():
    for entry in server.IMAGE_TOOLS_SCHEMA:
        assert not set(LIMITS).intersection(entry["inputSchema"]["properties"])
    tools = asyncio.run(server.mcp.list_tools())
    assert "image.budget" in {tool.name for tool in tools}
    for tool in tools:
        assert not set(LIMITS).intersection(tool.input_schema["properties"])


def test_google_partial_keeps_unknown_input_cost():
    from src.providers.gemini import DEFAULT_GEMINI_MODEL
    channel = Mock()
    quote = dict(source="google", model_id=DEFAULT_GEMINI_MODEL, operation="image.generate",
                 status="partial", count=1, amount=None, unit="USD", reason="input_and_text_usage_unknown",
                 items=[dict(unit="USD", amount="0.0504")])
    channel._request.return_value = quote
    rate_channel(channel, "google", DEFAULT_GEMINI_MODEL, "USD")
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "google_channel", channel)):
        args = dict(engine="gemini", model=DEFAULT_GEMINI_MODEL, project_id="p", prompt="secret")
        result = call("image.create", **args)
        assert result["status"] == "partial"
        assert [item["amount"] for item in result["items"]] == ["0.0504", None]
        quote["model_id"] = "incorrect"
        assert call("image.create", **args)["status"] == "unknown"


def test_image_rates_do_not_forward_media_or_prompt():
    for engine, name in [("gemini", "google_channel"), ("grok", "grok_channel")]:
        channel = Mock()
        from src.providers.gemini import DEFAULT_GEMINI_MODEL
        rate_channel(channel, "google" if engine == "gemini" else "grok",
                     DEFAULT_GEMINI_MODEL if engine == "gemini" else "grok-imagine-image-2.0", "USD")
        channel._request.return_value = dict(amount=None, reason="rate_unknown", status="unknown")
        with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
              patch.object(server.queue_manager, name, channel)):
            result = call("image.create", engine=engine, project_id="p", prompt="secret")
            assert result["reason"] == "rate_unknown" and result["status"] == "unknown"
            spec = dict(resolution="2k", aspect_ratio="16:9")
            if engine == "gemini":
                spec["reference_count"] = 0
            payload = dict(action="quote", operation="image.generate", model_id=result["basis"]["model"],
                           count=1, spec=spec)
            assert channel._request.call_count == 2
            channel._request.assert_called_with("POST", "/v1/budget", "org", payload, timeout=3)
            channel.submit.assert_not_called()


def test_budget_rejects_unsupported_image_specs_before_channel_lookup():
    channel = Mock()
    src = "vfa1_01990000-0000-7000-8000-000000000001"
    edit = dict(source_artifact_id=src, mask_artifact_id=src[:-1] + "2")
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server.queue_manager, "google_channel", channel),
          patch.object(server.queue_manager, "grok_channel", channel),
          patch.object(server.artifacts, "get", side_effect=AssertionError("media probe"))):
        for engine in ("gemini", "grok"):
            args = dict(engine=engine, project_id="p", prompt="secret")
            for tool in ("image.inpaint", "image.edit"):
                assert call(tool, **args, **edit)["error"]["field"] == "arguments.mask_artifact_id"
            assert call("image.create", **args, model="unsupported")["error"]["field"] == "arguments.model"
        args = dict(engine="grok", project_id="p", prompt="secret")
        for field, value in dict(resolution="4k", quality="high", background="opaque",
                                 instructions="test", aspect_ratio="13:1").items():
            assert call("image.create", **args, **{field: value})["error"]["field"] == "arguments." + field
        assert call("image.edit", **args, source_artifact_id=src, size="512x512")["error"]["code"] == "invalid_argument"
        channel._request.assert_not_called()
        rate_channel(channel, "grok", "grok-imagine-image-2.0", "USD")
        channel._request.return_value = dict(amount="0.05")
        result = call("image.edit", **args, source_artifact_id=src, aspect_ratio="1:1")
        assert result["status"] == "estimated" and "aspect_ratio" not in result["basis"]
        assert channel._request.call_args.args[3]["spec"] == {"resolution": "2k"}
        channel.submit.assert_not_called()


def test_flow_budget_stops_at_gateway_denial():
    import httpx
    from src.providers.google_flow import FlowChannel
    actor = dict(organization_id="org", user_id="user")
    row = dict(model_id="nano3", operation="image.generate", unit="credits",
               reference_count=[0], aspect_ratio=["16:9"], upscale=[])
    for status, code in [(401, "authorization_required"), (403, "forbidden")]:
        for phase in ("list", "quote"):
            calls = []

            def reply(req):
                calls.append(json.loads(req.content)["action"])
                if calls[-1] == phase:
                    return httpx.Response(status, json={"error": {"code": "private"}})
                return httpx.Response(200, json=dict(source="google-flow", models=[row]))

            with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                channel = FlowChannel("https://flow.invalid", "x" * 32, client)
                with (patch.object(server, "authorize", return_value=actor),
                      patch.object(server.queue_manager, "flow_channel", channel)):
                    assert call("image.create", engine="google-flow", project_id="p", prompt="secret",
                                aspect_ratio="16:9") == {"error": {"code": code}}
                    assert calls == (["list"] if phase == "list" else ["list", "quote"])


def test_untrusted_budget_replies_never_set_a_price():
    import httpx
    from src.providers.channel import ImageChannel
    from src.providers.google_flow import FlowChannel
    from src.providers.gemini import DEFAULT_GEMINI_MODEL

    actor = dict(organization_id="org", user_id="user")
    for engine, attr, cls, source, model, unit in (
            ("google-flow", "flow_channel", FlowChannel, "google-flow", "nano3", "credits"),
            ("gemini", "google_channel", ImageChannel, "google", DEFAULT_GEMINI_MODEL, "USD")):
        row = dict(model_id=model, operation="image.generate", unit=unit)
        sizes = {"upscale": ["2k", "4k"]} if source == "google-flow" else {"resolution": ["2k"]}
        listing = dict(source=source, models=[dict(row, reference_count=[0], aspect_ratio=["16:9"], **sizes)])
        quote = dict(row, source=source, count=1, status="estimated", amount="0", reason=None)
        part = dict(unit=unit, amount="0.01", source="other")
        for phase, bad in [
                ("list", httpx.Response(200, json=dict(listing, balance=1))),
                ("quote", httpx.Response(202, json=quote)),
                ("quote", httpx.Response(200, content=json.dumps(quote).replace('"amount":', '"amount":"1","amount":'))),
                ("quote", httpx.Response(200, json=dict(quote, points=0))),
                ("quote", httpx.Response(200, json=dict(quote, amount=None, status="partial",
                                                      reason="rate_unknown", items=[part])))]:
            calls = []

            def reply(req):
                assert req.url.path == "/v1/budget"
                calls.append(json.loads(req.content)["action"])
                return bad if calls[-1] == phase else httpx.Response(200, json=listing)

            with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                channel = cls("https://test.invalid", "x" * 32, client)
                with (patch.object(server, "authorize", return_value=actor),
                      patch.object(server.queue_manager, attr, channel)):
                    result = call("image.create", engine=engine, project_id="p", prompt="secret")
                    assert result["status"] == "unknown" and result["reason"] == "estimate_unavailable"
                    assert result["items"] == [dict(source=source, unit=unit, amount=None)]
                    assert result["points"] is None
                    assert calls == (["list"] if phase == "list" else ["list", "quote"])


def test_flow_quotes_without_staging_references():
    import httpx
    from src.providers.google_flow import FlowChannel
    client = Mock()
    channel = FlowChannel("https://flow.invalid", "x" * 32, client)
    actor = dict(organization_id="org", user_id="user")
    with (patch.object(server, "authorize", return_value=actor),
          patch.object(server.queue_manager, "flow_channel", channel)):
        for credits in (0, 17, None):
            row = dict(model_id="nano3", operation="image.edit", unit="credits")
            listing = dict(source="google-flow", models=[dict(row, reference_count=[1], aspect_ratio=["16:9"], upscale=["2k", "4k"])])
            quote = dict(row, source="google-flow", count=1, status="unknown" if credits is None else "estimated",
                         amount=None if credits is None else str(credits), reason="rate_unknown" if credits is None else None)
            client.post.side_effect = [httpx.Response(200, json=value) for value in (listing, quote)]
            result = call("image.create", engine="google-flow", project_id="p", prompt="secret",
                          reference_artifact_ids=["vfa1_01234567-89ab-7def-8123-456789abcdef"])
            assert result["basis"]["reference_count"] == 1
            assert result["items"] == [dict(source="google-flow", unit="credits",
                                            amount=None if credits is None else str(credits))]
            assert result["status"] == ("unknown" if credits is None else "estimated")
            first, second = client.post.call_args_list[-2:]
            assert first.args == second.args == ("https://flow.invalid/v1/budget",)
            assert first.kwargs["json"] == dict(action="list", operation="image.edit")
            assert second.kwargs["json"] == dict(action="quote", operation="image.edit", model_id="nano3",
                                                  count=1, spec=dict(reference_count=1, aspect_ratio="16:9"))
        client.post.reset_mock()
        client.post.side_effect = [httpx.Response(200, json=dict(source="google-flow", models=[]))]
        assert call("image.create", engine="google-flow", project_id="p", prompt="secret")["status"] == "unknown"
        assert client.post.call_count == 1
        assert client.post.call_args.kwargs["json"] == dict(action="list", operation="image.generate")
        client.put.assert_not_called()


def test_workflow_quote_propagates_catalog_denial():
    import httpx
    from src.providers.comfyui import _Principal
    project = "01990000-0000-7000-8000-000000000001"
    principal = _Principal(project, project, True)
    provider = server.queue_manager.comfyui_provider
    with (patch.object(server, "authorize", return_value=dict(organization_id=project, user_id=project)),
          patch.object(provider, "is_configured", return_value=True),
          patch.object(provider, "_resolve_execution_principal", return_value=principal),
          patch.object(provider, "_resolved_origin_and_token", return_value=("https://channel.invalid", "x" * 32)),
          patch.object(provider, "_call_headless_tool") as measure):
        for status, code in [(401, "authorization_required"), (403, "forbidden")]:
            with patch.object(provider._client, "post", return_value=httpx.Response(status, text="private")):
                reply = call("image.create", project_id=project, engine="comfyui", model="comfyui:demo@1.0.0",
                             prompt="private")
                assert reply == {"error": {"code": code}}
                assert provider.discover_models(project) == []
        measure.assert_not_called()


def test_workflow_duplicate_fields_do_not_prove_free():
    import httpx
    entry = dict(endpoint_slug="demo", version="1.0.0")
    quote = dict(tool="api.invoke", status="free", points=None, reason=None, items=[],
                 basis=dict(**entry, operation="api.invoke", count=1, local_only=True, output_modality="image"))
    raw = httpx.Response(200, json={"structuredContent": quote}).content
    adapter = server.queue_manager.comfyui_provider
    normalized = dict(comfyui_authority=dict(organization_id="org", user_id="u", caller_verified=True),
                      comfyui_workflow=dict(**entry, resolved_params={}))
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(adapter, "normalize", return_value=normalized),
          patch.object(adapter, "_resolved_origin_and_token", return_value=("https://channel.invalid", "x" * 32)),
          patch.object(adapter._client, "post") as post):
        def read():
            return call("image.create", engine="comfyui", project_id="p", prompt="private", model="comfyui:demo@1.0.0")

        post.return_value = httpx.Response(200, content=raw)
        assert read()["status"] == "free"
        for key, first in ((b'"local_only":', b'false'), (b'"status":', b'"unknown"'), (b'"items":', b'[{}]')):
            ambiguous = raw.replace(key, key + first + b',' + key, 1)
            post.return_value = httpx.Response(200, content=ambiguous)
            assert read()["status"] == "unknown"
        assert post.call_count == 4
        assert all(c.args[0].endswith("/measure") for c in post.call_args_list)


def test_pinned_workflow_budget():
    entry = dict(endpoint_slug="demo", version="1.0.0")
    params = dict(prompt="private")
    quote = dict(tool="api.invoke", status="unknown", points=None,
                 items=[dict(source="comfyui", unit=None, amount=None)],
                 basis=dict(**entry, operation="api.invoke", count=1,
                            output_modality="image", specifications=[dict(steps=12, prompt="private")]))
    adapter = server.queue_manager.comfyui_provider
    normalized = dict(comfyui_authority=dict(organization_id="org", user_id="u", caller_verified=True),
                      comfyui_workflow=dict(**entry, resolved_params=params))
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(adapter, "normalize", return_value=normalized),
          patch.object(adapter, "_call_headless_tool", return_value=quote) as downstream):
        def read():
            return call("image.create", engine="comfyui", project_id="p", prompt="private", model="comfyui:demo@1.0.0")

        result = read()
        downstream.assert_called_once()
        assert downstream.call_args.args[1] == "measure"
        envelope = downstream.call_args.args[2]
        assert envelope == dict(**entry, project_id="p", params=params)
        assert result["basis"]["workflow"]["specifications"] == [{"steps": 12}]
        assert result["status"] == "unknown" and len(result["items"]) == 1
        assert "private" not in json.dumps(result)
        for reason in ("worker_image_digest_unknown", "worker_image_digest_mismatch", "workflow_source_unverified"):
            quote.update(reason=reason)
            assert read()["reason"] == reason
        quote.update(reason="private")
        assert read()["reason"] == "rate_unknown"
        quote.update(status="free", items=[], reason=None)
        assert read()["status"] != "free"
        quote["basis"].update(local_only=True, count=1, operation="api.invoke")
        free = read()
        assert free["status"] == "free" and free["items"] == [] and free["points"] is None
        quote["basis"].pop("local_only")
        quote.update(status="estimated", points="1.25", items=[dict(source="comfyui", unit="credits", amount="0")])
        result = read()
        assert result["items"] == quote["items"] and result["points"] is None
        for key, bad in (("operation", "other"), ("count", True), ("count", 2)):
            original = quote["basis"][key]
            quote["basis"][key] = bad
            assert read()["status"] == "unknown"
            quote["basis"][key] = original
        quote.update(reason="worker_image_digest_mismatch")
        assert read()["status"] == "unknown"
        quote.update(reason=None)
        quote["basis"]["version"] = "2.0.0"
        assert read()["status"] == "unknown"
        downstream.side_effect = PermissionError()
        assert read()["error"]["code"] == "project_access_denied"


def test_tryon_spec_matches_full_edit_without_opening_inputs(monkeypatch):
    monkeypatch.setenv("IMAGE_FACE_FUSION_API_URL", "http://image-face-fusion:8000")
    from src.providers.codex import DEFAULT_IMAGE_MODEL
    from src.providers.gemini import DEFAULT_GEMINI_MODEL
    ids = ["vfa1_01990000-0000-7000-8000-%012d" % i for i in range(5)]
    for engine, model, attr in (("gemini", DEFAULT_GEMINI_MODEL, "google_channel"),
                                ("codex", DEFAULT_IMAGE_MODEL, "chatgpt_channel")):
        channel = Mock()
        rate_channel(channel, "google" if engine == "gemini" else "chatgpt", model, "USD")
        channel._request.return_value = dict(amount="0.02")
        with (patch.object(server, "authorize", return_value={"organization_id": "org"}) as auth,
              patch.object(server.queue_manager, attr, channel),
              patch.object(server.tasks, "create") as create,
              patch.object(server.artifacts, "get", side_effect=AssertionError("media read"))):
            args = dict(engine=engine, model=model, project_id="p")
            for count, operator in enumerate(("", "http://image-face-fusion-control:8080/mcp",
                                              "https://remote.invalid/mcp", "http://unknown:8080/mcp"), 1):
                monkeypatch.setenv("FACEFUSION_OPERATOR_MCP_URL", operator)
                full = call("image.edit", **args, source_artifact_id=ids[0], prompt="secret",
                            reference_artifact_ids=ids[1:count + 1])
                expected = channel._request.call_args
                result = call("image.edit", **args, reference_count=count)
                assert "face_lock_internal" not in full["basis"]
                assert result["basis"] == full["basis"] | {"face_lock_internal": count in (1, 2)}
                assert result["status"] == ("unknown" if engine == "codex" else "estimated")
                assert result["items"] == full["items"]
                assert channel._request.call_args == expected
            assert channel._request.call_count == (0 if engine == "codex" else 16)
            auth.assert_called_with(server.authority_client, "p", None, require_write=True, quote=True)
            for bad in [True, 0, 5, None, 2.0, "1"]:
                assert "error" in call("image.edit", **args, reference_count=bad)
            for change in [dict(prompt="secret"), dict(source_artifact_id=ids[0]), dict(engine="grok"),
                           dict(model="unknown"), dict(project_id=""), dict(face_lock_internal=True)]:
                assert "error" in call("image.edit", **(args | change), reference_count=1)
            auth.side_effect = ValueError("denied")
            assert call("image.edit", **args, reference_count=1)["error"]["code"] == "project_access_denied"
            assert channel._request.call_count == (0 if engine == "codex" else 16)
            create.assert_not_called()
            channel.submit.assert_not_called()
    edit = next(t for t in server.IMAGE_TOOLS_SCHEMA if t["name"] == "image.edit")
    assert "reference_count" not in edit["inputSchema"]["properties"]


def test_archive_face_and_revoke_quote_validate_locators_without_accessing_media():
    fixed = "01990000-0000-7000-8000-000000000001"
    archive = dict(project_id="p", task_id="imgtask-" + "a" * 16, expected_sha256="b" * 64)
    face = dict(project_id="p", request_id="f" * 32)
    revoke = dict(project_id="p", import_id="imp_" + "c" * 32)
    original = dict(project_id="p", idempotency_key="private-key", sha256="d" * 64, source_version_id=fixed)
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}) as auth,
          patch.object(server, "tasks") as tasks, patch.object(server, "imports") as imports,
          patch.object(server, "_face_delivery") as delivery, patch("src.video_archive.publish") as publish):
        for tool, args, field in [
            ("image.archive_for_video", archive | {"project_id": ""}, "project_id"),
            ("image.archive_for_video", archive | {"task_id": "invalid"}, "task_id"),
            ("image.archive_for_video", archive | {"expected_sha256": "b" * 64 + "\n"}, "expected_sha256"),
            ("image.faceswap_status", face | {"request_id": "bad"}, "request_id"),
            ("image.import_delete", revoke | {"import_id": "bad"}, "import_id"),
            ("image.import_delete", revoke | {"sha256": "d" * 64}, "import_id"),
            ("image.import_delete", original | {"sha256": "bad"}, "sha256"),
            ("image.import_delete", original | {"source_version_id": "bad"}, "source_version_id"),
            ("image.import_delete", original | {"idempotency_key": ""}, "idempotency_key"),
            ("image.import", dict(project_id=" ", artifact_id="vfa1_" + fixed, purpose="source"), "project_id"),
        ]:
            error = call(tool, **args)["error"]
            assert error["code"] == "invalid_argument" and error["field"] == "arguments." + field
        auth.assert_not_called()
        for tool, args, write in [("image.archive_for_video", archive, True), ("image.faceswap_status", face, False),
                                  ("image.import_delete", revoke, True), ("image.import_delete", original, True)]:
            q = call(tool, **args)
            assert q["status"] == "free" and q["basis"] == {"count": 1}
            assert "private-key" not in json.dumps(q)
            auth.assert_called_once_with(server.authority_client, "p", None, require_write=write, quote=True)
            auth.reset_mock()
        auth.side_effect = ValueError("denied")
        assert call("image.archive_for_video", **archive)["error"]["code"] == "project_access_denied"
        assert not tasks.mock_calls and not imports.mock_calls
        delivery.assert_not_called()
        publish.assert_not_called()


def test_lookup_quote_requires_one_locator_without_querying_tasks():
    with patch.object(server, "authorize", return_value={"organization_id": "org"}) as auth, patch.object(server, "tasks") as tasks:
        for op in ("status", "result", "cancel", "wait"):
            tool = "image." + op
            assert call(tool)["error"]["code"] == "invalid_argument"
            assert call(tool, task_id="  ")["error"]["field"] == "arguments.task_id"
            assert call(tool, task_id="task")["status"] == "free"
        for args in ({"project_id": "p"}, {"idempotency_key": "key"},
                     {"project_id": "p", "idempotency_key": " "},
                     {"project_id": " ", "idempotency_key": "key"},
                     {"project_id": "p", "idempotency_key": "key", "task_id": "task"}):
            assert call("image.status", **args)["error"]["code"] == "invalid_argument"
        auth.assert_not_called()
        receipt = call("image.status", project_id="p", idempotency_key="private-key")
        assert receipt["status"] == "free" and "private-key" not in json.dumps(receipt)
        auth.assert_called_once()
        assert auth.call_args.kwargs["require_write"] is False
        assert not tasks.mock_calls


def test_flow_budget_model_absence_requires_valid_catalog_or_explicit_denial():
    import httpx
    from src.providers.google_flow import FlowChannel
    client = Mock()
    channel = FlowChannel("https://flow.invalid", "x" * 32, client)
    row = dict(operation="image.generate", model_id="other", unit="credits", aspect_ratio=["16:9"],
               reference_count=[0], upscale=["2k"])
    target = "nano3"

    def check():
        return call("image.create", engine="google-flow", model=target, project_id="p", prompt="private")

    binding = patch.object(server.queue_manager, "flow_channel", channel)

    def listing(*rows):
        return httpx.Response(200, json=dict(source="google-flow", models=rows))

    error = {"error": {"code": "capability_not_supported"}}
    expected = {"error": dict(error["error"], field="arguments.model")}
    with binding, patch.object(server, "authorize", return_value=dict(organization_id="org", user_id="user")):
        client.post.side_effect = [listing(row)]
        assert check() == expected
        for rows in ([], [row, row], [dict(row, unit="USD")], [dict(row, reference_count=[False])],
                     [dict(row, extra=True)], [dict(row, aspect_ratio=["16:9", "16:9"])],
                     [dict(row, upscale=[" "])]):
            client.post.side_effect = [listing(*rows)]
            assert check()["status"] == "unknown"
        # A matching model in a malformed listing cannot authorize a price lookup.
        match = dict(row, model_id=target)
        for rows in ([{k: v for k, v in match.items() if k != "upscale"}],
                     [dict(match, reference_count=[0, False])],
                     [dict(match, aspect_ratio=["16:9", "16:9"])],
                     [dict(match, upscale=[" "])], [dict(match, points=0)],
                     [match, dict(match, operation="other")], [match, dict(row, unit="USD")]):
            client.post.reset_mock()
            client.post.side_effect = [listing(*rows), httpx.Response(503)]
            result = check()
            assert result["status"] == "unknown" and result["items"][0]["amount"] is None
            assert client.post.call_count == 1
            assert client.post.call_args.kwargs["json"]["action"] == "list"
        current = listing(dict(row, model_id=target))
        client.post.side_effect = [current, httpx.Response(422, json=error)]
        assert check() == expected
        client.post.side_effect = [current, httpx.Response(422, json=dict(error, extra=True))]
        assert check()["status"] == "unknown"
        client.post.side_effect = [httpx.Response(403, json=error)]
        assert check() == {"error": {"code": "forbidden"}}
        assert all(c.args == ("https://flow.invalid/v1/budget",) for c in client.post.call_args_list)
        client.put.assert_not_called()
