from unittest.mock import Mock, patch

from src import muse_budget


def test_private_budget_never_sends_material_or_crosses_domains():
    actor = dict(user_id="member", organization_id="org")
    model = "muse-image-2"
    row = dict(model_id=model, operation="image.generate", unit=None)
    reply = dict(row, source="muse", count=2, status="unknown", amount=None, reason="rate_unknown")
    args = dict(model=model, prompt="private", size="1024x1024", reference_artifact_ids=["private"])
    basis = dict(count=2, reference_count=1, size="1024x1024")
    result = dict(tool="image.create_set", basis=basis)
    with patch.dict(muse_budget.os.environ, {"MUSE_IMAGE_BUDGET_TOKEN": "x" * 32}), patch.object(
            muse_budget.httpx, "Client") as constructor:
        client = constructor.return_value.__enter__.return_value
        def response(value):
            return muse_budget.httpx.Response(200, json=value)
        catalog = dict(source="muse", models=[row])
        client.post.side_effect = [response(x) for x in (catalog, reply, catalog, dict(reply, source="apimart"),
                                                        dict(catalog, models=[]))]
        assert muse_budget.quote(result, actor, "p", args)["reason"] == "rate_unknown"
        first, second = client.post.call_args_list
        assert first.kwargs["json"] == dict(action="list", operation=row["operation"])
        assert second.kwargs["json"] == dict(action="quote", model_id=model, count=2,
            operation=row["operation"], spec=dict(reference_count=1, size="1024x1024"))
        assert constructor.call_args.kwargs["headers"]["X-Caller-Id"] == "image-mcp"
        assert muse_budget.quote(result, actor, "p", args)["reason"] == "estimate_unavailable"
        empty = muse_budget.quote(result, actor, "p", args)
        assert empty["status"] == "unknown" and empty["reason"] == "budget_catalog_empty"
        assert empty["items"] == [dict(source="muse", amount=None, unit=None)]
        assert empty["points"] is None
        assert client.post.call_count == 5
        assert all(call.args == (muse_budget.ENDPOINT,) for call in client.post.call_args_list)

        # A grant can change after list. Do not treat a refusal as an unpriced quote.
        error = {"error": {"code": "capability_not_supported"}}
        for status, body in [(422, error), (503, error), (422, dict(error, extra=True)),
                             (422, {"error": {"code": "invalid_argument"}})]:
            client.post.reset_mock()
            client.post.side_effect = [response(catalog), muse_budget.httpx.Response(
                status, json=body, request=muse_budget.httpx.Request("POST", muse_budget.ENDPOINT))]
            answer = muse_budget.quote(result, actor, "p", args)
            if status == 422 and body == error:
                assert answer == {"error": {"code": "capability_not_supported", "field": "arguments.model"}}
            else:
                assert answer["reason"] == "estimate_unavailable"
            assert client.post.call_count == 2

        for status, code in [(401, "authorization_required"), (403, "forbidden")]:
            denied = muse_budget.httpx.Response(status, text="private",
                request=muse_budget.httpx.Request("POST", muse_budget.ENDPOINT))
            for prefix in ([], [response(catalog)]):
                client.post.reset_mock()
                client.post.side_effect = [*prefix, denied]
                assert muse_budget.quote(result, actor, "p", args) == {"error": {"code": code}}
                assert client.post.call_count == len(prefix) + 1
        for rows in ([row, row], [dict(row, reference_count=[True])]):
            client.post.reset_mock()
            client.post.side_effect = [response(dict(catalog, models=rows))]
            assert muse_budget.quote(result, actor, "p", args)["reason"] == "estimate_unavailable"
            client.post.assert_called_once()
        for extra in (dict(items=[]), dict(points=0), dict(balance=9)):
            client.post.side_effect = [response(catalog), response(dict(reply, **extra))]
            assert muse_budget.quote(result, actor, "p", args)["reason"] == "estimate_unavailable"
        duplicate = response(reply).content.replace(b'"amount":', b'"amount":"5","amount":')
        client.post.side_effect = [response(catalog), muse_budget.httpx.Response(200, content=duplicate)]
        assert muse_budget.quote(result, actor, "p", args)["reason"] == "estimate_unavailable"


def test_muse_quote_preserves_requested_specs_without_other_engine_defaults():
    import asyncio
    import json
    from src import server

    args = dict(project_id="p", prompt="private", engine="muse")
    fixed = "vfa1_00000000-0000-7000-8000-000000000001"
    with (patch.object(server, "authorize", return_value={"organization_id": "org"}),
          patch.object(server, "_channel_for_engine") as provider):
        def quote(tool, **params):
            request = dict(args, **params)
            if tool == "image.create_set":
                request["prompts"] = [request.pop("prompt"), "another"]
            result = asyncio.run(server.mcp.call_tool(
                "image.budget", {"tool": tool, "arguments": request})).structured_content
            assert result["status"] == "unknown" and result["points"] is None
            assert fixed not in json.dumps(result) and "private" not in json.dumps(result)
            return result["basis"]

        base = dict(count=1, engine="muse", action="generate", reference_count=0)
        assert quote("image.create") == base
        assert quote("image.create", model="muse-image-2", aspect_ratio="9:16") == dict(
            base, model="muse-image-2", aspect_ratio="9:16")
        assert quote("image.edit", source_artifact_id=fixed, model="muse-image-2") == dict(
            base, action="edit", model="muse-image-2")
        assert quote("image.edit", source_artifact_id=fixed,
                     reference_artifact_ids=[fixed[:-1] + "2"]) == dict(base, action="edit", reference_count=1)
        assert quote("image.create_set", model="muse-image-2") == dict(base, count=2, model="muse-image-2")
        assert not provider.mock_calls
