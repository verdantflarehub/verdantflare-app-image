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
        assert muse_budget.quote(result, actor, "p", args)["status"] == "unknown"
        assert client.post.call_count == 5
        assert all(call.args == (muse_budget.ENDPOINT,) for call in client.post.call_args_list)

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
