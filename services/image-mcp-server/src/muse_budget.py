"""Only the private Muse price endpoint receives these credentials."""
import os
import re

import httpx

ENDPOINT = "http://muse-channel.verdantflare-app.svc.cluster.local:8000/v1/budget"


def quote(result, actor, project, args):
    basis = result["basis"]
    basis["engine"] = "muse"
    result.update(status="unknown", reason="estimate_unavailable", points=None,
                  items=[dict(source="muse", amount=None, unit=None)])
    token = os.getenv("MUSE_IMAGE_BUDGET_TOKEN", "")
    if (len(token) < 32 or not project or not isinstance(actor, dict)
            or not actor.get("organization_id") or not actor.get("user_id")):
        return result
    model = args.get("model") or "muse-image-2"
    if model != "muse-image-2":
        return result
    operation = "image.edit" if result["tool"] == "image.edit" else "image.generate"
    if result["tool"] not in ("image.edit", "image.create", "image.generate", "image.create_set"):
        return result
    spec = dict(reference_count=basis["reference_count"])
    for k in ("width", "height", "size", "aspect_ratio", "resolution"):
        if k in args:
            v = args[k]
            if k in ("width", "height"):
                if type(v) is not int or v < 1:
                    return result
            elif not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:+-]{0,159}", v):
                return result
            spec[k] = v
    count = basis.get("count", 1)
    headers = {"Authorization": "Bearer " + token, "X-Caller-Id": "image-mcp",
               "X-Organization-Id": actor["organization_id"], "X-User-Id": actor["user_id"],
               "X-Project-Id": project}

    def read(action, **fields):
        response = client.post(ENDPOINT, json=dict(action=action, operation=operation, **fields))
        if response.status_code != 200:
            return {}
        value = response.json()
        return value if isinstance(value, dict) and value.get("source") == "muse" else {}

    try:
        with httpx.Client(headers=headers, timeout=3, follow_redirects=False, trust_env=False) as client:
            rows = read("list").get("models")
            if not isinstance(rows, list) or not any(
                    isinstance(row, dict) and row.get("operation") == operation and row.get("model_id") == model
                    and row.get("unit", False) is None and all(k not in row or isinstance(row[k], list)
                    and v in row[k] for k, v in spec.items()) for row in rows):
                return result
            value = read("quote", model_id=model, count=count, spec=spec)
    except (httpx.HTTPError, ValueError, OSError):
        return result
    if (value.get("model_id") == model and value.get("operation") == operation
            and type(value.get("count")) is int and value["count"] == count
            and value.get("unit", False) is None and value.get("amount", False) is None
            and value.get("status") == "unknown" and value.get("reason") == "rate_unknown"):
        result["reason"] = "rate_unknown"
    return result
