"""Authenticated metadata only. Pricing stays in Image."""
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import os
import re
from urllib.parse import urlsplit

import httpx

CONTEXT = ContextVar("photocraft_binding", default=None)
OUTPUTS = {
    "photocraft.document.inspect": 0,
    "photocraft.operation.get": 0,
    "photocraft.portrait_retouch": 3,
    "photocraft.color_grade": 3,
    "photocraft.apply_sfx_makeup": 3,
    "photocraft.add_atmosphere": 3,
    "photocraft.composite_patch": 3,
    "photocraft.export_review": 3,
}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def quote(client, actor, tool, arguments):
    failure = {"error": {"code": "dependency_unavailable"}}
    if tool not in OUTPUTS:
        return {"error": {"code": "tool_not_found"}}
    if not actor or not actor.get("user_id") or not actor.get("organization_id"):
        return {"error": {"code": "access_denied"}}
    rid, version = CONTEXT.get() or ("", "")
    base = os.getenv("IMAGE_PHOTOCRAFT_SPEC_URL", "").rstrip("/")
    token = os.getenv("IMAGE_PHOTOCRAFT_SPEC_TOKEN", "")
    try:
        url = urlsplit(base)
        if (not rid or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
                or url.scheme != "https" or not url.hostname or url.username is not None
                or url.path or url.query or url.fragment or len(token) < 32 or token.split() != [token]):
            return failure
        headers = {"Authorization": "Bearer " + token, "X-Request-Id": rid,
                   "X-Organization-Id": actor["organization_id"], "X-User-Id": actor["user_id"],
                   "X-PhotoCraft-Version": version, "Accept-Encoding": "identity"}
        body = json.dumps({"tool": tool, "arguments": arguments}, allow_nan=False,
                          ensure_ascii=False, separators=(",", ":")).encode()
        if len(body) > 65536:
            return {"error": {"code": "invalid_argument"}}
        headers["Content-Type"] = "application/json"
        with client.stream("POST", base + "/internal/v1/photocraft/operation-spec",
                           headers=headers, content=body, timeout=10, follow_redirects=False) as response:
            if response.status_code in (400, 403, 404, 409, 413):
                return {"error": {"code": {400: "invalid_argument", 403: "access_denied",
                        404: "not_found", 409: "conflict", 413: "input_too_large"}[response.status_code]}}
            if (response.status_code != 200 or response.headers.get("X-Request-Id") != rid
                    or response.headers.get("X-PhotoCraft-Version") != version):
                return failure
            raw = bytearray()
            for chunk in response.iter_bytes():
                raw.extend(chunk)
                if len(raw) > 2048:
                    return failure
        data = json.loads(raw, object_pairs_hook=_unique)
        if (not isinstance(data, dict) or data.get("operation") != tool.split(".", 1)[1]
                or type(data.get("output_count")) is not int or data["output_count"] != OUTPUTS[tool]
                or data.get("execution_source") not in ("internal", "unknown")):
            return failure
        free = data.pop("execution_source") == "internal"
        keys = data.keys() - {"operation", "output_count"}
        if tool == "photocraft.operation.get":
            if keys:
                return failure
        elif (keys not in ({"size_bytes"}, {"size_bytes", "width", "height"})
              or any(type(data[k]) is not int or data[k] < int(k != "size_bytes") for k in keys)
              or ("crop_box" in arguments or "roi_box" in arguments) and "width" not in keys):
            return failure
    except (ValueError, httpx.HTTPError, RecursionError):
        return failure
    return {"tool": tool, "estimated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "basis": dict(data, count=1), "status": "free" if free else "unknown", "points": None,
            "items": [] if free else [{"source": "photocraft", "amount": None, "unit": None}],
            "reason": None if free else "execution_source_unknown"}
