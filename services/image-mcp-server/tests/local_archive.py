"""Station transport substitute for local worker tests. Never contacts a provider."""
import hashlib
import json
import os
from unittest.mock import patch

import httpx

from src.providers.comfyui import new_uuid7


def install_station(case, actor=None):
    actor = actor or {"user_id": new_uuid7(), "organization_id": new_uuid7()}
    versions = {}
    case.local_puts = []
    case.drop_put = False

    def station(request):
        case.assertEqual(request.headers["X-User-Id"], actor["user_id"])
        case.assertEqual(request.headers["X-Organization-Id"], actor["organization_id"])
        if request.url.path in ("/v2/artifacts/uploads", "/v2/artifacts/generation-originals"):
            payload = json.loads(request.content)
            payload = payload.get("upload", payload)
            uid = new_uuid7()
            versions[uid] = dict(**payload, store_id=new_uuid7(), artifact_id=new_uuid7(),
                                 version_id=new_uuid7(), created_by=actor["user_id"],
                                 organization_id=actor["organization_id"])
            return httpx.Response(200, json=dict(upload_id=uid))
        if request.method == "GET":
            return httpx.Response(200, json=dict(state="prepared"))
        if request.url.path == "/v2/artifacts/media/resolve":
            fixed = json.loads(request.content)["artifact_id"]
            return httpx.Response(200, json=next(v for v in versions.values() if "vfa1_"+v["version_id"] == fixed))
        version = versions[request.url.path.split("/")[-2]]
        if request.method == "PUT":
            case.local_puts.append(request.read())
            case.assertEqual(hashlib.sha256(request.content).hexdigest(), version["sha256"])
            if case.drop_put:
                raise httpx.ReadError("response lost")
            return httpx.Response(200)
        case.assertTrue(request.url.path.endswith("/commit"))
        return httpx.Response(200, json=version)

    case.enterContext(patch.dict(os.environ, IMAGE_ARTIFACT_SERVICE_URL="https://station.test",
                                 IMAGE_ARTIFACT_SERVICE_TOKEN="t"*40))
    case.enterContext(patch("src.channel_authority.create_client",
                            side_effect=lambda timeout: httpx.Client(transport=httpx.MockTransport(station))))
    return actor
