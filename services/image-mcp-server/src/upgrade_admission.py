import asyncio
import hmac
import json
import os
import uuid

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

UPGRADE_ADMISSION_PROTOCOL = 2


async def internal_upgrade_drain(request: Request) -> Response:
    token = os.environ.get("IMAGE_UPGRADE_DRAIN_TOKEN", "").strip()
    if not token or not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 1024:
            return JSONResponse({"error": "request_too_large"}, status_code=413)
        body.extend(chunk)
    try:
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("invalid_upgrade_request")
        version = data.get("schema_version")
        if type(version) is not int or version != UPGRADE_ADMISSION_PROTOCOL:
            return JSONResponse({"error": "unsupported_upgrade_protocol"}, status_code=409)
        operation = data["operation_id"]
        action = data["action"]
        if set(data) != {"schema_version", "operation_id", "action"} or str(uuid.UUID(operation)) != operation or action not in ("drain", "release"):
            raise ValueError("invalid_upgrade_request")
    except (ValueError, TypeError, KeyError, AttributeError):
        return JSONResponse({"error": "invalid_upgrade_request"}, status_code=400)
    result = await asyncio.to_thread(request.app.state.tasks.upgrade_admission, operation, release=action == "release")
    return JSONResponse({"schema_version": UPGRADE_ADMISSION_PROTOCOL, "operation_id": operation, **result})
