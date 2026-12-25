"""Read a recorded TryOn edit directly from Station, never the Image library."""
import hashlib
import io
import json
import os
import re

import httpx
from PIL import Image

from .channel_authority import create_client
from .imports import MAX_IMAGE_BYTES, MAX_PIXELS, UUID7
from .providers.comfyui import new_uuid7


_FIELDS = {"project_id", "idempotency_key", "source_artifact_id", "reference_artifact_ids",
           "prompt", "model", "engine"}
_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


def _check(condition):
    if not condition:
        raise ValueError("tryon_input_unavailable")


def _config():
    urls = []
    for key in ("IMAGE_TRYON_URL", "IMAGE_ARTIFACT_SERVICE_URL"):
        url = httpx.URL(os.environ.get(key, ""))
        _check(url.host and not url.userinfo and not url.query and not url.fragment and url.path == "/"
               and (url.scheme == "https" or (url.scheme == "http" and url.host in ("127.0.0.1", "::1"))))
        urls.append(str(url).rstrip("/"))
    tokens = [os.environ.get(key, "") for key in ("IMAGE_TRYON_EXECUTION_TOKEN",
              "IMAGE_ARTIFACT_SERVICE_TOKEN", "IMAGE_ARTIFACT_PHOTO_TOKEN")]
    _check(len(set(tokens)) == 3 and all(len(v) >= 32 and not any(c.isspace() for c in v) for v in tokens))
    return (*urls, *tokens)


def configured():
    try:
        _config()
        return True
    except (ValueError, httpx.InvalidURL):
        return False


def is_edit(name, args):
    key = args.get("idempotency_key")
    if name != "image.edit" or not isinstance(key, str) or not key.startswith("tryon:"):
        return False
    _check(set(args) == _FIELDS and args["engine"] in ("gemini", "codex") and args["model"]
           and isinstance(args["reference_artifact_ids"], list) and 1 <= len(args["reference_artifact_ids"]) <= 4
           and all(isinstance(args[k], str) for k in _FIELDS - {"reference_artifact_ids"}))
    return True


def _body(client, base, headers, item, standard, private):
    fixed = item["artifact_id"]
    scope = item.get("scope")
    if scope:
        path = "/v2/artifacts/tryon-photos/" + fixed + "/content"
        headers = headers | {"Authorization": "Bearer " + private, "X-Consent-Id": scope["consent_id"],
                             "X-Deletion-Id": scope["deletion_id"]}
    else:
        ref = item["content_ref"]
        access = item["access"]
        path = "/v2/artifacts/" + ref["version_id"] + "/content?" + str(httpx.QueryParams({
            "store_id": ref["store_id"], "artifact_id": ref["artifact_id"], **access}))
        headers = headers | {"Authorization": "Bearer " + standard}
        del headers["X-Project-Id"]
    data = bytearray()
    with client.stream("GET", base + path, headers=headers | {"X-Request-Id": new_uuid7()},
                       follow_redirects=False, timeout=45) as response:
        _check(response.status_code == 200 and "content-encoding" not in response.headers)
        for part in response.iter_bytes():
            _check(len(data) + len(part) <= item["size"])
            data.extend(part)
    _check(len(data) == item["size"] and hashlib.sha256(data).hexdigest() == item["sha256"])
    with Image.open(io.BytesIO(data)) as image:
        _check(image.width * image.height <= MAX_PIXELS and image.format == _FORMATS[item["mime"]])
        image.load()
    return bytes(data)


def _proof(client, endpoint, headers, request, ids):
    request_id = new_uuid7()
    with client.stream("POST", endpoint + "/internal/tryon/authorize_edit",
                       headers=headers | {"X-Request-Id": request_id}, json=request,
                       follow_redirects=False, timeout=45) as response:
        _check(response.status_code == 200 and response.headers.get("X-Request-Id") == request_id
               and "content-encoding" not in response.headers)
        raw = bytearray()
        for part in response.iter_bytes():
            _check(len(raw) + len(part) <= 16384)
            raw.extend(part)
    def unique(pairs):
        _check(len(dict(pairs)) == len(pairs))
        return dict(pairs)

    reply = json.loads(raw, object_pairs_hook=unique)
    inputs = reply.pop("inputs")
    _check(reply == request and isinstance(inputs, list) and len(inputs) == len(ids))
    evidence = []
    for i, (item, fixed) in enumerate(zip(inputs, ids)):
        _check(item["artifact_id"] == fixed and item["mime"] in _FORMATS
               and type(item["size"]) is int and 0 < item["size"] <= MAX_IMAGE_BYTES
               and re.fullmatch("[a-f0-9]{64}", item["sha256"]))
        pin = {k: item[k] for k in ("artifact_id", "sha256", "size", "mime")}
        if "content_ref" in item:
            ref, access = item["content_ref"], item["access"]
            _check(set(item) == set(pin) | {"access", "content_ref"}
                   and set(ref) == {"store_id", "artifact_id", "version_id"}
                   and "vfa1_" + ref["version_id"] == fixed and set(access) == {"asset_id", "asset_version_id"}
                   and all(UUID7.fullmatch(v) for v in (*ref.values(), *access.values())))
            pin.update(content_ref=ref, access=access)
        else:
            _check(i == 0)
            if request["phase"] == "read":
                scope = item["scope"]
                _check(set(item) == set(pin) | {"scope"} and set(scope) == {"project_id", "consent_id", "deletion_id"}
                       and scope["project_id"] == request["project_id"] and all(UUID7.fullmatch(v) for v in scope.values()))
            else:
                _check(set(item) == set(pin))
        evidence.append(dict(pin, role="source" if not i else "reference"))
    return inputs, evidence


def _execute(client, project, params, phase):
    endpoint, base, token, standard, private = _config()
    actor = params["channel_authority"]
    args = {k: params[k] for k in ("prompt", "model", "source_artifact_id", "reference_artifact_ids")}
    args.update(project_id=project, idempotency_key=params["tryon_key"], engine=params["tryon_engine"])
    _check(is_edit("image.edit", args) and params["action"] == "edit" and phase in ("prepare", "read", "dispatch"))
    ids = [args["source_artifact_id"], *args["reference_artifact_ids"]]
    _check(len(ids) == len(set(ids)) and all(x.startswith("vfa1_") and UUID7.fullmatch(x[5:]) for x in ids))
    digest = hashlib.sha256(json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    headers = {"Authorization": "Bearer " + token, "Accept-Encoding": "identity",
               "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
               "X-Project-Id": project}
    request = dict(project_id=project, idempotency_key=args["idempotency_key"], request_sha256=digest, phase=phase)
    inputs, pins = _proof(client, endpoint, headers, request, ids)
    if phase == "prepare":
        return pins
    _check(pins == params["order_inputs"])
    if phase == "read":
        return [_body(client, base, headers, item, standard, private) for item in inputs]


def transfer(project, params, phase):
    try:
        with create_client() as client:
            return _execute(client, project, params, phase)
    except (KeyError, AttributeError, TypeError, ValueError, httpx.HTTPError, httpx.InvalidURL,
            OSError, Image.DecompressionBombError):
        raise ValueError("tryon_input_unavailable") from None
