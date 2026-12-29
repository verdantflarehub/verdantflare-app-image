"""Midjourney membership channel. Recovery never submits or changes channels."""
import base64
from datetime import datetime, timezone, timedelta
import hashlib
import io
from PIL import Image
import json
import os
import re
from urllib.parse import quote

import httpx

from ..execution_fields import check_pending
from .channel import ImageChannel, ChannelUnavailable, decode_receipt
from .google_flow import image_info
from .apimart import LOCAL_STYLE_ID, normalize_apimart_params

RUNTIME = "midjourney-channel-v1"
# Only reasons returned before the channel inserts a call (drain or account selection).
PRE_ADMISSION_REASONS = frozenset({
    "no_available_account", "draining", "speed_not_allowed", "human_operating",
    "manual", "softban", "cloudflare_challenge", "authorization_required",
    "submission_unknown", "proxy_unavailable", "browser_unavailable", "rate_limited",
})
DEFAULT_MIDJOURNEY_MODEL = "midjourney-v9"
CAPABILITY_PREFIX_BY_MODEL = {
    "midjourney-v9": "mj.v9.",
    "midjourney-v8.2": "mj.v8_2.",
    "midjourney-niji-8": "mj.niji_8.",
}


def validation_config(raw=None):
    """Canonicalize the closed, integer/string-only validation schema (RFC 8785)."""
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError("duplicate key")
                result[key] = value
            return result
        cfg = json.loads(raw if raw is not None else os.getenv("IMAGE_CHANNEL_FIRST_VALIDATION_JSON", ""),
                         object_pairs_hook=pairs)
        if set(cfg) != {"capabilities", "projectIds", "maxCalls", "expiresAt", "speed"}:
            return {}, ""
        if type(cfg["maxCalls"]) is float and cfg["maxCalls"].is_integer():
            cfg["maxCalls"] = int(cfg["maxCalls"])
        if type(cfg["maxCalls"]) is not int or not 0 < cfg["maxCalls"] <= 9007199254740991 or cfg["speed"] not in ("relax", "fast"):
            return {}, ""
        for field in ("capabilities", "projectIds"):
            if not isinstance(cfg[field], list) or not cfg[field] or any(not isinstance(v, str) or not v for v in cfg[field]):
                return {}, ""
        expiry = datetime.fromisoformat(cfg["expiresAt"].replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        if not now < expiry <= now + timedelta(days=7):
            return {}, ""
        canonical = json.dumps(cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return cfg, hashlib.sha256(canonical).hexdigest()
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError):
        return {}, ""


def selection_ids(p):
    src = p.get("source_artifact_id")
    mask = p.get("mask_artifact_id")
    refs = p.get("reference_artifact_ids") or []
    if not src or not isinstance(mask, str) or not mask.strip() or len(refs) != 1:
        raise ValueError("selection_requires_source_mask_reference")
    ids = [src, mask.strip(), refs[0]]
    if len(set(ids)) != 3:
        raise ValueError("selection_inputs_must_differ")
    return ids


def selection_hashes(store, project, p):
    hashes = []
    for i, aid in enumerate(selection_ids(p)):
        art = store.get(aid, project)
        data = store.content_path(art).read_bytes()
        if hashlib.sha256(data).hexdigest() != art.sha256:
            raise ValueError("source_integrity_failed")
        hashes.append(art.sha256)
        with Image.open(io.BytesIO(data)) as img:
            if img.getexif().get(274, 1) != 1 or img.width * img.height > 64 * 1024 * 1024:
                raise ValueError("invalid_image_orientation_or_size")
            if i == 0:
                if img.format not in ("PNG", "JPEG"):
                    raise ValueError("invalid_selection_source")
                size = img.size
            elif i == 1:
                if img.format != "PNG" or img.mode != "L" or img.size != size or "transparency" in img.info:
                    raise ValueError("invalid_selection_mask")
                hist = img.histogram()
                if not hist[0] or not hist[255] or sum(hist[1:255]):
                    raise ValueError("invalid_selection_mask")
    if len(set(hashes)) != 3:
        raise ValueError("selection_inputs_must_differ")
    return hashes


class ImageWeightError(ValueError):
    """Safe to return to the caller without exposing request contents."""


def image_weight_schema(cap):
    return (cap.get("parameter_schema") or {}).get("properties", {}).get("iw")


def budget_models(rows, operation):
    """Only a complete operation-specific list can establish model absence."""
    models = set()
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"model_id", "operation", "unit", "speed", "stealth"}
                or row["operation"] != operation or row["unit"] != "gpu_minutes"):
            return None
        model, speeds, stealth = row["model_id"], row["speed"], row["stealth"]
        if (not isinstance(model, str) or model not in CAPABILITY_PREFIX_BY_MODEL or model in models
                or (operation == "image.inpaint" and model != "midjourney-v8.2")
                or (operation == "image.edit" and model == "midjourney-v9")
                or not isinstance(speeds, list) or not speeds
                or any(speed not in ("fast", "relax", "turbo") for speed in speeds)
                or len(set(speeds)) != len(speeds)
                or not isinstance(stealth, list) or len(stealth) != 2
                or any(type(flag) is not bool for flag in stealth) or stealth[0] == stealth[1]):
            return None
        models.add(model)
    return models


def normalize(params, *, style_id_pattern=LOCAL_STYLE_ID):
    p = dict(params)
    if p.get("action") not in ("generate", "edit", "inpaint") or p.get("upscale") is not None:
        raise ValueError("capability_not_supported")
    select = p["action"] == "inpaint"
    mask = p.pop("mask_artifact_id", None)
    if not select and mask is not None:
        raise ValueError("unsupported_parameter")
    allowed = {
        "model", "prompt", "action", "speed", "aspect_ratio", "hd", "raw", "thinking",
        "seed", "iw", "stylize", "chaos", "weird", "sref", "sw", "negative_prompt",
        "personalize", "stealth", "source_artifact_id", "reference_artifact_ids",
        "resolution", "quality", "channel_account_id",
        "resubmit_of", "style_references", "edit_add",
    }
    if any(k not in allowed and v not in (None, "", [], "auto") for k, v in p.items()):
        raise ValueError("unsupported_parameter")
    p = {k: v for k, v in p.items() if k in allowed and v is not None}
    p.pop("resolution", None)
    p.pop("quality", None)
    if p.get("stealth") is not None and not isinstance(p["stealth"], bool):
        raise ValueError("unsupported_parameter")
    if "source_artifact_id" in p:
        if not isinstance(p["source_artifact_id"], str):
            raise ValueError("unsupported_parameter")
        src_id = p["source_artifact_id"].strip()
        if src_id:
            p["source_artifact_id"] = src_id
        else:
            p.pop("source_artifact_id", None)
    if "reference_artifact_ids" in p:
        raw_refs = p["reference_artifact_ids"]
        if not isinstance(raw_refs, (list, tuple)) or any(not isinstance(x, str) for x in raw_refs):
            raise ValueError("unsupported_parameter")
        clean_refs = [x.strip() for x in raw_refs if x.strip()]
        if clean_refs:
            p["reference_artifact_ids"] = clean_refs
        else:
            p.pop("reference_artifact_ids", None)
    input_ids = list(dict.fromkeys(
        x for x in [p.get("source_artifact_id"), *(p.get("reference_artifact_ids") or [])]
        if isinstance(x, str) and x
    ))
    if len(input_ids) > 4:
        raise ValueError("unsupported_parameter")
    if p["action"] == "edit" and not input_ids:
        raise ValueError("source_artifact_required")
    explicit_speed = p.get("speed") is not None
    if not p.get("model"):
        p["model"] = "midjourney-v8.2" if p["action"] in ("edit", "inpaint") else DEFAULT_MIDJOURNEY_MODEL
    if "iw" in p:
        if p["model"] != "midjourney-v9" or p["action"] != "generate":
            raise ImageWeightError("midjourney iw requires V9 generation")
        if type(p["iw"]) not in (int, float) or not 0 <= p["iw"] <= 3:
            raise ImageWeightError("midjourney iw must be a number between 0 and 3")
        if not input_ids:
            raise ImageWeightError("midjourney iw requires an image prompt (reference_artifact_ids)")
    if select:
        if p["model"] != "midjourney-v8.2" or p.get("style_references"):
            raise ValueError("capability_not_supported")
        # Share only common edit flag validation. APIMart never receives this request.
        p["action"] = "edit"
    if p.get("edit_add") and (select or p["action"] != "edit" or p["model"] != "midjourney-v8.2"
                              or not p.get("source_artifact_id") or len(input_ids) != 2
                              or len(p.get("reference_artifact_ids", [])) != 1 or p.get("style_references")):
        raise ValueError("invalid_edit_reference")
    p = normalize_apimart_params(p, style_id_pattern=style_id_pattern)
    if select:
        p.update(action="inpaint", mask_artifact_id=mask)
        p["mask_artifact_id"] = selection_ids(p)[1]
    if not explicit_speed:
        p.pop("speed", None)
    account = p.get("channel_account_id")
    if account is not None and (not isinstance(account, str) or not re.fullmatch(r"default|acct_[0-9a-f]{8}", account)):
        raise ValueError("invalid_channel_account_id")
    prefix = CAPABILITY_PREFIX_BY_MODEL.get(p["model"])
    if not prefix:
        raise ValueError("capability_not_supported")
    p["capability_id"] = prefix + p["action"]
    return p


def _submit_rejection(response):
    try:
        payload = decode_receipt(response.content)
    except ChannelUnavailable:
        return None
    if (type(payload.get("schema_version")) is not int or payload["schema_version"] != 1
            or any(k in payload for k in ("account_id", "accepted", "call_id", "state"))):
        return None
    error = payload.get("error")
    if not isinstance(error, dict) or not isinstance(error.get("code"), str):
        return None
    code, reason = error["code"], error.get("reason")
    if code == "idempotency_conflict" or reason == "idempotency_conflict":
        return None
    if 400 <= response.status_code < 500 and response.status_code != 408:
        return reason if isinstance(reason, str) and reason else code
    if (response.status_code == 503 and code == "channel_unavailable"
            and isinstance(reason, str) and reason in PRE_ADMISSION_REASONS):
        return reason
    return None


class MidjourneyChannel(ImageChannel):
    first_validation_status = "first_validation_mismatch"
    catalog = None

    def headers(self, actor):
        return {"Authorization": "Bearer " + self.token, "X-Caller-Id": "image-mcp",
                "X-Organization-Id": actor["organization_id"]}

    def document(self, actor):
        self.first_validation_status = "first_validation_mismatch"
        self.catalog = None
        value = self._request("GET", "/v1/capabilities", actor["organization_id"], timeout=3)
        if value.get("schema_version") != 1 or value.get("channel_id") != "midjourney" or not isinstance(value.get("capabilities"), list):
            raise ChannelUnavailable("invalid_channel_capabilities")
        _, digest = validation_config()
        self.first_validation_status = "matched" if digest and value.get("first_validation_digest") == digest else "first_validation_mismatch"
        self.catalog = value
        return value

    def capabilities(self):
        organization = os.getenv("IMAGE_MIDJOURNEY_ORGANIZATION_ID", "")
        if not organization:
            self.catalog = None
            self.first_validation_status = "first_validation_mismatch"
            raise ChannelUnavailable("verified_organization_required")
        return self.document({"organization_id": organization})

    def check(self, project, actor, params):
        value = self.document(actor)
        cap = next((c for c in value["capabilities"] if c.get("capability_id") == params["capability_id"] and c.get("model_id") == params["model"]), {})
        if params.get("iw") is not None and not image_weight_schema(cap):
            raise ImageWeightError("midjourney channel does not advertise iw support for V9 generation")
        if params.get("action") == "inpaint" and cap.get("operation") != "image.inpaint":
            raise ValueError("capability_not_supported")
        if cap.get("execution_state") == "enabled":
            return
        cfg, digest = validation_config()
        if (cap.get("execution_state") != "adapter_connected_unverified" or not digest
                or value.get("first_validation_digest") != digest or project not in cfg["projectIds"]
                or params["capability_id"] not in cfg["capabilities"]
                or (params.get("speed") is not None and params["speed"] != cfg["speed"])):
            raise ValueError("capability_not_supported")
        params.update(validation_run=True, first_validation_digest=digest, validation_max_calls=cfg["maxCalls"])

    @staticmethod
    def status(value):
        state, accepted = value.get("state"), value.get("accepted")
        if ("error" in value or type(value.get("schema_version")) is not int or value["schema_version"] != 1
                or "accepted" not in value or (accepted is not None and type(accepted) is not bool)
                or not isinstance(value.get("call_id"), str) or not re.fullmatch(r"call_[0-9a-f]+", value["call_id"])
                or not isinstance(value.get("account_id"), str) or not value["account_id"].strip()
                or type(value.get("account_pinned", False)) is not bool):
            raise ChannelUnavailable("invalid_channel_response")
        if state == "queued":
            valid = accepted is not True
        elif state in ("submitting", "acceptance_unknown"):
            valid = accepted is None
        elif state in ("running", "succeeded"):
            valid = accepted is True
        elif state == "failed":
            valid = accepted is not None
        else:
            valid = state in ("canceled", "cancelled", "rejected") and accepted is False
        if not valid:
            raise ChannelUnavailable("invalid_channel_response")
        return value

    def execute(self, manager, job, recovery=False):
        tasks = manager.tasks
        with manager._task_lock(job.task_id):
            rec = tasks.get(job.task_id)
            if rec.status != "running":
                return
            actor = manager.google_authorize(job.project_id, job.params["channel_authority"])
            if actor != job.params["channel_authority"]:
                raise ValueError("channel_authority_mismatch")
            headers = self.headers(actor)
            if recovery or rec.phase:
                response = self.client.get(self.endpoint + "/v1/calls/by-idempotency/" + quote(job.task_id, safe=""), headers=headers)
            else:
                check_pending(job.params, rec.request_params)
                params = dict(job.params)
                raw_input_ids = [params.get("source_artifact_id"), *(params.get("reference_artifact_ids") or [])]
                input_ids = list(dict.fromkeys(
                    aid.strip() for aid in raw_input_ids if isinstance(aid, str) and aid.strip()
                ))
                if len(input_ids) > 4:
                    raise ValueError("unsupported_parameter")
                if params.get("action") == "edit" and not input_ids:
                    raise ValueError("source_artifact_required")
                select = params["action"] == "inpaint"
                if select:
                    input_ids = selection_ids(params)
                inputs = []
                for idx, artifact_id in enumerate(input_ids):
                    art = manager.artifacts.get(artifact_id, job.project_id)
                    data = manager.artifacts.content_path(art).read_bytes()
                    if hashlib.sha256(data).hexdigest() != art.sha256:
                        raise ValueError("source_integrity_failed")
                    role = "source" if (idx == 0 and params.get("action") == "edit") else "image_prompt"
                    if select:
                        if art.sha256 != params["selection_hashes"][idx]:
                            raise ValueError("source_integrity_failed")
                        role = ("source", "mask", "image_prompt")[idx]
                    inputs.append({
                        "role": role,
                        "ordinal": idx,
                        "mime": art.media_type,
                        "bytes": base64.b64encode(data).decode("ascii"),
                    })
                styles = params.get("style_references", [])
                for ref in styles:
                    art = manager.artifacts.get(ref["artifact_id"], job.project_id)
                    data = manager.artifacts.content_path(art).read_bytes()
                    if hashlib.sha256(data).hexdigest() != art.sha256:
                        raise ValueError("source_integrity_failed")
                    inputs.append({"role": "style", "ordinal": len(inputs), "mime": art.media_type,
                                   "bytes": base64.b64encode(data).decode("ascii")})
                self.check(job.project_id, actor, params)
                parameters = {
                    k: params[k]
                    for k in ("prompt", "speed", "iw", "stylize", "chaos", "weird", "seed", "hd", "raw", "thinking", "stealth")
                    if params.get(k) is not None
                }
                if styles:
                    parameters["style_weights"] = [ref["weight"] for ref in styles]
                for str_key in ("sref", "personalize"):
                    val = params.get(str_key)
                    if isinstance(val, str) and val:
                        parameters[str_key] = val
                if params.get("negative_prompt"):
                    parameters["no"] = params["negative_prompt"]
                if params.get("sw") is not None:
                    parameters["sw"] = params["sw"]
                if params.get("aspect_ratio"):
                    parameters["ar"] = params["aspect_ratio"]
                if params.get("action") in ("edit", "inpaint"):
                    parameters["mode"] = "edit_add" if params.get("edit_add") else params["action"]
                payload = dict(organization_id=actor["organization_id"], project_id=job.project_id,
                               user_id=actor["user_id"], domain_task_id=job.task_id, idempotency_key=job.task_id,
                               capability_id=params["capability_id"], model_id=params["model"], inputs=inputs,
                               parameters=parameters)
                for key in ("channel_account_id", "validation_run", "first_validation_digest", "resubmit_of"):
                    if params.get(key) is not None:
                        payload[key] = params[key]
                if not tasks.midjourney_intent(job.task_id, params):
                    return
                response = self.client.post(self.endpoint + "/v1/calls", headers=headers, json=payload)
                if response.status_code != 200:
                    # Only a structured rejection from the authenticated endpoint
                    # proves non-admission; transport failures keep the submit fence.
                    reason = _submit_rejection(response)
                    if reason:
                        tasks.midjourney_rejected(job.task_id)
                        tasks.update_status(job.task_id, "failed", phase="failed", error=reason, expected_status="running")
                        return
            response.raise_for_status()
            if response.status_code != 200:
                raise ChannelUnavailable("invalid_channel_response")
            value = self.status(decode_receipt(response.content))
            if rec.phase == "collecting" and value["state"] != "succeeded":
                raise ChannelUnavailable("invalid_channel_response")
            requested = rec.request_params.get("channel_account_id")
            if (requested and (requested != value["account_id"] or value.get("account_pinned") is False)) or (
                    rec.request_params.get("account_locked") and rec.request_params.get("account_id") != value["account_id"]):
                raise ChannelUnavailable("channel_account_mismatch")
            tasks.flow_call(job.task_id, value["call_id"])
            # The channel may reassign an unpinned queued call before claiming it.
            # Both queued and submitting can have a null acceptance flag.
            locked = bool(requested or value.get("account_pinned") or value["state"] != "queued")
            tasks.midjourney_account(job.task_id, value["account_id"], locked=locked)
            if value["state"] in ("failed", "canceled", "cancelled", "rejected"):
                tasks.update_status(job.task_id, "failed", phase="failed", error=value.get("reason_code") or "channel_rejected")
                return
            if value["state"] != "succeeded" or value["accepted"] is not True:
                if value["state"] == "acceptance_unknown":
                    next_phase = "submission_unknown"
                elif value["state"] == "queued":
                    next_phase = "channel_queued"
                else:
                    next_phase = "channel_running"
                tasks.update_status(
                    job.task_id,
                    "running",
                    phase=next_phase,
                    reset_execution_started=(rec.phase == "channel_queued" and next_phase == "channel_running"),
                )
                return
            tasks.update_status(job.task_id, "running", phase="collecting")
            outputs = value.get("outputs")
            if not isinstance(outputs, list) or len(outputs) != 4 or [o.get("index") for o in outputs] != [1, 2, 3, 4]:
                raise ChannelUnavailable("invalid_channel_outputs")
            try:
                tasks.channel_outputs_prepare(job.task_id, value["call_id"], outputs)
            except ValueError as exc:
                tasks.update_status(job.task_id, "failed", phase="failed", error=str(exc))
                return
            for output in outputs:
                index = output["index"] - 1
                receipt = tasks.channel_output_prepare(job.task_id, value["call_id"], index, output)
                if receipt["state"] == "committed":
                    continue
                from ..order_media import cached, preserve
                saved = cached(tasks, job.task_id, value["call_id"], index) if rec.order_id else []
                if saved:
                    data, mime = saved[0]
                    width, height = image_info(data, mime, output["sha256"])
                else:
                    with self.client.stream("GET", self.endpoint + "/v1/calls/" + value["call_id"] + "/result", params={"index": index + 1}, headers=headers) as result:
                        if result.status_code != 200:
                            result.read()
                            try:
                                reason = result.json().get("error", {}).get("reason")
                            except ValueError:
                                reason = None
                            if reason in ("output_missing", "output_expired"):
                                rows = tasks.channel_outputs(job.task_id)
                                tasks.update_status(job.task_id, "failed", phase="failed", error="artifact_partial:" + json.dumps({"committed": [r["candidate_index"] for r in rows if r["state"] == "committed"], "missing": [i for i in range(4) if not any(r["candidate_index"] == i and r["state"] == "committed" for r in rows)]}))
                                return
                            result.raise_for_status()
                        raw = bytearray()
                        for chunk in result.iter_bytes():
                            raw.extend(chunk)
                            if len(raw) > 20 << 20:
                                raise ValueError("invalid_image")
                        data = bytes(raw)
                        if result.headers.get("X-Content-SHA256") != output["sha256"]:
                            raise ValueError("artifact_identity_mismatch")
                        width, height = image_info(data, output["mime"], output["sha256"])
                        if (width, height) != (output["width"], output["height"]):
                            raise ValueError("artifact_identity_mismatch")
                    if rec.order_id:
                        preserve(tasks, job.task_id, value["call_id"], index, 4, data, output["mime"])
                ref = self.publish(tasks, job, actor, receipt, data)
                aid = "art-" + hashlib.sha256((job.task_id + ":" + str(index)).encode()).hexdigest()[:16]
                from ..order_media import derivative
                manager.artifacts.create_from_bytes(project_id=job.project_id, artifact_id=aid,
                    filename=aid + "." + output["mime"].split("/")[1], data=data, media_type=output["mime"],
                    metadata=dict(engine="midjourney", content_ref=ref, channel_call_id=value["call_id"],
                                  candidate_index=index, channel_index=index + 1, sha256=output["sha256"],
                                  primary_task_id=job.task_id, width=width, height=height,
                                  **derivative(job.params, width, height)))
                tasks.pin_station_output(rec, actor, index, output["sha256"], len(data), output["mime"], ref)
                if not tasks.record_task_output(task_id=job.task_id, project_id=job.project_id, output_index=index,
                        artifact_id=aid, channel_call_id=value["call_id"], sha256=output["sha256"],
                        media_type=output["mime"], width=width, height=height, size_bytes=len(data)):
                    return
                tasks.channel_output_commit(job.task_id, index, aid, ref)
            tasks.channel_outputs_complete(job.task_id, 4)

    def publish(self, tasks, job, actor, receipt, data):
        url = os.getenv("IMAGE_ARTIFACT_SERVICE_URL", "").rstrip("/")
        token = os.getenv("IMAGE_ARTIFACT_SERVICE_TOKEN", "")
        if not url or not token:
            raise ValueError("artifact_service_unavailable")
        from .comfyui import new_uuid7
        from uuid import UUID
        headers = {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"]}
        source = dict(kind="task_output", service_id="image", project_id=job.project_id,
                      run_id=tasks.get(job.task_id).order_id or job.task_id, task_id=receipt["write_id"])
        def request(method, path, **kwargs):
            return self.client.request(method, url + path, headers=headers | {"X-Request-Id": new_uuid7()} | kwargs.pop("headers", {}), follow_redirects=False, **kwargs)
        upload = receipt["upload_id"]
        if upload:
            state = request("GET", "/v2/artifacts/uploads/" + upload)
            if state.status_code in (404, 410):
                upload = None
            else:
                state.raise_for_status()
        if not upload:
            from ..order_media import prepare_original
            path, body = prepare_original(tasks.get(job.task_id), receipt["candidate_index"],
                dict(write_id=receipt["write_id"], source=source, sha256=receipt["sha256"],
                     size=len(data), mime=receipt["mime"]))
            prepared = request("POST", path, json=body).raise_for_status().json()
            upload = str(UUID(prepared["upload_id"]))
            tasks.channel_output_uploaded(job.task_id, receipt["candidate_index"], upload)
        from ..order_media import commit_channel_output
        version = commit_channel_output(self.client, tasks, job.task_id, receipt["candidate_index"],
                                        receipt["write_id"], upload, receipt["sha256"], data,
                                        receipt["mime"], url, headers)
        expected = dict(source=source, sha256=receipt["sha256"], size=len(data), mime=receipt["mime"],
                        organization_id=actor["organization_id"], created_by=actor["user_id"])
        if any(version.get(k) != v for k, v in expected.items()):
            raise ValueError("artifact_receipt_mismatch")
        return {k: str(UUID(version[k])) for k in ("artifact_id", "store_id", "version_id")}

    def delete_outputs(self, manager, task):
        if task.order_id:
            raise ValueError("generation_order_retained")
        actor = manager.google_authorize(task.project_id, task.request_params["channel_authority"])
        if actor != task.request_params["channel_authority"]:
            raise ValueError("channel_authority_mismatch")
        url, token = os.getenv("IMAGE_ARTIFACT_SERVICE_URL", "").rstrip("/"), os.getenv("IMAGE_ARTIFACT_SERVICE_TOKEN", "")
        if not url or not token:
            raise ValueError("artifact_service_unavailable")
        from .comfyui import new_uuid7
        for row in reversed(manager.tasks.channel_outputs(task.task_id)):
            if not row["content_ref"]:
                if row["upload_id"]:
                    raise ValueError("artifact_reconciliation_required")
                continue
            ref = json.loads(row["content_ref"])
            response = self.client.delete(url + "/v2/artifacts/" + ref["version_id"],
                params={"store_id": ref["store_id"], "artifact_id": ref["artifact_id"]},
                headers={"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                         "X-Organization-Id": actor["organization_id"], "X-Request-Id": new_uuid7()}, follow_redirects=False)
            if response.status_code not in (404, 410):
                response.raise_for_status()
            manager.artifacts.remove_local(row["artifact_id"], task.project_id)
