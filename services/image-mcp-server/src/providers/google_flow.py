"""Project-scoped Flow calls and restart-safe publication of generated image bytes."""
import hashlib
import io
import os
import re
from uuid import UUID

import httpx
from PIL import Image
from ..execution_fields import check_pending
from .quote_identity import budget_token
from .channel import ImageChannel, ChannelRejected, ChannelUnavailable, decode_receipt
from .comfyui import new_uuid7


def valid_job_state(state, accepted):
    # A timeout is not a refusal. Only a definite receipt can close the order.
    if state in ("dispatching", "submission_unknown"):
        return accepted is None
    if state in ("pending", "rejected"):
        return accepted is False
    if state in ("running", "succeeded"):
        return accepted is True
    return state == "failed" and type(accepted) is bool


def completed_credits(result):
    """Read only a confirmed completion amount. A reservation is not a charge."""
    amount = result.get("credits")
    if (result.get("state") == "succeeded" and result.get("accepted") is True
            and result.get("reason_code") is None and type(amount) is int and 0 <= amount < 2**31):
        return amount
    return None


DEFAULT_FLOW_MODEL = "nano3"
MODELS = (DEFAULT_FLOW_MODEL,)
UPSCALES = ("2k", "4k")
RUNTIME = "google-flow-channel-v1"
MAX_BYTES = 48 << 20


def normalize(params):
    model = params.get("model") or MODELS[0]
    aspect = params.get("aspect_ratio") or "1:1"
    if model not in MODELS or aspect not in ("16:9", "9:16", "1:1"):
        raise ValueError("capability_not_supported")
    if not isinstance(params.get("prompt"), str) or not 0 < len(params["prompt"].strip()) <= 5000:
        raise ValueError("invalid_prompt")
    allowed = {"model", "prompt", "aspect_ratio", "action", "reference_images",
               "reference_artifact_ids", "source_artifact_id", "resolution", "quality", "background", "upscale",
               "channel_account_id"}
    if not params.get("size"):
        params = {k: v for k, v in params.items() if k != "size"}
    if any(key not in allowed and val is not None for key,val in params.items()):
        raise ValueError("unsupported_parameter")
    if params.get("resolution") or params.get("quality") or params.get("background") not in (None,"auto"):
        raise ValueError("unsupported_parameter")
    if params.get("action") not in ("generate","edit"):
        raise ValueError("unsupported_parameter")
    refs = [params["source_artifact_id"]] if params.get("source_artifact_id") else []
    for key in ("reference_images", "reference_artifact_ids"):
        values = params.get(key) or []
        if not isinstance(values,list):
            raise ValueError("invalid_reference")
        refs.extend(values)
    if len(refs)>3 or any(not isinstance(ref,str) or not re.fullmatch(r"art-[0-9a-f]{16}", ref) for ref in refs):
        raise ValueError("invalid_reference")
    result = dict(model=model, prompt=params["prompt"], aspect_ratio=aspect, action=params["action"],
                  reference_artifact_ids=refs)
    if params.get("upscale") is not None:
        up = params["upscale"]
        if not isinstance(up, str) or up.lower() not in UPSCALES:
            raise ValueError("unsupported_upscale")
        result["upscale"] = up.lower()
    if params.get("channel_account_id") is not None:
        acct_id = params["channel_account_id"]
        if not isinstance(acct_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", acct_id):
            raise ValueError("invalid_channel_account_id")
        result["channel_account_id"] = acct_id
    return result


def image_info(data, mime, digest):
    if not 0 < len(data) <= MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("image_integrity_failed")
    with Image.open(io.BytesIO(data)) as image:
        if mime not in {"image/png","image/jpeg","image/webp"} or Image.MIME.get(image.format) != mime or image.width*image.height>40_000_000:
            raise ValueError("invalid_image")
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.size


def catalog_excludes(rows, operation, model):
    """Only a complete, unambiguous Flow listing can establish absence."""
    dimensions = dict(aspect_ratio=str, reference_count=int, upscale=str)
    fields = {"operation", "unit", "model_id", *dimensions}
    option = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:+-]{0,159}")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or row.keys() != fields
                or row.get("operation") != operation
                or row.get("unit") != "credits"):
            return False
        name = row.get("model_id")
        if (not isinstance(name, str) or not option.fullmatch(name) or name in seen):
            return False
        seen.add(name)
        for key, kind in dimensions.items():
            values = row.get(key)
            if (not isinstance(values, list) or (not values and key != "upscale")
                    or any(type(v) is not kind for v in values)
                    or len(set(values)) != len(values)
                    or (kind is str and not all(option.fullmatch(v) for v in values))
                    or (kind is int and min(values) < 0)):
                return False
    return bool(seen) and model not in seen


class FlowChannel(ImageChannel):
    def headers(self, project, actor):
        return {"Authorization":"Bearer "+self.token,"X-User-Id":actor["user_id"],
                "X-Organization-Id":actor["organization_id"],"X-Project-Id":project,"X-Project-Write":"true"}

    def budget_request(self, project, actor, data):
        try:
            headers = self.headers(project, actor)
            headers["Authorization"] = "Bearer " + budget_token("google-flow", self.token)
            headers["X-Caller-Id"] = "image-mcp"
            reply = self.client.post(self.endpoint + "/v1/budget", headers=headers,
                                     json=data, timeout=3, follow_redirects=False)
            if reply.status_code in (401, 403):
                raise ChannelRejected("authorization_required" if reply.status_code == 401 else "forbidden")
            if (data["action"] == "quote" and reply.status_code == 422
                    and decode_receipt(reply.content) == {"error": {"code": "capability_not_supported"}}):
                raise ChannelRejected("capability_not_supported")
            if reply.status_code != 200:
                raise ChannelUnavailable("channel_unavailable")
            return decode_receipt(reply.content)
        except (httpx.HTTPError, ValueError):
            raise ChannelUnavailable("channel_unavailable") from None

    def check(self, project, actor, params):
        headers = self.headers(project,actor)
        try:
            models = self.client.get(self.endpoint + "/v1/models", headers=headers).raise_for_status().json()
        except (httpx.HTTPError, ValueError):
            raise ValueError("channel_discovery_unavailable") from None
        if params["model"] not in models["models"]["image"]:
            raise ValueError("capability_not_supported")

    def cleanup_unknown(self, project, actor, operation_ids=None):
        headers = self.headers(project, actor)
        payload = {} if operation_ids is None else {"operation_ids": list(operation_ids)}
        resp = self.client.post(self.endpoint + "/v1/calls/cleanup-unknown", headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()

    def execute(self, manager, job, recovery=False):
        tasks = manager.tasks
        with manager._task_lock(job.task_id):
            rec = tasks.get(job.task_id)
            if rec.status != "running":
                return
            saved = job.params["channel_authority"]
            actor = manager.google_authorize(job.project_id,saved)
            if actor != saved:
                raise ValueError("channel_authority_mismatch")
            headers = self.headers(job.project_id,actor)
            if recovery or rec.phase:
                response = self.client.get(self.endpoint+"/v1/calls/by-idempotency/"+job.task_id,headers=headers)
            else:
                check_pending(job.params, rec.request_params)
                args = {"prompt":job.params["prompt"],"aspect":job.params["aspect_ratio"]}
                refs = []
                for ref in job.params["reference_artifact_ids"]:
                    asset = manager.artifacts.get(ref,job.project_id)
                    raw = manager.artifacts.content_path(asset).read_bytes()
                    if len(raw) != asset.size_bytes or asset.project_id != job.project_id:
                        raise ValueError("invalid_reference")
                    image_info(raw,asset.media_type,asset.sha256)
                    receipt = self.client.put(self.endpoint+"/v1/inputs", headers=headers | {
                        "Content-Type":asset.media_type, "X-Content-SHA256":asset.sha256},content=raw).raise_for_status().json()
                    if receipt.get("sha256") != asset.sha256 or receipt.get("size") != len(raw):
                        raise ValueError("input_receipt_mismatch")
                    refs.append(asset.sha256)
                if refs:
                    args["reference_images"] = refs
                if job.params.get("upscale"):
                    args["upscale"] = job.params["upscale"]
                payload = dict(idempotency_key=job.task_id,model=job.params["model"],capability="image",parameters=args)
                if job.params.get("channel_account_id"):
                    payload["channel_account_id"] = job.params["channel_account_id"]
                if not tasks.flow_intent(job.task_id):
                    return
                response = self.client.post(self.endpoint+"/v1/calls",headers=headers,json=payload)
            response.raise_for_status()
            result = decode_receipt(response.content)
            cid = result.get("call_id")
            if result.get("request_id") != job.task_id or not isinstance(cid,str) or not re.fullmatch("[a-f0-9]{32}",cid):
                raise ChannelUnavailable("invalid_channel_response")
            if (result.get("model", job.params["model"]) != job.params["model"]
                    or result.get("capability", "image") != "image"
                    or "accepted" not in result or not valid_job_state(result.get("state"), result["accepted"])):
                raise ChannelUnavailable("invalid_channel_response")
            if rec.phase == "collecting" and result["state"] != "succeeded":
                raise ChannelUnavailable("invalid_channel_response")
            tasks.flow_call(job.task_id, cid)
            if result["state"] in ("failed","rejected"):
                tasks.update_status(job.task_id,"failed",phase="failed",error="channel_rejected")
                return
            if result.get("accepted") is not True or result["state"] != "succeeded":
                phase = "submission_unknown" if result.get("accepted") is None else "channel_running"
                tasks.update_status(job.task_id,"running",phase=phase)
                return
            tasks.update_status(job.task_id,"running",phase="collecting")
            from ..order_media import cached, preserve
            saved_images = cached(tasks, job.task_id, cid) if rec.order_id else []
            if saved_images:
                data, mime = saved_images[0]
                digest = hashlib.sha256(data).hexdigest()
            else:
                with self.client.stream("GET",self.endpoint+"/v1/calls/"+cid+"/result",headers=headers) as resp:
                    resp.raise_for_status()
                    mime = resp.headers.get("content-type","").split(";")[0]
                    digest = resp.headers.get("X-Content-SHA256")
                    raw = bytearray()
                    for chunk in resp.iter_bytes():
                        if len(raw)+len(chunk)>MAX_BYTES:
                            raise ValueError("invalid_image")
                        raw.extend(chunk)
                data = bytes(raw)
            width,height = image_info(data,mime,digest)
            if rec.order_id and not saved_images:
                preserve(tasks, job.task_id, cid, 0, 1, data, mime)
            a,b = map(int,job.params["aspect_ratio"].split(":"))
            if not rec.order_id and abs((width / height) - (a / b)) / (a / b) > 0.05:
                raise ValueError("image_aspect_mismatch")
            ref = self.publish(tasks,job,cid,actor,data,mime,digest)
            meta = {"engine":"google-flow","channel_call_id":cid,"content_ref":ref,"task_id":job.task_id,
                    "width":width,"height":height,"credits":completed_credits(result)}
            from ..order_media import derivative
            meta.update(derivative(job.params, width, height))
            if result.get("upscale_status"):
                meta["upscale_status"] = result["upscale_status"]
                meta["upscale_target"] = result.get("upscale_target")
            artifact = manager.artifacts.create_from_bytes(project_id=job.project_id,
                artifact_id="art-"+hashlib.sha256(job.task_id.encode()).hexdigest()[:16],
                filename=job.task_id+"."+mime.split("/")[1],data=data,media_type=mime,
                metadata=meta)
            tasks.pin_station_output(rec, actor, 0, digest, len(data), mime, ref)
            if tasks.record_task_output(task_id=job.task_id, project_id=job.project_id, output_index=0,
                    artifact_id=artifact.artifact_id, channel_call_id=cid, sha256=digest, media_type=mime,
                    width=width, height=height, size_bytes=len(data)):
                tasks.update_status(job.task_id, "completed", artifact_id=artifact.artifact_id,
                                    phase="completed", error="", expected_status="running")

    def publish(self,tasks,job,cid,actor,data,mime,digest):
        url = os.environ.get("IMAGE_ARTIFACT_SERVICE_URL","").rstrip("/")
        token = os.environ.get("IMAGE_ARTIFACT_SERVICE_TOKEN","")
        if not url or not token:
            raise ValueError("artifact_service_unavailable")
        headers = {"Authorization":"Bearer "+token,"X-User-Id":actor["user_id"],"X-Organization-Id":actor["organization_id"]}
        def request(method,path,**kwargs):
            return self.client.request(method,url+path,headers=headers | {"X-Request-Id":new_uuid7()} |
                kwargs.pop("headers",{}),follow_redirects=False,**kwargs).raise_for_status()
        source = dict(kind="task_output",service_id="image",project_id=job.project_id,run_id=job.task_id,task_id=str(UUID(cid)))
        task = tasks.get(job.task_id)
        source["run_id"] = task.order_id or job.task_id
        write_id, upload_id = tasks.flow_upload(job.task_id,cid,digest)
        if not upload_id:
            from ..order_media import prepare_original
            path, body = prepare_original(task, 0, dict(write_id=write_id, source=source,
                                         sha256=digest, size=len(data), mime=mime))
            receipt = request("POST", path, json=body).json()
            upload_id = str(UUID(receipt["upload_id"]))
            tasks.flow_upload(job.task_id,cid,digest,upload_id)
        from ..order_media import commit_channel_output
        version = commit_channel_output(self.client, tasks, job.task_id, 0, source["task_id"], upload_id,
                                        digest, data, mime, url, headers)
        expected = dict(source=source,sha256=digest,size=len(data),mime=mime,
                        organization_id=actor["organization_id"],created_by=actor["user_id"])
        if any(version.get(k)!=v for k,v in expected.items()):
            raise ValueError("artifact_receipt_mismatch")
        ref = {k:str(UUID(version[k])) for k in ("artifact_id","store_id","version_id")}
        if os.environ.get("IMAGE_ARTIFACT_VERIFY_READBACK", "").strip() == "1":
            path = url + "/v2/artifacts/media/vfa1_" + ref["version_id"] + "/content"
            with self.client.stream("GET", path, headers=headers | {
                    "X-Project-Id": job.project_id, "X-Request-Id": new_uuid7()}, follow_redirects=False) as response:
                response.raise_for_status()
                offset = 0
                for chunk in response.iter_bytes(chunk_size=65536):
                    if data[offset:offset + len(chunk)] != chunk:
                        raise ValueError("artifact_readback_mismatch")
                    offset += len(chunk)
                if offset != len(data):
                    raise ValueError("artifact_readback_mismatch")
        return ref
