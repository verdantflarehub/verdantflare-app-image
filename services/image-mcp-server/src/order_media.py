"""Immutable source evidence for channel edits and derived images."""
import hashlib
import io

from PIL import Image

from .artifacts import ArtifactNotFound


def pin_inputs(store, project_id, params):
    source = params.get("source_artifact_id")
    mask = params.get("mask_artifact_id")
    if params.get("action") == "inpaint" and not (source and mask):
        raise ValueError("mask_and_source_required")
    inputs = [("source", source), ("mask", mask)]
    for key in ("reference_artifact_ids", "reference_images"):
        inputs.extend(("reference", key_id) for key_id in params.get(key) or [])
    inputs.extend(("style", entry["artifact_id"]) for entry in params.get("style_references") or [])
    evidence = []
    seen = set()
    for role, key in inputs:
        if not key or (role, key) in seen:
            continue
        seen.add((role, key))
        try:
            asset = store.get(key, project_id)
            data = store.content_path(asset).read_bytes()
        except (OSError, ArtifactNotFound):
            raise ValueError("source_unavailable") from None
        if (asset.project_id != project_id or asset.size_bytes != len(data)
                or hashlib.sha256(data).hexdigest() != asset.sha256):
            raise ValueError("source_integrity_failed")
        item = dict(role=role, artifact_id=key, sha256=asset.sha256, size=asset.size_bytes)
        ref = asset.metadata.get("content_ref")
        if ref:
            item["content_ref"] = {k: ref[k] for k in ("store_id", "artifact_id", "version_id")}
        if role in ("source", "mask") or (params.get("upscale") and not evidence):
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                item.update(width=image.width, height=image.height)
        if role == "mask" and (not source or (item["width"], item["height"]) !=
                               (evidence[0]["width"], evidence[0]["height"])):
            raise ValueError("mask_size_mismatch")
        evidence.append(item)
    return evidence


def derivative(params, width, height):
    sources = params.get("order_inputs") or []
    if not sources and not params.get("upscale"):
        return {}
    result = {"inputs": sources, "width": width, "height": height}
    if params.get("scale") or params.get("upscale"):
        source = sources[0] if sources else {}
        scale = params.get("scale")
        result.update(target=scale or params.get("order_upscale_target", params.get("upscale")))
        if source.get("width") and source.get("height"):
            result.update(scale_x=width/source["width"], scale_y=height/source["height"])
            if scale:
                result["scale_matches"] = width == source["width"]*scale and height == source["height"]*scale
    return {"derivation": result}


def prepare_original(task, index, body):
    if not task.order_id:
        return "/v2/artifacts/uploads", body
    turn = (task.request_params.get("order_set") or {}).get("index")
    output_id = f"{turn}:{index}" if turn else str(index)
    body["source"]["run_id"] = task.order_id
    return "/v2/artifacts/generation-originals", {"upload": body, "output_id": output_id}


def publish_original(tasks, task, index, data, mime, digest):
    """Preserve the exact provider bytes under the order and output designation."""
    import os
    import uuid
    from .channel_authority import create_client
    from .providers.comfyui import new_uuid7
    url = os.environ.get("IMAGE_ARTIFACT_SERVICE_URL", "").rstrip("/")
    token = os.environ.get("IMAGE_ARTIFACT_SERVICE_TOKEN", "")
    if not task.order_id:
        return None
    if not url or not token:
        raise ValueError("artifact_service_unavailable")
    actor = task.request_params["channel_authority"]
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("original_conflict")
    pinned = tasks.station_output(task, actor, index)
    if pinned:
        if (pinned["sha256"], pinned["size"], pinned["mime"]) != (digest, len(data), mime):
            raise ValueError("original_conflict")
        ref = pinned["content_ref"]
        headers = {"Authorization": "Bearer "+token, "X-Project-Id": task.project_id,
                   "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
                   "X-Request-Id": new_uuid7()}
        with create_client(45) as client:
            version = client.post(url+"/v2/artifacts/media/resolve", headers=headers, follow_redirects=False,
                                  json=dict(project_id=task.project_id, artifact_id="vfa1_"+ref["version_id"])
                                  ).raise_for_status().json()
        expected = dict(**ref, sha256=digest, size=len(data), mime=mime, created_by=actor["user_id"],
                        organization_id=actor["organization_id"])
        source = version.get("source") or {}
        if (any(version.get(k) != v for k, v in expected.items()) or source.get("run_id") != task.order_id
                or source.get("project_id") != task.project_id or source.get("service_id") != "image"):
            raise ValueError("artifact_receipt_mismatch")
        return ref
    with tasks._get_conn() as db:
        db.execute("INSERT OR IGNORE INTO image_originals(task_id,idx,sha256,write_id) VALUES(?,?,?,?)",
                   (task.task_id, index, digest, new_uuid7()))
        row = db.execute("SELECT * FROM image_originals WHERE task_id=? AND idx=?", (task.task_id, index)).fetchone()
    if row["sha256"] != digest:
        raise ValueError("original_conflict")
    source = dict(kind="task_output", service_id="image", project_id=task.project_id,
                  run_id=task.order_id, task_id=row["write_id"])
    headers = {"Authorization": "Bearer "+token, "X-User-Id": actor["user_id"],
               "X-Organization-Id": actor["organization_id"]}
    with create_client(120) as client:
        def request(method, path, **kwargs):
            return client.request(method, url+path, headers={**headers, "X-Request-Id": new_uuid7(),
                                  **kwargs.pop("headers", {})}, follow_redirects=False, **kwargs)
        upload_id = row["upload_id"]
        if not upload_id:
            path, body = prepare_original(task, index, dict(write_id=row["write_id"], source=source,
                                                         sha256=digest, size=len(data), mime=mime))
            upload_id = str(uuid.UUID(request("POST", path, json=body).raise_for_status().json()["upload_id"]))
            with tasks._get_conn() as db:
                db.execute("UPDATE image_originals SET upload_id=? WHERE task_id=? AND idx=?",
                           (upload_id, task.task_id, index))
        path = "/v2/artifacts/uploads/" + upload_id
        state = request("GET", path).raise_for_status().json()["state"]
        if state not in {"prepared", "committed"}:
            raise ValueError("invalid_upload_state")
        committed = None
        if state == "prepared" and row["put_started"]:
            reply = request("POST", path+"/commit")
            if reply.status_code != 409 or reply.json().get("code") != "CONTENT_NOT_READY":
                committed = reply.raise_for_status()
        if state == "prepared" and committed is None:
            with tasks._get_conn() as db:
                db.execute("UPDATE image_originals SET put_started=1 WHERE task_id=? AND idx=?", (task.task_id, index))
            request("PUT", path+"/content", content=data, headers={"Content-Type": mime}).raise_for_status()
        version = (committed or request("POST", path+"/commit")).raise_for_status().json()
        expected = dict(source=source, size=len(data), sha256=digest, mime=mime,
                        organization_id=actor["organization_id"], created_by=actor["user_id"])
        if any(version.get(k) != v for k, v in expected.items()):
            raise ValueError("artifact_receipt_mismatch")
        ref = {k: str(uuid.UUID(version[k])) for k in ("store_id", "artifact_id", "version_id")}
        tasks.pin_station_output(task, actor, index, digest, len(data), mime, ref)
        return ref


def original_path(tasks, task_id, index, digest):
    directory = tasks.db_path.parent / "image-originals"
    if directory.is_symlink():
        raise ValueError("invalid_original_path")
    key = hashlib.sha256(f"{task_id}:{index}:{digest}".encode()).hexdigest()
    return directory / key


def preserve(tasks, task_id, call_id, index, total, data, mime):
    import os
    import tempfile
    digest = hashlib.sha256(data).hexdigest()
    path = original_path(tasks, task_id, index, digest)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("invalid_original")
    with tasks._get_conn() as db:
        db.execute("INSERT OR IGNORE INTO image_original_cache VALUES(?,?,?,?,?,?)",
                   (task_id, index, call_id, digest, mime, total))
        row = db.execute("SELECT * FROM image_original_cache WHERE task_id=? AND idx=?",
                         (task_id, index)).fetchone()
        if tuple(row) != (task_id, index, call_id, digest, mime, total):
            raise ValueError("original_conflict")


def cached(tasks, task_id, call_id, index=None):
    with tasks._get_conn() as db:
        rows = db.execute("SELECT * FROM image_original_cache WHERE task_id=? ORDER BY idx", (task_id,)).fetchall()
    if not rows or (index is None and len(rows) != rows[0]["total"]):
        return []
    result = []
    for row in rows:
        if index is not None and row["idx"] != index:
            continue
        path = original_path(tasks, task_id, row["idx"], row["sha256"])
        if row["call_id"] != call_id or path.is_symlink():
            raise ValueError("original_conflict")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("original_integrity_failed")
        result.append((data, row["mime"]))
    return result
