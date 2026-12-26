"""Explicit, same-project MOSS publication. Reads of image.result never write."""
import hashlib
import os
import re
import threading

from .providers.comfyui import is_uuid7, new_uuid7

MAX_BYTES = 32 * 1024 * 1024
REF_KEYS = ("store_id", "artifact_id", "version_id")


def _uuid(value):
    if not is_uuid7(value) or value != value.strip():
        raise ValueError("image_archive_mismatch")
    return value


_locks = [threading.Lock() for _ in range(64)]


def publish(client, tasks, artifacts, task, expected_sha256, actor, recheck):
    # The queue and explicit recovery may race in the same worker.
    with _locks[hash(task.task_id) % len(_locks)]:
        return _publish(client, tasks, artifacts, task, expected_sha256, actor, recheck)


def registered_moss_result(client, tasks, task, actor, recheck):
    pinned = tasks.station_output(task, actor, 0)
    digest = pinned["sha256"] if pinned else tasks.committed_moss_digest(actor, task)
    if not digest:
        raise ValueError("original_receipt_required")
    verified = _publish(client, tasks, None, task, digest, actor, recheck, read_only=True)
    slot = dict(index=0, sha256=verified["sha256"], size_bytes=verified["size"],
                media_type=verified["media_type"], station_receipt={"artifact_id": verified["artifact_id"]},
                artifact_id=verified["artifact_id"])
    return dict(task_id=task.task_id, project_id=task.project_id, status="completed",
                engine=task.engine, outputs=[slot], received_count=1, available_count=1, **slot)


def _publish(client, tasks, artifacts, task, expected_sha256, actor, recheck, *, read_only=False):
    pending = task.status == "running" and task.phase == "archive_pending"
    if (task.engine != "moss-image" or (task.status != "completed" and not pending)
            or not re.fullmatch(r"imgtask-[0-9a-f]{16}", task.task_id)
            or not re.fullmatch(r"art-[0-9a-f]{16}", task.artifact_id or "")):
        raise ValueError("image_archive_requires_completed_moss")
    owner = task.request_params.get("channel_authority") or {}
    if any(owner.get(k) and owner[k] != actor[k] for k in ("user_id", "organization_id")):
        raise ValueError("project_access_denied")
    recheck()
    saved = tasks.archived_moss_ref(actor, task, expected_sha256)
    pinned = tasks.station_output(task, actor, 0)
    if pinned:
        if pinned["sha256"] != expected_sha256 or (saved and saved != pinned["content_ref"]):
            raise ValueError("image_archive_mismatch")
        saved = pinned["content_ref"]

    def receipt(ref, filename, size, mime):
        return dict(status="archived", project_id=task.project_id, image_task_id=task.task_id,
                    image_artifact_id=task.artifact_id, source_content_ref=ref,
                    artifact_id="vfa1_" + _uuid(ref.get("version_id")),
                    filename=filename, sha256=expected_sha256, size=size, media_type=mime)

    url = os.environ.get("IMAGE_ARTIFACT_SERVICE_URL", "").rstrip("/")
    token = os.environ.get("IMAGE_ARTIFACT_SERVICE_TOKEN", "")
    if not url or not token:
        raise ValueError("image_archive_unavailable")
    source = dict(kind="task_output", service_id="image", project_id=task.project_id, run_id=task.task_id)
    if saved:
        headers = {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                   "X-Organization-Id": actor["organization_id"], "X-Project-Id": task.project_id,
                   "X-Request-Id": new_uuid7()}
        fixed = "vfa1_" + _uuid(saved.get("version_id"))
        version = client.post(url + "/v2/artifacts/media/resolve", headers=headers,
                              json=dict(project_id=task.project_id, artifact_id=fixed),
                              follow_redirects=False, timeout=45).raise_for_status().json()
        expected = dict(source=source, organization_id=actor["organization_id"],
                        created_by=actor["user_id"], sha256=expected_sha256,
                        **{k: _uuid(saved.get(k)) for k in REF_KEYS})
        extensions = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
        if (not isinstance(version, dict) or any(version.get(k) != v for k, v in expected.items())
                or type(version.get("size")) is not int or not 0 < version["size"] <= MAX_BYTES
                or version.get("mime") not in extensions
                or pinned and any(version[k] != pinned[k] for k in ("mime", "size"))):
            raise ValueError("image_archive_mismatch")
        recheck()
        filename = (pinned or {}).get("filename") or "moss-" + task.task_id + extensions[version["mime"]]
        if not pinned:
            tasks.pin_station_output(task, actor, 0, expected_sha256, version["size"], version["mime"],
                                     saved, filename)
        return receipt(saved, filename, version["size"], version["mime"])

    if read_only:
        raise ValueError("original_receipt_required")
    asset = artifacts.get(task.artifact_id, task.project_id)
    if (asset.artifact_id != task.artifact_id or asset.project_id != task.project_id
            or asset.metadata.get("task_id") != task.task_id
            or asset.metadata.get("engine") != "moss-image"
            or asset.sha256 != expected_sha256 or not 0 < asset.size_bytes <= MAX_BYTES
            or asset.media_type not in {"image/png", "image/jpeg", "image/webp"}
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", asset.filename)):
        raise ValueError("image_archive_mismatch")
    path = artifacts.content_path(asset)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != asset.size_bytes:
        raise ValueError("image_archive_mismatch")
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != asset.sha256:
            raise ValueError("image_archive_mismatch")

    def request(method, suffix, *, probe=False, **kwargs):
        headers = {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                   "X-Organization-Id": actor["organization_id"], "X-Request-Id": new_uuid7()}
        headers.update(kwargs.pop("headers", {}))
        response = client.request(method, url + "/v2/artifacts/uploads" + suffix,
                                  headers=headers, follow_redirects=False, timeout=45, **kwargs)
        if probe and response.status_code == 409 and response.json().get("code") == "CONTENT_NOT_READY":
            return None
        response.raise_for_status()
        if method != "PUT":
            obj = response.json()
            if not isinstance(obj, dict):
                raise ValueError("image_archive_mismatch")
            return obj

    write_id = tasks.moss_archive_write_id(actor, task, asset.sha256)
    upload = request("POST", "", json=dict(write_id=write_id, source=source, sha256=asset.sha256,
                                            size=asset.size_bytes, mime=asset.media_type))
    suffix = "/" + _uuid(upload.get("upload_id"))
    if upload.get("state") not in {"prepared", "committed"}:
        raise ValueError("image_archive_mismatch")
    first = tasks.mark_moss_attempt(write_id, upload["upload_id"], _uuid(upload.get("artifact_id")),
                                    _uuid(upload.get("version_id")))
    recheck()
    version = None
    if upload["state"] == "prepared":
        if not first:
            version = request("POST", suffix + "/commit", probe=True)
        if version is None:
            recheck()
            with path.open("rb") as raw:
                request("PUT", suffix + "/content", content=raw, headers={
                    "Content-Type": asset.media_type, "Content-Length": str(asset.size_bytes)})
    recheck()
    if version is None:
        version = request("POST", suffix + "/commit")
    expected = dict(source=source, sha256=asset.sha256, size=asset.size_bytes, mime=asset.media_type,
                    artifact_id=_uuid(upload.get("artifact_id")), version_id=_uuid(upload.get("version_id")),
                    organization_id=actor["organization_id"], created_by=actor["user_id"])
    if any(version.get(k) != v for k, v in expected.items()):
        raise ValueError("image_archive_mismatch")
    ref = {k: _uuid(version.get(k)) for k in REF_KEYS}
    recheck()
    tasks.commit_moss_archive(write_id, ref)
    tasks.pin_station_output(task, actor, 0, asset.sha256, asset.size_bytes, asset.media_type, ref, asset.filename)
    return receipt(ref, asset.filename, asset.size_bytes, asset.media_type)
