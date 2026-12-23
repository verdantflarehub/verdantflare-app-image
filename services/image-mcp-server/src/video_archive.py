"""Explicit, same-project MOSS publication. Reads of image.result never write."""
import hashlib
import os
import re

from .providers.comfyui import is_uuid7, new_uuid7

MAX_BYTES = 32 * 1024 * 1024
REF_KEYS = ("store_id", "artifact_id", "version_id")


def _uuid(value):
    if not is_uuid7(value) or value != value.strip():
        raise ValueError("image_archive_mismatch")
    return value


def publish(client, tasks, artifacts, task, expected_sha256, actor, recheck):
    """Re-prepare the same write after any lost response, including commit."""
    if (task.engine != "moss-image" or task.status != "completed"
            or not re.fullmatch(r"imgtask-[0-9a-f]{16}", task.task_id)
            or not re.fullmatch(r"art-[0-9a-f]{16}", task.artifact_id or "")):
        raise ValueError("image_archive_requires_completed_moss")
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

    def receipt(ref):
        return dict(status="archived", project_id=task.project_id, image_task_id=task.task_id,
                    image_artifact_id=asset.artifact_id, source_content_ref=ref,
                    artifact_id="vfa1_" + _uuid(ref.get("version_id")),
                    filename=asset.filename, sha256=asset.sha256, size=asset.size_bytes, media_type=asset.media_type)

    saved = tasks.archived_moss_ref(actor, task, asset.sha256)
    if saved:
        recheck()
        return receipt(saved)

    url = os.environ.get("IMAGE_ARTIFACT_SERVICE_URL", "").rstrip("/")
    token = os.environ.get("IMAGE_ARTIFACT_SERVICE_TOKEN", "")
    if not url or not token:
        raise ValueError("image_archive_unavailable")

    def request(method, suffix, **kwargs):
        headers = {"Authorization": "Bearer " + token, "X-User-Id": actor["user_id"],
                   "X-Organization-Id": actor["organization_id"], "X-Request-Id": new_uuid7()}
        headers.update(kwargs.pop("headers", {}))
        response = client.request(method, url + "/v2/artifacts/uploads" + suffix,
                                  headers=headers, follow_redirects=False, timeout=45, **kwargs)
        response.raise_for_status()
        if method != "PUT":
            obj = response.json()
            if not isinstance(obj, dict):
                raise ValueError("image_archive_mismatch")
            return obj

    source = dict(kind="task_output", service_id="image", project_id=task.project_id, run_id=task.task_id)
    write_id = tasks.moss_archive_write_id(actor, task, asset.sha256)
    upload = request("POST", "", json=dict(write_id=write_id, source=source, sha256=asset.sha256,
                                            size=asset.size_bytes, mime=asset.media_type))
    suffix = "/" + _uuid(upload.get("upload_id"))
    if upload.get("state") == "prepared":
        with path.open("rb") as raw:
            request("PUT", suffix + "/content", content=raw, headers={
                "Content-Type": asset.media_type, "Content-Length": str(asset.size_bytes)})
    elif upload.get("state") != "committed":
        raise ValueError("image_archive_mismatch")
    recheck()
    version = request("POST", suffix + "/commit")
    expected = dict(source=source, sha256=asset.sha256, size=asset.size_bytes, mime=asset.media_type,
                    artifact_id=_uuid(upload.get("artifact_id")), version_id=_uuid(upload.get("version_id")),
                    organization_id=actor["organization_id"], created_by=actor["user_id"])
    if any(version.get(k) != v for k, v in expected.items()):
        raise ValueError("image_archive_mismatch")
    ref = {k: _uuid(version.get(k)) for k in REF_KEYS}
    recheck()
    tasks.commit_moss_archive(write_id, ref)
    return receipt(ref)
