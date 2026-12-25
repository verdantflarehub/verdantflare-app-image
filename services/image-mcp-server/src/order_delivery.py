"""User-selected fixed image versions, verification and local derivatives."""
import base64
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import io
import json
import re

from PIL import Image

from .order_media import publish_correction, publish_original, verify_correction
from .order_view import classify, visible_outputs
from .tasks import TaskConflict, TaskNotFound


def target_width(task, item):
    try:
        ratio = Fraction(task.request_params["aspect_ratio"].replace(":", "/"))
        target = round(item["height"] * ratio)
        if (item["validation"] == "mismatch" and item["width"] < target <= 8192
                and target * item["height"] <= 32_000_000):
            return target
    except (KeyError, ValueError, TypeError, ZeroDivisionError, AttributeError):
        pass
    return None


def history(db, task, index, digest):
    events = [json.loads(r[0]) for r in db.execute(
        "SELECT event FROM image_order_checks WHERE task_id=? AND output_index=? AND digest=? ORDER BY rowid",
        (task.task_id, index, digest))]
    correction = next((e for e in events if e["kind"] == "correct"), None)
    return events, correction


def details(tasks, task, item):
    with tasks._get_conn() as db:
        events, correction = history(db, task, item["index"], item["sha256"])
    return dict(sha256=item["sha256"], checks=events, correction=correction,
                target_width=None if correction else target_width(task, item))


def deliver(tasks, artifacts, ratings, task, kind, body, *, recheck=None):
    index = body.get("output_index")
    if not task.order_id or type(index) is not int or index < 0 or kind not in ("read", "correct", "revalidate"):
        raise ValueError("invalid_output")
    items = visible_outputs(task, artifacts, tasks, ratings, verify=True, selected=index)
    if len(items) != 1 or body.get("source_sha256") != items[0]["sha256"]:
        raise TaskNotFound("version_not_found")
    item = items[0]
    asset = artifacts.get(item["artifact_id"], task.project_id)
    path = artifacts.content_path(asset)
    digest = item["sha256"]
    with tasks._get_conn() as db:
        if kind == "revalidate":
            db.execute("BEGIN IMMEDIATE")
        events, correction = history(db, task, index, digest)
        if kind == "read":
            chunk = body.get("index")
            if type(chunk) is not int or chunk < 0 or body.get("version") not in ("original", "corrected"):
                raise ValueError("invalid_chunk")
            if body["version"] == "corrected":
                if not correction:
                    raise TaskNotFound("version_not_found")
                asset = artifacts.get(correction["artifact_id"], task.project_id)
                path = artifacts.content_path(asset)
                if path.is_symlink() or ratings.is_nsfw(asset.artifact_id, allow_task_fallback=False):
                    raise TaskNotFound("version_not_found")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != correction["sha256"]:
                        raise ValueError("corrupted_version")
            size = 384 * 1024
            if chunk * size >= asset.size_bytes:
                raise ValueError("invalid_chunk")
            with path.open("rb") as stream:
                stream.seek(chunk * size)
                return dict(chunk_index=chunk, total_chunks=(asset.size_bytes+size-1)//size,
                            media_type=asset.media_type, sha256=asset.sha256,
                            data_b64=base64.b64encode(stream.read(size)).decode("ascii"))
        op = body.get("operation_id")
        method = body.get("method")
        if (not isinstance(op, str) or not re.fullmatch("[0-9a-f]{32}", op)
                or (kind == "correct" and method not in ("pad", "stretch"))
                or (kind == "revalidate" and method is not None)):
            raise ValueError("invalid_operation")
        previous = db.execute("SELECT event FROM image_order_checks WHERE task_id=? AND operation_id=?",
                              (task.task_id, op)).fetchone()
        if previous:
            prior = json.loads(previous[0])
            if (prior["kind"], prior["method"], prior["source_sha256"], prior["index"]) != (kind, method, digest, index):
                raise TaskConflict("operation_conflict")
            if kind == "correct":
                if not recheck or ratings.is_nsfw(prior["artifact_id"], allow_task_fallback=False):
                    raise ValueError("project_access_denied")
                actor = recheck()
                verify_correction(db, task, index, actor, prior)
                if recheck() != actor:
                    raise ValueError("project_access_denied")
            return prior
        if kind == "correct":
            if not recheck:
                raise ValueError("project_authorization_required")
            actor = recheck()
            pinned = tasks.station_output(task, actor, index)
            if (not pinned or pinned["content_ref"] != item.get("content_ref")
                    or pinned["sha256"] != digest or not item.get("station_receipt")):
                raise ValueError("original_receipt_required")
            data = path.read_bytes()
            publish_original(tasks, task, index, data, asset.media_type, digest)
            if recheck() != actor:
                raise ValueError("project_access_denied")
        with Image.open(io.BytesIO(data) if kind == "correct" else path) as source:
            source.load()
            if source.size != (item["width"], item["height"]):
                raise ValueError("metadata_mismatch")
            receipt = dict(kind=kind, index=index, source_sha256=digest, width=source.width, height=source.height,
                           at=datetime.now(timezone.utc).isoformat(), method=method, rule="image-ratio-v1")
            if kind == "correct":
                width = target_width(task, item)
                if not width or correction or getattr(source, "is_animated", False):
                    raise TaskConflict("correction_unavailable")
                size = width, source.height
                if method == "pad":
                    result = Image.new("RGBA", size, "black")
                    result.paste(source.convert("RGBA"), ((width-source.width)//2, 0))
                else:
                    result = source.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                result.save(buf, "PNG")
                with Image.open(buf) as verified:
                    verified.load()
                    receipt.update(width=verified.width, height=verified.height)
                if classify(task, receipt) != "passed":
                    raise ValueError("corrected_spec_mismatch")
                key = hashlib.sha256(f"{task.task_id}:{index}:{op}:{digest}".encode()).hexdigest()[:16]
                derived_id = "art-"+key

                def verify():
                    if (recheck() != actor or ratings.is_nsfw(derived_id, allow_task_fallback=False)
                            or ratings.is_nsfw(asset.artifact_id, allow_task_fallback=False)):
                        raise ValueError("project_access_denied")

                verify()
                fixed = publish_correction(tasks, task, actor, index, op, method, item, buf.getvalue(), verify)
                verify()
                derived = artifacts.create_from_bytes(task.project_id, "corrected.png", buf.getvalue(),
                    metadata={"source_sha256": digest, "width": width, "height": source.height, "method": method,
                              "station_id": fixed["artifact_id"], "source_id": item["station_receipt"]["artifact_id"]},
                    artifact_id=derived_id)
                receipt.update(artifact_id=derived.artifact_id, sha256=derived.sha256, station_receipt=fixed,
                               source_artifact_id=item["station_receipt"]["artifact_id"])
                db.execute("BEGIN IMMEDIATE")
                prior = db.execute("SELECT event FROM image_order_checks WHERE task_id=? AND operation_id=?",
                                   (task.task_id, op)).fetchone()
                if prior:
                    saved = json.loads(prior[0])
                    if saved.get("station_receipt") != fixed:
                        raise TaskConflict("operation_conflict")
                    return saved
            receipt["validation"] = classify(task, receipt)
        db.execute("INSERT INTO image_order_checks VALUES (?,?,?,?,?)",
                   (task.task_id, index, digest, op, json.dumps(receipt)))
        return receipt
