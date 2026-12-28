"""Order projections are read-only. Do not call a provider or change a receipt."""
import hashlib
from fractions import Fraction

from .artifacts import ArtifactNotFound
from .outputs import build_task_outputs
from .tasks import TaskNotFound


def classify(task, output):
    width, height = output.get("width"), output.get("height")
    expected = task.request_params.get("aspect_ratio")
    if not expected or expected in {"auto", "adaptive"}:
        return "passed"
    if not width or not height:
        return "pending"
    try:
        target = Fraction(expected.replace(":", "/"))
        if target <= 0:
            return "pending"
        return "passed" if abs(width / height / float(target) - 1) <= .05 else "mismatch"
    except (AttributeError, ValueError, ZeroDivisionError):
        return "pending"


def visible_outputs(task, artifacts, tasks, ratings, *, verify=False, selected=None):
    items, _, _, _ = build_task_outputs(task, artifacts, tasks, ratings,
                                         strict=False, include_nsfw=False)
    if selected is not None:
        items = [item for item in items if item["index"] == selected]
    pinned = {entry["artifact_id"]: entry["sha256"] for entry in tasks.list_task_outputs(task.task_id)}
    if task.engine == "midjourney":
        pinned.update({row["artifact_id"]: row["sha256"] for row in tasks.channel_outputs(task.task_id)
                       if row["state"] == "committed"})
    for item in items:
        asset = artifacts.get(item["artifact_id"], task.project_id)
        if (asset.project_id != task.project_id or asset.sha256 != item["sha256"]
                or pinned.get(asset.artifact_id, asset.sha256) != asset.sha256):
            raise TaskNotFound("output_identity_mismatch")
        if verify:
            path = artifacts.content_path(asset)
            if path.is_symlink() or not path.is_file() or path.stat().st_size != asset.size_bytes:
                raise ValueError("output_integrity_failed")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != asset.sha256:
                    raise ValueError("output_integrity_failed")
        item["validation"] = classify(task, item)
        item["delivery"] = "validated" if item["validation"] == "passed" else "original_only"
        if asset.metadata.get("content_ref"):
            item["content_ref"] = asset.metadata["content_ref"]
            item["station_receipt"] = dict(artifact_id="vfa1_" + item["content_ref"]["version_id"],
                                           sha256=asset.sha256, size=asset.size_bytes)
    return items


def summarize(records, artifacts, tasks, ratings):
    from .order_delivery import details
    first = records[0]
    group = first.request_params.get("order_set")
    canceled = bool(group and tasks.set_canceled(first.order_id))
    rows = []
    for task in records:
        params = task.request_params
        turn = (params.get("order_set") or {}).get("index", 1)
        state = task.phase
        collected = task.status == "completed"
        expired = task.engine == "midjourney" and (task.error or "").startswith("artifact_partial:")
        failed = state == "collection_failed" or expired
        generated = failed or collected or state == "collecting"
        generation = ("completed" if generated else "unknown" if state in {"submitting", "submission_unknown"}
                      else task.status)
        outputs = []
        if collected or failed or task.artifact_id:
            try:
                outputs = visible_outputs(task, artifacts, tasks, ratings)
            except (ArtifactNotFound, OSError, ValueError):
                outputs = []
        by_index = {o["index"]: o for o in outputs}
        total = max((params.get("channel_result_meta") or {}).get("expected_output_count") or 1,
                    max(by_index, default=0) + 1, 4 if task.engine == "midjourney" else 1)
        for index in range(total):
            item = by_index.get(index)
            collection = ("stored" if item else "expired" if expired else "failed" if failed else "missing" if collected
                          else "pending" if generated else "not_started")
            rows.append(dict(task_id=task.task_id, turn=turn, index=index, generation=generation,
                             collection=collection, validation=item["validation"] if item else "pending",
                             delivery=item["delivery"] if item else "unavailable",
                             expected_aspect_ratio=params.get("aspect_ratio"),
                             width=item.get("width") if item else None, height=item.get("height") if item else None,
                             can_recover=failed and not expired and not item))
            if item:
                rows[-1].update(details(tasks, task, item))
                if item.get("station_receipt"):
                    rows[-1]["station_receipt"] = item["station_receipt"]
    if group:
        present = {entry["turn"] for entry in rows}
        for turn in range(1, group["total"] + 1):
            if turn not in present:
                rows.append(dict(turn=turn, index=0, generation="canceled" if canceled else "not_submitted",
                                 collection="not_started", delivery="unavailable", validation="pending",
                                 can_recover=False))
    rows.sort(key=lambda item: (item["turn"], item["index"]))
    count = sum(item["delivery"] != "unavailable" for item in rows)
    return dict(order_id=first.order_id, outputs=rows, output_count=len(rows), readable_count=count,
                missing_count=len(rows)-count, partial=0 < count < len(rows),
                mismatch_count=sum(item["validation"] == "mismatch" for item in rows),
                collection_failed=any(item["collection"] in {"failed", "expired"} for item in rows),
                cancellation_requested=canceled)


def registered_result(task, tasks, ratings, actor, *, original, index):
    """Return only verified slots. Reading the order must never trigger a new submission."""
    from .order_media import verify_original

    rows = tasks.list_task_outputs(task.task_id)
    expected = 4 if task.engine == "midjourney" else (
        (task.request_params.get("channel_result_meta") or {}).get("expected_output_count") or 1)
    if task.engine == "muse":
        if task.phase != "muse_registered" or not rows or rows[0]["artifact_id"] != task.artifact_id:
            raise ValueError("original_receipt_required")
        expected = tasks.muse_output_count(task.task_id)
    owner = task.request_params.get("channel_authority") or {}
    if any(not actor.get(k) or actor[k] != owner.get(k) for k in ("organization_id", "user_id")):
        raise TaskNotFound("output_not_found")
    if not rows or len(rows) != expected or any(row["output_index"] != i for i, row in enumerate(rows)):
        raise ValueError("original_receipt_required")
    measured = tasks.muse_image_specs(task.task_id) if task.engine == "muse" else {}
    if measured and len(measured) != expected:
        raise ValueError("original_receipt_required")
    available = []
    hidden = 0
    for row in rows:
        slot = row["output_index"]
        if index is not None and index != slot:
            continue
        if row["project_id"] != task.project_id or row["state"] != "committed":
            raise ValueError("original_receipt_required")
        if ratings.is_nsfw(row["artifact_id"], allow_task_fallback=False):
            continue
        pinned = tasks.station_output(task, actor, slot)
        if task.engine == "muse" and (not pinned or not pinned.get("content_ref")
                or row["artifact_id"] != "vfa1_" + pinned["content_ref"].get("version_id", "")):
            raise ValueError("original_receipt_required")
        if pinned is None:
            pinned = dict(sha256=row["sha256"], size=row["size_bytes"], mime=row["media_type"])
        if (row["sha256"], row["size_bytes"], row["media_type"]) != (
                pinned["sha256"], pinned["size"], pinned["mime"]):
            raise ValueError("original_receipt_required")
        validation = classify(task, row) if task.order_id else "passed"
        if not original and validation != "passed":
            hidden += 1
            continue
        specs = {}
        if measured:
            from .muse import display_specs
            info = measured.get(slot)
            if not info or any(info[k] != row[k] for k in ("sha256", "width", "height")):
                raise ValueError("original_receipt_required")
            specs = display_specs(info)
        ref = verify_original(tasks, task, actor, slot, pinned)
        if not pinned.get("content_ref"):
            tasks.pin_station_output(task, actor, slot, pinned["sha256"], pinned["size"], pinned["mime"], ref)
        receipt = dict(artifact_id="vfa1_"+ref["version_id"], sha256=pinned["sha256"], size=pinned["size"])
        available.append(dict(index=slot, station_receipt=receipt, artifact_id=receipt["artifact_id"],
                              sha256=pinned["sha256"], size_bytes=pinned["size"], media_type=pinned["mime"],
                              width=row["width"], height=row["height"], validation=validation, **specs,
                              delivery="validated" if validation == "passed" else "original_only"))
    if not available and not hidden:
        raise TaskNotFound("output_not_found")
    payload = dict(task_id=task.task_id, order_id=task.order_id, project_id=task.project_id,
                   status=task.status, outputs=available, result_kind="original" if original else "validated",
                   received_count=len(available), available_count=len(available))
    if available:
        payload.update(available[0])
    else:
        payload["error"] = "original_only"
    return payload


def result(task, artifacts, tasks, ratings, *, original, index):
    items = visible_outputs(task, artifacts, tasks, ratings, verify=True, selected=index)
    if index is not None and not items:
        raise TaskNotFound("output_not_found")
    available = [item for item in items if original or item["delivery"] == "validated"]
    payload = dict(task_id=task.task_id, order_id=task.order_id, status=task.status,
                   result_kind="original" if original else "validated", outputs=available,
                   received_count=len(available), available_count=len(available))
    if not available:
        payload["error"] = "original_only" if items else (task.error or "result_unavailable")
        return payload
    lead = available[0]
    asset = artifacts.get(lead["artifact_id"], task.project_id)
    metadata = dict(asset.metadata)
    metadata.pop("candidates", None)
    metadata["extra_artifact_ids"] = [item["artifact_id"] for item in available[1:]]
    payload.update(lead, project_id=task.project_id, metadata=metadata, duration_seconds=task.duration_seconds)
    for key in ("channel_call_id", "upstream_request_count", "provider_response_id"):
        if key in metadata:
            payload[key] = metadata[key]
    if task.error == "partial_persistence":
        payload.update(error=dict(code=task.error, message=task.error), error_code=task.error)
    return payload
