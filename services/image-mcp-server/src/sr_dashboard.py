"""Dedicated ImageSR 2.0 3-page dashboard static hosting and controlled /api/sr/* endpoints."""
from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any
import uuid

from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from .artifacts import ArtifactError, ArtifactNotFound, ArtifactStore, etag_matches
from .content_rating import include_nsfw_from_headers
from .dashboard import (
    _enrich_task_dict,
    _get_ratings_store,
    check_auth,
    parse_sort_cursor,
)
from .providers.sr import FORBIDDEN_PARAMS
from .tasks import TaskAdmissionClosed, TaskConflict, TaskNotFound


SR_STATIC_DIR = Path(__file__).resolve().parent / "static" / "sr"
SR_UPLOAD_MAX_BODY_BYTES = 20 * 1024 * 1024  # 20,971,520 bytes total HTTP request body
SR_JSON_MAX_BODY_BYTES = 1 * 1024 * 1024  # 1,048,576 bytes UTF-8
SR_STATIC_FILENAME_RE = re.compile(r"^sr\.(css|js)$")
SR_ALLOWED_LIST_QUERY_KEYS = frozenset({"q", "scale", "project_id", "status", "limit", "before_cursor"})
SR_ALLOWED_STATUSES = frozenset({"queued", "running", "completed", "failed", "canceled"})
SR_ALLOWED_PIL_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
SR_ALLOWED_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
SR_ALLOWED_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _detect_magic_image_mime(data: bytes) -> str | None:
    if len(data) < 12:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _decode_strict_sr_image(data: bytes) -> tuple[str, int, int, str]:
    """Validate magic header and real Pillow decode for PNG/JPEG/WEBP only."""
    magic_mime = _detect_magic_image_mime(data)
    if magic_mime is None:
        raise ValueError("unsupported_media_type")
    try:
        with Image.open(BytesIO(data)) as raw_img:
            fmt = str(raw_img.format or "").upper()
            mapped_mime = SR_ALLOWED_PIL_FORMATS.get(fmt)
            if mapped_mime is None or mapped_mime != magic_mime:
                raise ValueError("unsupported_media_type")
            img = ImageOps.exif_transpose(raw_img)
            img.load()
            width, height = int(img.width), int(img.height)
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"invalid_image_data: {exc}") from exc
    if width <= 0 or height <= 0:
        raise ValueError("invalid_image_dimensions")
    return mapped_mime, width, height, fmt


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request body incrementally and reject immediately once > max_bytes."""
    cl_header = request.headers.get("content-length")
    if cl_header is not None:
        try:
            cl_val = int(cl_header.strip())
        except ValueError as exc:
            raise ValueError("invalid_content_length") from exc
        if cl_val < 0:
            raise ValueError("invalid_content_length")
        if cl_val > max_bytes:
            raise OverflowError("payload_too_large")

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise OverflowError("payload_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


def _extract_boundary(content_type: str) -> bytes | None:
    if not content_type:
        return None
    parts = [p.strip() for p in content_type.split(";")]
    if not parts or parts[0].lower() != "multipart/form-data":
        return None
    for part in parts[1:]:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k.strip().lower() == "boundary":
            b = v.strip().strip('"').strip()
            if b:
                return b.encode("latin-1", errors="strict")
    return None


def _parse_multipart_upload(raw_body: bytes, boundary: bytes) -> tuple[str, bytes, str]:
    """Minimal strict multipart/form-data parser that rejects duplicate file fields."""
    delimiter = b"--" + boundary
    if delimiter not in raw_body:
        raise ValueError("invalid_multipart_boundary")
    sections = raw_body.split(delimiter)
    file_parts: list[tuple[str, bytes]] = []
    project_id = "default"

    for sec in sections[1:]:
        if sec.startswith(b"--"):
            break
        if sec.startswith(b"\r\n"):
            sec = sec[2:]
        elif sec.startswith(b"\n"):
            sec = sec[1:]
        sep = b"\r\n\r\n" if b"\r\n\r\n" in sec else b"\n\n"
        if sep not in sec:
            continue
        header_block, payload = sec.split(sep, 1)
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]

        disp_line = ""
        for hline in header_block.decode("latin-1", errors="replace").splitlines():
            if ":" in hline:
                hk, hv = hline.split(":", 1)
                if hk.strip().lower() == "content-disposition":
                    disp_line = hv.strip()
                    break
        name_m = re.search(r'name="([^"]+)"', disp_line)
        if not name_m:
            continue
        field_name = name_m.group(1)
        if field_name == "file":
            fn_m = re.search(r'filename="([^"]*)"', disp_line)
            filename = (fn_m.group(1) if fn_m else "upload.png") or "upload.png"
            file_parts.append((filename, payload))
        elif field_name == "project_id":
            val = payload.decode("utf-8", errors="strict").strip()
            if val:
                project_id = val

    if len(file_parts) == 0:
        raise ValueError("file_is_required")
    if len(file_parts) > 1:
        raise ValueError("duplicate_file_field")
    filename, data = file_parts[0]
    return filename, data, project_id


def _enrich_sr_task_dict(
    record: Any,
    artifacts_store: ArtifactStore,
    ratings_store: Any,
    *,
    ratings_bulk: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    value = _enrich_task_dict(record, artifacts_store, ratings_store, ratings_bulk=ratings_bulk)
    req = record.request_params if isinstance(record.request_params, dict) else {}
    source_artifact_id = str(req.get("source_artifact_id") or "").strip()
    scale = req.get("scale")
    creativity = req.get("creativity")
    seed = req.get("seed")

    value["source_artifact_id"] = source_artifact_id or None
    value["scale"] = int(scale) if isinstance(scale, int) and not isinstance(scale, bool) else None
    value["creativity"] = int(creativity) if isinstance(creativity, int) and not isinstance(creativity, bool) else None
    value["seed"] = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None

    if record.artifact_id:
        value["output_content_path"] = f"/artifacts/{record.artifact_id}/content"
        value["output_thumbnail_path"] = f"/artifacts/{record.artifact_id}/thumbnail"
    else:
        value["output_content_path"] = None
        value["output_thumbnail_path"] = None

    source_media: dict[str, Any] | None = None
    if source_artifact_id:
        try:
            src_art = artifacts_store.get(source_artifact_id, record.project_id)
            meta = src_art.metadata or {}
            source_media = {
                "artifact_id": src_art.artifact_id,
                "width": meta.get("width"),
                "height": meta.get("height"),
                "format": meta.get("format"),
                "size_bytes": src_art.size_bytes,
                "media_type": src_art.media_type,
                "sha256": src_art.sha256,
                "content_path": f"/artifacts/{src_art.artifact_id}/content",
                "thumbnail_path": f"/artifacts/{src_art.artifact_id}/thumbnail",
            }
        except (OSError, ValueError, KeyError, ArtifactNotFound):
            source_media = None
    value["source_media"] = source_media
    return value


async def sr_page(request: Request) -> Response:
    index_path = SR_STATIC_DIR / "index.html"
    if not index_path.is_file():
        return JSONResponse({"error": "sr_ui_not_found"}, status_code=404)
    req_path = request.url.path
    if "/sr/tasks/" in req_path:
        asset_prefix = "../static"
    elif req_path.endswith("/sr/") or req_path.endswith("/sr/new"):
        asset_prefix = "static"
    else:
        asset_prefix = "sr/static"
    st = index_path.stat()
    etag = f'"img-sr-{st.st_mtime_ns}-{st.st_size}-{asset_prefix}"'
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
        "X-Content-Type-Options": "nosniff",
    }
    if etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    content = await asyncio.to_thread(index_path.read_text, encoding="utf-8")
    if asset_prefix != "sr/static":
        content = content.replace('href="sr/static/sr.css"', f'href="{asset_prefix}/sr.css"').replace('src="sr/static/sr.js"', f'src="{asset_prefix}/sr.js"')
    return HTMLResponse(content, headers=headers)


async def sr_static_asset(request: Request) -> Response:
    filename = str(request.path_params.get("filename", "")).strip()
    m = SR_STATIC_FILENAME_RE.fullmatch(filename)
    if not m:
        return JSONResponse({"error": "not_found"}, status_code=404)
    asset_path = (SR_STATIC_DIR / filename).resolve()
    if not asset_path.is_file() or asset_path.parent != SR_STATIC_DIR.resolve():
        return JSONResponse({"error": "not_found"}, status_code=404)
    st = asset_path.stat()
    etag = f'"img-sr-asset-{filename}-{st.st_mtime_ns}-{st.st_size}"'
    media_type = "text/css; charset=utf-8" if m.group(1) == "css" else "text/javascript; charset=utf-8"
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
        "X-Content-Type-Options": "nosniff",
    }
    if etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    data = await asyncio.to_thread(asset_path.read_bytes)
    return Response(content=data, media_type=media_type, headers=headers)


async def api_sr_status(request: Request) -> Response:
    """Pure in-memory read-only status. Never probes HTTP, K8s, or :5056."""
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    tasks_store = request.app.state.tasks
    queue_manager = request.app.state.queue_manager
    include_nsfw = include_nsfw_from_headers(request.headers)

    def _build() -> dict[str, Any]:
        counts = tasks_store.get_sr_status_counts(include_nsfw=include_nsfw)
        active = int(counts.get("queued", 0)) + int(counts.get("running", 0))
        snap = queue_manager.sr_provider.read_only_status_snapshot(active_tasks=active)
        snap["counts"] = {
            "total": counts["total"],
            "queued": counts["queued"],
            "running": counts["running"],
            "completed": counts["completed"],
            "failed": counts["failed"],
            "canceled": counts["canceled"],
        }
        return snap

    payload = await asyncio.to_thread(_build)
    return JSONResponse(payload, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


async def api_sr_list_tasks(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    # Strictly reject unknown or duplicate query keys.
    seen_keys: set[str] = set()
    for key, _val in request.query_params.multi_items():
        if key not in SR_ALLOWED_LIST_QUERY_KEYS or key in seen_keys:
            return JSONResponse({"error": "invalid_query"}, status_code=400)
        seen_keys.add(key)

    project_id = request.query_params.get("project_id")
    if project_id is not None:
        project_id = project_id.strip() or None
    status = request.query_params.get("status")
    if status is not None:
        status = status.strip() or None
        if status is not None and status not in SR_ALLOWED_STATUSES:
            return JSONResponse({"error": "invalid_query"}, status_code=400)
    q = (request.query_params.get("q") or "").strip()
    if len(q) > 500:
        return JSONResponse({"error": "invalid_query"}, status_code=400)

    scale: int | None = None
    raw_scale = request.query_params.get("scale")
    if raw_scale is not None and raw_scale.strip() != "":
        if raw_scale.strip() not in ("1", "2", "4"):
            return JSONResponse({"error": "invalid_query"}, status_code=400)
        scale = int(raw_scale.strip())

    raw_limit = request.query_params.get("limit", "24")
    try:
        if len(raw_limit) > 10:
            raise ValueError()
        limit = int(raw_limit)
        if not 1 <= limit <= 100:
            raise ValueError()
    except ValueError:
        return JSONResponse({"error": "invalid_query"}, status_code=400)

    raw_before_cursor = request.query_params.get("before_cursor")
    parsed_cursor: tuple[str, int] | None = None
    if raw_before_cursor is not None:
        if raw_before_cursor == "":
            return JSONResponse({"error": "invalid_query"}, status_code=400)
        try:
            parsed_cursor = parse_sort_cursor(raw_before_cursor)
        except ValueError:
            return JSONResponse({"error": "invalid_query"}, status_code=400)

    tasks_store = request.app.state.tasks
    artifacts_store = request.app.state.artifacts
    ratings_store = _get_ratings_store(request)
    include_nsfw = include_nsfw_from_headers(request.headers)

    def _query_and_build() -> dict[str, Any]:
        records, total = tasks_store.list_tasks(
            project_id=project_id,
            engine="image-sr",
            status=status,
            limit=limit + 1,
            offset=0,
            include_nsfw=include_nsfw,
            q=q,
            before_cursor=parsed_cursor,
            scale=scale,
        )
        has_more = len(records) > limit
        page_records = records[:limit]
        counts = tasks_store.get_sr_status_counts(
            project_id=project_id,
            scale=scale,
            q=q,
            include_nsfw=include_nsfw,
        )
        ratings_bulk = (
            ratings_store.load_all_ratings()
            if ratings_store is not None and hasattr(ratings_store, "load_all_ratings")
            else None
        )
        items = [
            _enrich_sr_task_dict(rec, artifacts_store, ratings_store, ratings_bulk=ratings_bulk)
            for rec in page_records
        ]
        next_cursor = items[-1].get("sort_cursor") if (has_more and items) else None
        return {
            "tasks": items,
            "total": total,
            "limit": limit,
            "has_more": has_more,
            "next_cursor": next_cursor,
            "counts": {
                "total": counts["total"],
                "queued": counts["queued"],
                "running": counts["running"],
                "completed": counts["completed"],
                "failed": counts["failed"],
                "canceled": counts["canceled"],
            },
            "projects": counts["projects"],
        }

    payload = await asyncio.to_thread(_query_and_build)
    return JSONResponse(payload, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


async def api_sr_get_task(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    task_id = str(request.path_params.get("task_id", "")).strip()
    if not SR_ALLOWED_TASK_ID_RE.fullmatch(task_id):
        return JSONResponse({"error": "not_found"}, status_code=404)

    tasks_store = request.app.state.tasks
    artifacts_store = request.app.state.artifacts
    ratings_store = _get_ratings_store(request)
    include_nsfw = include_nsfw_from_headers(request.headers)

    def _load() -> dict[str, Any] | None:
        try:
            record = tasks_store.get(task_id)
        except TaskNotFound:
            return None
        if record.engine != "image-sr":
            return None
        if not include_nsfw and ratings_store is not None:
            if ratings_store.is_nsfw(record.artifact_id or record.task_id, task_id=record.task_id):
                return None
        return _enrich_sr_task_dict(record, artifacts_store, ratings_store)

    payload = await asyncio.to_thread(_load)
    if payload is None:
        return JSONResponse({"error": "not_found"}, status_code=404)
    return JSONResponse(payload, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


async def api_sr_upload(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    boundary = _extract_boundary(request.headers.get("content-type", ""))
    if boundary is None:
        return JSONResponse({"error": "unsupported_media_type"}, status_code=415)

    try:
        raw_body = await _read_bounded_body(request, SR_UPLOAD_MAX_BODY_BYTES)
    except OverflowError:
        return JSONResponse({"error": "payload_too_large"}, status_code=413)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        filename, img_bytes, project_id = _parse_multipart_upload(raw_body, boundary)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if not img_bytes:
        return JSONResponse({"error": "empty_file"}, status_code=400)

    # Default silently to "default"; reject arbitrary non-default project injection.
    if project_id != "default":
        return JSONResponse({"error": "project_not_allowed"}, status_code=403)

    try:
        mime_type, width, height, fmt = await asyncio.to_thread(_decode_strict_sr_image, img_bytes)
    except ValueError as exc:
        msg = str(exc)
        status = 415 if msg == "unsupported_media_type" else 400
        return JSONResponse({"error": msg}, status_code=status)

    ext = SR_ALLOWED_EXTENSIONS[mime_type]
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._") or "sr-source"
    safe_filename = f"{safe_stem[:64]}{ext}"

    artifacts_store = request.app.state.artifacts
    try:
        rec = await asyncio.to_thread(
            artifacts_store.create_from_bytes,
            project_id="default",
            filename=safe_filename,
            data=img_bytes,
            media_type=mime_type,
            metadata={"width": width, "height": height, "format": fmt, "source": "sr_upload"},
        )
    except (ArtifactError, ValueError, OSError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "artifact_id": rec.artifact_id,
            "project_id": rec.project_id,
            "filename": rec.filename,
            "width": width,
            "height": height,
            "format": fmt,
            "media_type": mime_type,
            "size_bytes": rec.size_bytes,
            "sha256": rec.sha256,
            "content_path": f"/artifacts/{rec.artifact_id}/content",
            "thumbnail_path": f"/artifacts/{rec.artifact_id}/thumbnail",
        },
        status_code=201,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


async def api_sr_create_task(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    try:
        raw_body = await _read_bounded_body(request, SR_JSON_MAX_BODY_BYTES)
    except OverflowError:
        return JSONResponse({"error": "payload_too_large"}, status_code=413)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        body = json.loads(raw_body.decode("utf-8")) if raw_body else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    # Reject forbidden parameters explicitly.
    for key in FORBIDDEN_PARAMS:
        if key in body and body[key] not in (None, ""):
            return JSONResponse({"error": f"INVALID_ARGUMENT: forbidden parameter '{key}'"}, status_code=400)

    source_artifact_id = body.get("source_artifact_id")
    if not isinstance(source_artifact_id, str) or not source_artifact_id.strip():
        return JSONResponse({"error": "INVALID_ARGUMENT: source_artifact_id is required"}, status_code=400)
    source_artifact_id = source_artifact_id.strip()

    raw_scale = body.get("scale", 2)
    if type(raw_scale) is not int or raw_scale not in (1, 2, 4):
        return JSONResponse({"error": "INVALID_ARGUMENT: scale must be strict integer 1, 2, or 4"}, status_code=400)

    raw_creativity = body.get("creativity", 2)
    if type(raw_creativity) is not int or not (0 <= raw_creativity <= 8):
        return JSONResponse({"error": "INVALID_ARGUMENT: creativity must be strict integer 0..8"}, status_code=400)

    raw_seed = body.get("seed")
    if raw_seed is not None:
        if type(raw_seed) is not int or raw_seed < 0:
            return JSONResponse({"error": "INVALID_ARGUMENT: seed must be non-negative integer"}, status_code=400)

    raw_title = body.get("title")
    clean_title = ""
    if raw_title is not None:
        if not isinstance(raw_title, str):
            return JSONResponse({"error": "INVALID_ARGUMENT: title must be string"}, status_code=400)
        clean_title = raw_title.strip()
        if len(clean_title) > 120:
            return JSONResponse({"error": "INVALID_ARGUMENT: title max 120 chars"}, status_code=400)

    # Silent default to "default"; reject arbitrary cross-project injection.
    raw_project = body.get("project_id")
    if raw_project is not None and str(raw_project).strip() not in ("", "default"):
        return JSONResponse({"error": "project_not_allowed"}, status_code=403)
    project_id = "default"

    artifacts_store = request.app.state.artifacts
    tasks_store = request.app.state.tasks
    queue_manager = request.app.state.queue_manager
    ratings_store = _get_ratings_store(request)
    sr_provider = queue_manager.sr_provider

    # Ground-truth ownership & real pixel decode preflight BEFORE task/queue/lease creation.
    def _preflight_source() -> tuple[int, int]:
        src_rec = artifacts_store.get(source_artifact_id, project_id)
        if src_rec.project_id != project_id:
            raise PermissionError("artifact_project_mismatch")
        src_path = artifacts_store.content_path(src_rec)
        if not src_path.is_file():
            raise ArtifactNotFound(f"source file missing: {source_artifact_id}")
        raw_img_bytes = src_path.read_bytes()
        _mime, w, h, _fmt = _decode_strict_sr_image(raw_img_bytes)
        return w, h

    try:
        src_w, src_h = await asyncio.to_thread(_preflight_source)
    except ArtifactNotFound:
        return JSONResponse({"error": "source_artifact_not_found"}, status_code=404)
    except PermissionError:
        return JSONResponse({"error": "artifact_project_mismatch"}, status_code=403)
    except (ValueError, OSError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    out_pixels = src_w * src_h * raw_scale * raw_scale
    if out_pixels > sr_provider.max_output_pixels:
        return JSONResponse(
            {
                "error": "output_pixels_exceeded",
                "source_width": src_w,
                "source_height": src_h,
                "scale": raw_scale,
                "output_pixels": out_pixels,
                "max_output_pixels": sr_provider.max_output_pixels,
            },
            status_code=422,
        )

    req_id = uuid.uuid4().hex
    norm_input: dict[str, Any] = {
        "source_artifact_id": source_artifact_id,
        "scale": raw_scale,
        "creativity": raw_creativity,
        "engine": sr_provider.default_model,
        "request_id": req_id,
    }
    if raw_seed is not None:
        norm_input["seed"] = raw_seed

    try:
        normalized = await asyncio.to_thread(queue_manager.prepare, "image-sr", project_id, norm_input)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if clean_title:
        normalized["title"] = clean_title

    idempotency_key = f"sr-ui-{req_id}"
    try:
        record = await asyncio.to_thread(
            tasks_store.create,
            project_id,
            idempotency_key,
            "image-sr",
            normalized,
            sr_provider.default_model,
        )
    except TaskAdmissionClosed as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except (TaskConflict, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)

    await queue_manager.enqueue(
        task_id=record.task_id,
        project_id=project_id,
        engine="image-sr",
        action="upscale",
        params=normalized,
    )
    enriched = await asyncio.to_thread(_enrich_sr_task_dict, record, artifacts_store, ratings_store)
    return JSONResponse(enriched, status_code=202, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
