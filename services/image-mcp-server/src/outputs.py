"""Unified ordered output projection, legacy compatibility, and per-artifact resolution."""
from __future__ import annotations

from typing import Any

from .artifacts import ArtifactNotFound, ArtifactRecord, ArtifactStore


class OutputResolutionError(ValueError):
    """Raised when a persisted or legacy output reference cannot be resolved within the task's project."""

    def __init__(self, message: str, *, artifact_id: str | None = None):
        super().__init__(message)
        self.artifact_id = artifact_id


def _clean_artifact_id(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            return cleaned
    return None


def _extract_candidate_entries(meta: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(meta, dict):
        return []
    raw = meta.get("candidates")
    if not isinstance(raw, list):
        return []
    entries: list[tuple[int, int, dict[str, Any]]] = []
    for pos, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        aid = _clean_artifact_id(item.get("artifact_id"))
        if not aid:
            continue
        raw_idx = item.get("candidate_index")
        sort_idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
        entries.append((sort_idx, pos, item))
    entries.sort(key=lambda t: (t[0], t[1]))
    return [item for _, _, item in entries]


def _extract_extra_ids(meta: dict[str, Any] | None) -> list[str]:
    if not isinstance(meta, dict):
        return []
    raw = meta.get("extra_artifact_ids")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        aid = _clean_artifact_id(item)
        if aid:
            out.append(aid)
    return out


def collect_ordered_output_specs(
    task: Any,
    artifacts: ArtifactStore,
    tasks_store: Any | None = None,
    *,
    strict_primary: bool = True,
) -> tuple[list[dict[str, Any]], ArtifactRecord | None, dict[str, Any]]:
    """Collect deduplicated, stably ordered output specs for a task.

    Ordering contract (README.single-turn-multi-image.md):
    1. Primary `task.artifact_id` is ALWAYS first (index 0) when present.
    2. Persisted `task_outputs` rows ordered by `output_index` (preserving stable index).
    3. Legacy `metadata.candidates` sorted by `candidate_index`.
    4. Legacy `extra_artifact_ids` (from task request_params metadata and primary artifact metadata).
    Deduplicated strictly by `artifact_id` preserving first-seen order.
    """
    req_params = getattr(task, "request_params", None) or {}
    req_meta = req_params.get("metadata") if isinstance(req_params.get("metadata"), dict) else {}

    primary_art: ArtifactRecord | None = None
    primary_meta: dict[str, Any] = {}
    primary_id = _clean_artifact_id(getattr(task, "artifact_id", None))
    if primary_id:
        try:
            primary_art = artifacts.get(primary_id, task.project_id)
            if primary_art.project_id != task.project_id:
                raise OutputResolutionError(
                    f"output_project_mismatch:{primary_id}", artifact_id=primary_id
                )
            primary_meta = primary_art.metadata if isinstance(primary_art.metadata, dict) else {}
        except ArtifactNotFound as exc:
            if strict_primary:
                raise OutputResolutionError(
                    f"unresolvable_output_artifact:{primary_id}", artifact_id=primary_id
                ) from exc

    db_rows: list[dict[str, Any]] = []
    if tasks_store is not None and hasattr(tasks_store, "list_task_outputs"):
        try:
            db_rows = tasks_store.list_task_outputs(task.task_id)
        except Exception:
            db_rows = []

    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(aid: str | None, *, hint: dict[str, Any] | None = None, stable_index: int | None = None) -> None:
        if not aid or aid in seen:
            return
        seen.add(aid)
        ordered.append({"artifact_id": aid, "hint": hint or {}, "stable_index": stable_index})

    # 1. Primary artifact always occupies position 0 when present.
    if primary_id:
        primary_row = next((r for r in db_rows if _clean_artifact_id(r.get("artifact_id")) == primary_id), None)
        _add(primary_id, hint=primary_row or {}, stable_index=0)

    if getattr(task, "order_id", None) and task.engine == "midjourney" and tasks_store:
        for receipt in tasks_store.channel_outputs(task.task_id):
            if receipt["state"] == "committed":
                _add(receipt["artifact_id"], hint=receipt, stable_index=receipt["candidate_index"])

    # 2. Legacy metadata.candidates sorted by candidate_index (primary already deduplicated if present).
    for cand in _extract_candidate_entries(req_meta):
        _add(_clean_artifact_id(cand.get("artifact_id")), hint=cand)
    for cand in _extract_candidate_entries(primary_meta):
        _add(_clean_artifact_id(cand.get("artifact_id")), hint=cand)

    # 3. Persisted task_outputs rows ordered by output_index.
    for row in db_rows:
        if row.get("state") and row.get("state") != "committed":
            continue
        raw_idx = row.get("output_index")
        s_idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0 else None
        _add(_clean_artifact_id(row.get("artifact_id")), hint=row, stable_index=s_idx)

    # 4. Legacy extra_artifact_ids not yet present.
    for extra_id in _extract_extra_ids(req_meta):
        _add(extra_id)
    for extra_id in _extract_extra_ids(primary_meta):
        _add(extra_id)

    merged_meta: dict[str, Any] = {}
    if isinstance(primary_meta, dict):
        merged_meta.update(primary_meta)
    if isinstance(req_meta, dict):
        merged_meta.update(req_meta)
    channel_result_meta = req_params.get("channel_result_meta")
    if isinstance(channel_result_meta, dict):
        for key, value in channel_result_meta.items():
            if value is not None and key not in merged_meta:
                merged_meta[key] = value
    if len(ordered) > 1:
        extra_ids = [item["artifact_id"] for item in ordered[1:]]
        merged_meta["extra_artifact_ids"] = extra_ids

    return ordered, primary_art, merged_meta


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _is_artifact_nsfw(
    ratings_store: Any,
    artifact_id: str,
    *,
    task_id: str | None = None,
    single_output: bool = False,
    ratings_bulk: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    if ratings_store is None:
        return False, None
    if ratings_bulk is not None:
        by_version, _ = ratings_bulk
        rec = by_version.get(artifact_id)
        if rec is None and single_output and task_id:
            rec = by_version.get(task_id)
        return bool(rec and rec.get("rating") == "nsfw"), rec
    rec = ratings_store.get(artifact_id, allow_task_fallback=False)
    if rec.get("rating") == "unrated" and single_output and task_id:
        task_rec = ratings_store.get(task_id, allow_task_fallback=False)
        if task_rec.get("rating") != "unrated":
            rec = task_rec
    return rec.get("rating") == "nsfw", rec


def build_task_outputs(
    task: Any,
    artifacts: ArtifactStore,
    tasks_store: Any | None = None,
    ratings_store: Any | None = None,
    *,
    include_nsfw: bool = True,
    strict: bool = True,
    include_ui_rating: bool = False,
    ratings_bulk: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], int, ArtifactRecord | None, dict[str, Any]]:
    """Build the unified ordered `outputs[]` list and total persisted count.

    Returns `(visible_outputs, total_persisted_count, primary_artifact, merged_metadata)`.
    When `strict=True`, any unresolvable artifact raises `OutputResolutionError`.
    When `include_nsfw=False`, individual NSFW artifacts are filtered out without polluting siblings.
    """
    specs, primary_art, merged_meta = collect_ordered_output_specs(
        task, artifacts, tasks_store, strict_primary=strict
    )
    total_count = len(specs)
    single_output = total_count <= 1
    visible: list[dict[str, Any]] = []

    for pos, spec in enumerate(specs):
        aid = spec["artifact_id"]
        hint = spec["hint"]
        stable_idx = spec["stable_index"] if spec["stable_index"] is not None else pos

        if primary_art is not None and aid == primary_art.artifact_id:
            art = primary_art
        else:
            try:
                art = artifacts.get(aid, task.project_id)
            except ArtifactNotFound as exc:
                if strict:
                    raise OutputResolutionError(
                        f"unresolvable_output_artifact:{aid}", artifact_id=aid
                    ) from exc
                continue
            if art.project_id != task.project_id:
                if strict:
                    raise OutputResolutionError(
                        f"output_project_mismatch:{aid}", artifact_id=aid
                    )
                continue

        is_nsfw, rating_rec = _is_artifact_nsfw(
            ratings_store,
            art.artifact_id,
            task_id=task.task_id,
            single_output=single_output,
            ratings_bulk=ratings_bulk,
        )
        if not include_nsfw and is_nsfw:
            continue

        art_meta = art.metadata if isinstance(art.metadata, dict) else {}
        width = _int_or_none(art_meta.get("width")) or _int_or_none(hint.get("width"))
        height = _int_or_none(art_meta.get("height")) or _int_or_none(hint.get("height"))
        sha256 = art.sha256 or str(hint.get("sha256") or "")
        media_type = art.media_type or str(hint.get("media_type") or hint.get("mime") or "")
        if not sha256 or not media_type:
            if strict:
                raise OutputResolutionError(
                    f"incomplete_output_metadata:{aid}", artifact_id=aid
                )

        item: dict[str, Any] = {
            "index": stable_idx,
            "artifact_id": art.artifact_id,
            "sha256": sha256,
            "width": width,
            "height": height,
            "media_type": media_type,
            "size_bytes": art.size_bytes,
            "filename": art.filename,
            "download_path": artifacts.download_path(art.artifact_id),
        }
        if art_meta.get("format"):
            item["format"] = art_meta["format"]
        if include_ui_rating and ratings_store is not None:
            item.update(ratings_store.format_ui_fields(rating_rec, can_write=True))
        visible.append(item)

    return visible, total_count, primary_art, merged_meta


def list_task_output_ids(
    task: Any,
    artifacts: ArtifactStore,
    tasks_store: Any | None = None,
) -> list[str]:
    """Return all deduplicated output artifact IDs owned by `task` (best-effort, project-scoped)."""
    specs, _, _ = collect_ordered_output_specs(task, artifacts, tasks_store, strict_primary=False)
    return [s["artifact_id"] for s in specs]


def find_owning_task_for_artifact(
    tasks_store: Any,
    artifacts_store: ArtifactStore,
    artifact_id: str,
    *,
    project_id_hint: str | None = None,
) -> tuple[Any | None, ArtifactRecord | None]:
    """Resolve the owning TaskRecord and project-scoped ArtifactRecord for an artifact_id.

    Never scans across projects when an artifact is bound to a task.
    Supports:
    1. Direct SQL lookup via `tasks_store.find_by_artifact_or_task(artifact_id)` (covers primary,
       `task_outputs`, `channel_output_receipts`, and `request_params` legacy IDs).
    2. Legacy extra ChatGPT artifacts whose own project-scoped metadata records `task_id`: verifies
       the referenced task exists in the same project and genuinely owns `artifact_id`.
    """
    matched = tasks_store.find_by_artifact_or_task(artifact_id)
    if matched is not None:
        if project_id_hint and matched.project_id != project_id_hint:
            return None, None
        try:
            art = artifacts_store.get(artifact_id, matched.project_id)
        except ArtifactNotFound:
            return matched, None
        if art.project_id != matched.project_id:
            return None, None
        return matched, art

    # Fallback for pre-migration extra artifacts stored only in primary artifact JSON metadata.
    try:
        art = artifacts_store.get(artifact_id, project_id_hint)
    except ArtifactNotFound:
        return None, None
    if project_id_hint and art.project_id != project_id_hint:
        return None, None
    meta = art.metadata if isinstance(art.metadata, dict) else {}
    raw_task_id = _clean_artifact_id(meta.get("task_id")) or _clean_artifact_id(meta.get("primary_task_id"))
    if raw_task_id:
        try:
            candidate_task = tasks_store.get(raw_task_id)
        except Exception:
            return None, art
        if candidate_task.project_id != art.project_id:
            return None, None
        owned_ids = list_task_output_ids(candidate_task, artifacts_store, tasks_store)
        if artifact_id in owned_ids:
            return candidate_task, art
    return None, art
