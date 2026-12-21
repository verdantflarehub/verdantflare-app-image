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
