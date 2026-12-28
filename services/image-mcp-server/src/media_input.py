"""Validate public media arguments before resolving any local binding."""
import re

from .imports import UUID7
from .providers.moss import validate_moss_layout

TOOLS = {"image.generate", "image.create", "image.create_set", "image.edit", "image.inpaint",
         "image.faceswap", "image.upscale"}
SINGLE = {"source_artifact_id", "target_artifact_id", "source_identity_artifact_id",
          "mask_artifact_id", "face_reference_artifact_id", "mask"}
MULTI = {"reference_images", "reference_artifact_ids"}
FIXED = "^vfa1_" + UUID7.pattern + "$"


def public_schema(name, schema):
    if name not in TOOLS and name != "image.import":
        return schema
    props = dict(schema["properties"])
    props.pop("cref", None)
    for key in SINGLE & props.keys():
        props[key] = {"type": "string", "pattern": FIXED}
    for key in MULTI & props.keys():
        props[key] = {"type": "array", "items": {"type": "string", "pattern": FIXED}}
    if "style_references" in props:
        props["style_references"] = {"type": "array", "minItems": 1, "maxItems": 4,
            "items": {"type": "object", "additionalProperties": False, "required": ["artifact_id", "weight"],
                      "properties": {"artifact_id": {"type": "string", "pattern": FIXED},
                                     "weight": {"type": "integer", "minimum": 1, "maximum": 100}}}}
    if "sref" in props:
        props["sref"] = {"type": "string", "description": "Numeric style codes or random"}
    return {**schema, "properties": props, "additionalProperties": False}


def bind_inputs(args, resolve):
    ids = []
    for key, value in args.items():
        if value is None:
            continue
        if isinstance(value, str) and re.search(r"(?i)(?:https?|file|ftp|blob)://|data:[^,]*;base64,", value):
            raise ValueError("transport_not_allowed")
        if key in SINGLE:
            ids.append(value)
        elif key in MULTI:
            if not isinstance(value, list) or len(value) > 32:
                raise ValueError("invalid_references")
            ids.extend(value)
        elif key == "style_references":
            if not isinstance(value, list) or not 1 <= len(value) <= 4:
                raise ValueError("invalid_style_references")
            for entry in value:
                if (not isinstance(entry, dict) or set(entry) != {"artifact_id", "weight"}
                        or type(entry["weight"]) is not int or not 1 <= entry["weight"] <= 100):
                    raise ValueError("invalid_style_references")
                ids.append(entry["artifact_id"])
        elif key == "sref":
            if not isinstance(value, str) or not all(re.fullmatch("[0-9]+|random", t, re.I) for t in value.split()):
                raise ValueError("invalid_sref")
        elif key == "layout":
            validate_moss_layout(value)
            for text in [value["meta"], *(entry["desc"] for entry in value["items"])]:
                if re.search("://|data:|file:|art-[a-f0-9]{16}|vfa1_", text, re.I):
                    raise ValueError("invalid_layout_reference")
        elif key == "workflow_params":
            if not isinstance(value, dict) or any(
                    re.search("artifact|image|mask|ref|url|path|file|content|base64|bytes", k, re.I)
                    or isinstance(v, (dict, list)) or isinstance(v, str) and
                    re.search("://|data:|file:|art-|vfa1_|[/\\\\]", v, re.I) for k, v in value.items()):
                raise ValueError("invalid_workflow_parameter")
        elif key == "prompts":
            if not isinstance(value, list) or not all(isinstance(t, str) and not re.search(
                    r"(?i)(?:https?|file|ftp|blob)://|data:[^,]*;base64,", t) for t in value):
                raise ValueError("invalid_prompts")
        elif key == "cref" or isinstance(value, (list, dict)):
            raise ValueError("invalid_media_argument")

    if not all(isinstance(i, str) and re.fullmatch(FIXED, i) for i in ids):
        raise ValueError("invalid_station_reference")
    if not ids:
        return args
    project = args.get("project_id")
    if not isinstance(project, str) or not project:
        raise ValueError("project_required")
    native = resolve(project, dict.fromkeys(ids))
    bound = dict(args)
    for key, value in args.items():
        if value is None:
            continue
        if key in SINGLE:
            bound[key] = native[value]
        elif key in MULTI:
            bound[key] = [native[i] for i in value]
        elif key == "style_references":
            bound[key] = [dict(entry, artifact_id=native[entry["artifact_id"]]) for entry in value]
    return bound


# Only explicitly public fields may reach either representation of an MCP result.
_FIELDS = set("""
task_id project_id order_id request_id session_id status phase engine model duration_seconds
turn index output_index result_kind generation collection validation delivery can_recover
width height expected_aspect_ratio sha256 size size_bytes mime media_type received_count
available_count output_count readable_count missing_count partial mismatch_count collection_failed
cancellation_requested completed failed pending canceled total count limit offset has_more
upstream_request_count rating error_code code retryable success needs_attention
created_at execution_started_at updated_at
""".split())
_GROUPS = {"outputs", "tasks", "items", "results", "orders", "order", "execution_proof",
           "result", "error", "turns", "images", "summary"}


def public_result(payload):
    result = {}
    for key, value in payload.items():
        if key in _GROUPS and isinstance(value, dict):
            result[key] = public_result(value)
        elif key in _GROUPS and isinstance(value, list):
            result[key] = [public_result(item) for item in value if isinstance(item, dict)]
        elif key in _FIELDS or key == "error":
            if value is None or type(value) in (int, float, bool):
                result[key] = value
            elif key in {"mime", "media_type"} and value in ("image/png", "image/jpeg", "image/webp"):
                result[key] = value
            elif (isinstance(value, str) and re.fullmatch("[a-zA-Z0-9_.:-]{1,128}", value)
                  and not value.lower().startswith(("art-", "data:", "file:"))):
                result[key] = value
    receipt = payload.get("station_receipt") or {}
    fixed = receipt.get("artifact_id") if isinstance(receipt, dict) else None
    if isinstance(fixed, str) and re.fullmatch(FIXED, fixed):
        result["artifact_id"] = fixed
        if "orientation" in payload and "aspect_ratio" in payload:
            from .muse import display_specs
            try:
                result.update(display_specs(payload))
            except ValueError:
                pass  # Never copy malformed metadata through the public field filter.
    elif "artifact_id" in (result.get("result") or {}):
        result["artifact_id"] = result["result"]["artifact_id"]
    elif payload.get("artifact_id") and "outputs" in payload:
        result["archive_required"] = True
    return result
