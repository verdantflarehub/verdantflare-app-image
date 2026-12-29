"""Read-only Image cost estimates. Never download or upload media for pricing."""
from datetime import datetime, timezone
import json
import os
import re
from uuid import UUID

from jsonschema import Draft202012Validator

from . import muse, muse_budget

from .media_input import FIXED, TOOLS, bind_inputs
from .execution_fields import LIMITS as LIMITS, obsolete
from .providers import apimart, gemini, google_flow, grok, midjourney
from .providers.channel import ChannelRejected, ChannelUnavailable, ImageChannel
from .providers.quote_identity import budget_token
from .providers.codex import DEFAULT_IMAGE_MODEL
from .providers.gemini import DEFAULT_GEMINI_MODEL
from .providers.moss import MossProvider


SCHEMA = {
    "name": "image.budget",
    "description": "Estimate native costs without creating a job or reserving funds.",
    "inputSchema": {"type": "object", "required": ["tool", "arguments"], "additionalProperties": False,
                    "properties": {"tool": {"type": "string"}, "arguments": {"type": "object"}}},
}


def invalid(key):
    return {"error": {"code": "invalid_argument", "field": "arguments." + key}}


def workflow_quote(result, workflow, quote):
    """Accept only a single pinned invocation. Never copy raw provider metadata."""
    basis = quote.get("basis") if isinstance(quote, dict) else None
    if (not isinstance(basis, dict) or quote.get("tool") != "api.invoke"
            or basis.get("operation") != "api.invoke"
            or type(basis.get("count")) is not int or basis["count"] != 1
            or basis.get("output_modality") != "image"
            or any(basis.get(k) != workflow[k] for k in ("endpoint_slug", "version"))):
        return result
    specs = basis.get("specifications", [])
    if not isinstance(specs, list) or any(not isinstance(row, dict) for row in specs):
        return result
    keys = ("width", "height", "batch_size", "frames", "num_frames", "steps", "length")
    details = {k: workflow[k] for k in ("endpoint_slug", "version")}
    details["specifications"] = [{k: row[k] for k in keys if type(row.get(k)) is int and row[k] > 0}
                                 for row in specs]
    for key in ("node_count", "output_nodes", "media_count"):
        if type(basis.get(key)) is int:
            details[key] = basis[key]
    result["basis"]["workflow"] = details
    items = quote.get("items")
    if basis.get("local_only") is True:
        if (quote.get("status") == "free" and items == []
                and quote.get("points", False) is None and quote.get("reason", False) is None):
            result.update(status="free", items=[], points=None, reason=None)
        return result
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return result
    item = items[0]
    amount, unit = item.get("amount"), item.get("unit")
    if (item.get("source") != "comfyui" or "amount" not in item
            or (amount is not None and (not isinstance(amount, str)
                                        or not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", amount)))
            or (unit is not None and (not isinstance(unit, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,40}", unit)))
            or (amount is not None and not unit)):
        return result
    status = "estimated" if amount is not None else "unknown"
    reason = quote.get("reason")
    if quote.get("status") != status or (amount is not None and reason is not None):
        return result
    if status == "unknown" and reason not in (
        "worker_image_digest_unknown", "worker_image_digest_mismatch", "workflow_source_unverified",
    ):
        reason = "rate_unknown"
    # Only platform pricing can assign points. Keep the provider's native unit.
    result.update(status=status, items=[dict(source="comfyui", amount=amount, unit=unit)],
                  points=None, reason=reason)
    return result


def input_pixels(root, project, source):
    """Read exact project metadata only. ArtifactStore.get can probe media and write caches."""
    if root is None or not isinstance(source, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", source):
        return None
    from .project_paths import project_path
    try:
        path = project_path(root, project) / (source + ".json")
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            raw = stream.read(1048577)
        if len(raw) > 1048576:
            return None
        record = json.loads(raw)
    except (OSError, ValueError, RecursionError, RuntimeError):
        return None
    if not isinstance(record, dict) or record.get("project_id") != project or record.get("artifact_id") != source:
        return None
    meta = record.get("metadata")
    if isinstance(meta, dict):
        w, h = meta.get("width"), meta.get("height")
        if all(type(x) is int and 0 < x <= 2147483647 for x in (w, h)):
            return w * h
    return None


def internal_gpu(engine, queue):
    # An operator URL takes precedence over a direct worker, just as in submission.
    app, key, port = {
        "moss-image": ("image-moss", "IMAGEMOSS_OPERATOR_MCP_URL", 8000),
        "image-sr": ("image-sr", "IMAGESR_OPERATOR_MCP_URL", 8080),
        "faceswap": ("image-face-fusion", "FACEFUSION_OPERATOR_MCP_URL", 8000),
    }[engine]
    operator = os.environ.get(key, "").strip()
    if operator:
        return operator in (f"http://{app}-control:8080/mcp",
                            f"http://{app}-control.verdantflare-app.svc.cluster.local:8080/mcp")
    if engine == "faceswap":
        origin = os.environ.get("IMAGE_FACE_FUSION_API_URL", "http://image-face-fusion:8000").rstrip("/")
    else:
        provider = getattr(queue, "sr_provider" if engine == "image-sr" else "moss_provider", None)
        origin = getattr(provider, "base_url", None)
    return origin in (f"http://{app}:{port}", f"http://{app}.verdantflare-app.svc.cluster.local:{port}")


def channel_quote(result, channel, actor, model, operation, spec, *, flow_project=None):
    """Read a scoped catalog, then accept only a matching whole-order receipt."""
    if channel is None:
        return result
    item = result["items"][0]
    source = item["source"]
    allowed = (item["unit"],)
    request = dict(action="quote", operation=operation, model_id=model,
                   count=result["basis"]["count"], spec=spec)

    def read(data):
        if source == "google-flow":
            return channel.budget_request(flow_project, actor, data)
        return channel._request("POST", "/v1/budget", actor["organization_id"], data, timeout=3)

    try:
        if source in {"google", "grok"} and os.getenv(source.upper() + "_BUDGET_MODE", "shared") != "shared":
            if not isinstance(channel, ImageChannel):
                raise ChannelRejected("authorization_required")
            token = budget_token(source, channel.token)
            if token != channel.token:
                channel = ImageChannel(channel.endpoint, token, channel.client)
        catalog = read(dict(action="list", operation=operation))
        if (not isinstance(catalog, dict) or catalog.keys() != {"source", "models"}
                or catalog["source"] != source or not isinstance(catalog["models"], list)):
            return result
        if source in {"google-flow", "midjourney"}:
            if source == "midjourney" and not catalog["models"]:
                return dict(result, reason="budget_catalog_empty")
            parse = midjourney.budget_models if source == "midjourney" else google_flow.catalog_models
            models = parse(catalog["models"], operation)
            if models is None:
                return result
            if model not in models:
                return {"error": {"code": "capability_not_supported", "field": "arguments.model"}}
        rows = [row for row in catalog["models"] if isinstance(row, dict)
                and row.get("model_id") == model and row.get("operation") == operation]
        if len(rows) != 1 or "unit" not in rows[0] or rows[0]["unit"] not in allowed:
            return result
        row = rows[0]
        for key, value in spec.items():
            choices = row.get(key)
            if not isinstance(choices, list) or not any(type(x) is type(value) and x == value for x in choices):
                if source == "midjourney":
                    return invalid(key)
                return result
        quote = read(request)
    except ChannelRejected as exc:
        if source == "google-flow" and exc.code == "capability_not_supported":
            return {"error": {"code": exc.code, "field": "arguments.model"}}
        if exc.code in {"authorization_required", "forbidden", "project_access_denied"}:
            return {"error": {"code": exc.code}}
        return result
    except ChannelUnavailable:
        return result
    if not isinstance(quote, dict):
        return result
    fields = {"source", "model_id", "operation", "count", "status", "unit", "amount", "reason"}
    if quote.get("status") == "partial":
        fields.add("items")
    if (quote.keys() != fields or quote["source"] != source or type(quote["count"]) is not int
            or any(quote[key] != request[key] for key in ("model_id", "operation", "count"))
            or quote["unit"] not in allowed
            or row["unit"] is not None and quote["unit"] != row["unit"]):
        return result
    unit, status, reason = quote["unit"], quote.get("status"), quote["reason"]

    def valid_amount(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value)

    if status == "estimated":
        if unit and reason is None and valid_amount(quote["amount"]):
            item.update(unit=unit, amount=quote["amount"])
            result.update(status=status, reason=None)
    elif (status in ("unknown", "partial") and quote["amount"] is None
          and isinstance(reason, str) and re.fullmatch("[a-z][a-z0-9_]*", reason)):
        if status == "partial":
            parts = quote.get("items")
            if (not isinstance(parts, list) or not parts or any(
                    not isinstance(part, dict) or part.keys() != {"unit", "amount"}
                    or not part["unit"] or part["unit"] not in allowed or not valid_amount(part["amount"]) for part in parts)):
                return result
            if len({part["unit"] for part in parts}) != len(parts):
                return result
            result["items"][:0] = [dict(source=source, unit=part["unit"], amount=part["amount"]) for part in parts]
        item.update(unit=unit)
        result.update(status=status, reason=reason)
    return result


def estimate(tool, args, schema, authorize, infer, default_model, channel_for, comfyui_quote=None, *, artifact_root=None, queue=None):
    if not schema or tool == "image.budget":
        return {"error": {"code": "tool_not_found"}}
    error = obsolete(args)
    if error:
        return {"error": error}
    # TryOn knows the edit dimensions before it has read any original file.
    spec_only = tool == "image.edit" and "reference_count" in args
    if spec_only:
        required_keys = ("project_id", "engine", "model", "reference_count")
        for key in required_keys:
            if key not in args:
                return invalid(key)
        if set(args) != set(required_keys):
            return invalid("parameters")
        if not isinstance(args["project_id"], str) or not args["project_id"].strip():
            return invalid("project_id")
        if args["engine"] not in ("gemini", "codex"):
            return invalid("engine")
        if args["model"] != (DEFAULT_GEMINI_MODEL if args["engine"] == "gemini" else DEFAULT_IMAGE_MODEL):
            return invalid("model")
        if type(args["reference_count"]) is not int or not 1 <= args["reference_count"] <= 4:
            return invalid("reference_count")
    personal = tool in TOOLS - {"image.faceswap", "image.upscale"} and muse.selected(
        args.get("engine"), args.get("model"))
    if personal and args.get("engine") == "muse" and "engine" in schema.get("properties", {}):
        # Only the budget validator accepts this read-only engine.
        schema = {**schema, "properties": {**schema["properties"], "engine": {"const": "muse"}}}
    if not spec_only:
        required = [k for k in schema.get("required", []) if k != "idempotency_key"]
        for field in required:
            if field not in args:
                return invalid(field)
        validator = Draft202012Validator({**schema, "required": required, "additionalProperties": False})
        problem = next(validator.iter_errors(args), None)
        if problem:
            return invalid(str(next(iter(problem.path), "parameters")))
    # A lookup key identifies an existing submission, even for a read-only quote.
    if tool == "image.status" and "idempotency_key" in args:
        if not (args.get("project_id") or "").strip():
            return invalid("project_id")
        if not (args["idempotency_key"] or "").strip():
            return invalid("idempotency_key")
    elif tool in {"image.status", "image.result", "image.wait", "image.cancel"}:
        if not args.get("task_id", "").strip():
            return invalid("task_id")
    project = args.get("project_id")
    if (tool in TOOLS or "project_id" in schema.get("required", ())) and not (project or "").strip():
        return invalid("project_id")
    # Match the execution locators without opening task, photo or import stores.
    if tool == "image.archive_for_video":
        if not re.fullmatch(r"imgtask-[0-9a-f]{16}", args["task_id"]):
            return invalid("task_id")
        if not re.fullmatch(r"[0-9a-f]{64}", args["expected_sha256"]):
            return invalid("expected_sha256")
    elif tool == "image.faceswap_status":
        if not re.fullmatch(r"[0-9a-f]{32}", args["request_id"]):
            return invalid("request_id")
    elif tool == "image.import_delete":
        from .imports import IMPORT_ID, SHA256, UUID7
        if "import_id" in args:
            if not IMPORT_ID.fullmatch(args["import_id"]) or set(args) - {"project_id", "import_id"}:
                return invalid("import_id")
        else:
            if not args.get("idempotency_key"):
                return invalid("idempotency_key")
            if not SHA256.fullmatch(args.get("sha256", "")):
                return invalid("sha256")
            if not UUID7.fullmatch(args.get("source_version_id", "")):
                return invalid("source_version_id")
    if project:
        try:
            actor = authorize(project)
        except ValueError:
            return {"error": {"code": "project_access_denied"}}
    basis = {"count": 1}
    result = {"tool": tool, "estimated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
              "basis": basis, "status": "free", "items": [], "reason": None, "points": None}
    if tool not in TOOLS:
        return result
    try:
        bind_inputs(args, lambda project, ids: {i: i for i in ids})
    except ValueError:
        return invalid("media")
    engine = "muse" if personal else infer(args.get("engine", "codex"), args.get("model"))
    if tool == "image.create_set":
        prompts = args.get("prompts", [])
        if not 1 <= len(prompts) <= 12 or not all(p.strip() for p in prompts):
            return invalid("prompts")
        if engine != "codex" and not personal:
            return invalid("engine")
        basis["count"] = len(prompts)
    elif tool in {"image.faceswap", "image.upscale"}:
        engine = "faceswap" if tool == "image.faceswap" else "image-sr"
    elif not spec_only and not args.get("prompt", "").strip():
        return invalid("prompt")
    sources = {"codex": ("chatgpt", None), "gemini": ("google", "USD"),
               "grok": ("grok", "USD"), "apimart": ("apimart", "USD"),
               "google-flow": ("google-flow", "credits"), "midjourney": ("midjourney", "gpu_minutes"),
               "comfyui": ("comfyui", None), "moss-image": ("image-moss", None),
               "faceswap": ("image-face-fusion", None), "image-sr": ("image-sr", None)}
    if not personal and engine not in sources:
        return invalid("engine")
    action = {"image.edit": "edit", "image.inpaint": "inpaint", "image.upscale": "upscale",
              "image.faceswap": "faceswap"}.get(tool, "generate")
    refs = args.get("reference_artifact_ids") or args.get("reference_images") or []
    reference_count = args["reference_count"] if spec_only else len(refs)
    basis.update(engine=engine, action=action, reference_count=reference_count)
    model = args.get("model")
    if not model and not personal:
        model = default_model(engine, action)
    if model and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", model):
        basis["model"] = model
    if not personal and action == "generate" and engine != "comfyui":
        basis["aspect_ratio"] = "16:9"
        if engine not in {"google-flow", "midjourney"}:
            basis["resolution"] = "2k"
    if engine in {"codex", "gemini"}:
        basis["quality"] = "high" if action == "generate" else "auto"
    for key in ("aspect_ratio", "resolution", "quality", "size", "width", "height", "speed"):
        value = args.get(key)
        if type(value) is int or isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,32}", value):
            basis[key] = value
    if personal:
        return muse_budget.quote(result, actor, project, args)
    source, unit = sources[engine]
    if args.get("upscale") is not None and engine not in {"google-flow", "apimart"}:
        return invalid("upscale")
    account = args.get("channel_account_id")
    if account is not None and engine in {"codex", "gemini", "grok", "apimart"}:
        # Match the queue's UUID check locally. Rates never need an account identifier.
        try:
            UUID(account)
        except ValueError:
            return invalid("channel_account_id")
    item = {"source": source, "unit": unit, "amount": None}
    result.update(items=[item], status="unknown", reason="estimate_unavailable")
    if engine in {"moss-image", "image-sr", "faceswap"}:
        result["reason"] = "rate_unknown"
        if engine == "image-sr":
            basis.update(scale=args.get("scale", 2), repeat_passes=1,
                         input_pixels=input_pixels(artifact_root, project, args["source_artifact_id"]))
        elif engine == "faceswap":
            basis.update(swaps=1, restore_face=args.get("restore_face", True))
        else:
            params = dict(args, action=action)
            if action == "generate":
                params.setdefault("aspect_ratio", "16:9")
                params.setdefault("resolution", "2k")
            try:
                normalized = MossProvider().normalize(params)
            except ValueError:
                return invalid("parameters")
            basis.update(width=normalized["width"], height=normalized["height"])
            # Explicit pixels override the generation presets.
            if "width" in args or "height" in args:
                basis.pop("aspect_ratio", None)
                basis.pop("resolution", None)
        if internal_gpu(engine, queue):
            result.update(status="free", items=[], reason=None)
        return result
    if engine == "comfyui" and comfyui_quote:
        try:
            workflow, quote = comfyui_quote(args, project)
        except ChannelRejected as exc:
            if exc.code in {"authorization_required", "forbidden"}:
                return {"error": {"code": exc.code}}
            return result
        except PermissionError:
            return {"error": {"code": "project_access_denied"}}
        except ValueError as exc:
            if str(exc) in {"comfyui_not_configured", "comfyui_workflow_unavailable"}:
                return result
            return invalid("parameters")
        return workflow_quote(result, workflow, quote)
    if engine in {"codex", "gemini", "grok"}:
        if engine == "gemini":
            field = gemini.unsupported_image_field(dict(args, action=action, model=model))
            if field:
                return invalid(field)
            model = basis["model"] = DEFAULT_GEMINI_MODEL
        if engine in {"codex", "gemini"}:
            # The channel submission deduplicates the source and all reference aliases.
            if spec_only:
                # TryOn may add a face swap after the edit. Report its route
                # separately, without adding it to the provider request.
                basis["face_lock_internal"] = internal_gpu("faceswap", queue)
                image_count = reference_count + 1
            else:
                ids = [args.get("source_artifact_id"), *(args.get("reference_artifact_ids") or []),
                       *(args.get("reference_images") or [])]
                image_count = len({value for value in ids if value})
            if image_count or action == "inpaint":
                action = "edit"
            basis["channel_operation"] = "image." + action
            basis["reference_count"] = image_count - int(tool in {"image.edit", "image.inpaint"})
        if engine == "codex":
            # Explicit inquiries still receive a typed reply. No membership lookup
            # or quote is needed to create, edit, inpaint or submit a set.
            result["reason"] = "chatgpt_budget_exempt"
            return result
        if engine == "gemini":
            basis.setdefault("resolution", "2k")
            spec = dict(resolution=basis["resolution"].lower(), reference_count=image_count)
            if "aspect_ratio" in basis:
                spec["aspect_ratio"] = basis["aspect_ratio"]
        else:
            if reference_count:
                return invalid("reference_artifact_ids")
            if model not in grok.IMAGE_MODELS:
                return invalid("model")
            field = grok.unsupported_image_field(dict(args, action=action,
                                                      instructions=(args.get("instructions") or "").strip()))
            if field:
                return invalid(field)
            basis["resolution"] = args.get("resolution") or "2k"
            spec = {"resolution": basis["resolution"]}
            if action == "generate":
                spec["aspect_ratio"] = basis["aspect_ratio"]
            else:
                basis.pop("aspect_ratio", None)
        if action not in {"generate", "edit"}:
            return result
        return channel_quote(result, channel_for(engine), actor, model, "image." + action, spec)
    if engine == "google-flow":
        params = {k: v for k, v in args.items() if k not in {
            "project_id", "idempotency_key", "engine", "wait_seconds"}}
        # Public references were validated above. Flow execution expects local bindings.
        count = sum(len(params.pop(key, []) or []) for key in ("reference_images", "reference_artifact_ids"))
        count += int(bool(params.pop("source_artifact_id", None)))
        if count > 3:
            return invalid("reference_artifact_ids")
        try:
            spec = google_flow.normalize(dict(params, model=model, action=action,
                                              aspect_ratio=basis.get("aspect_ratio")))
        except ValueError as exc:
            if str(exc) == "invalid_channel_account_id":
                return invalid("channel_account_id")
            return invalid("parameters")
        basis.update(model=spec["model"], aspect_ratio=spec["aspect_ratio"],
                     reference_count=count)
        if "upscale" in spec:
            basis["upscale"] = spec["upscale"]
        dimensions = dict(aspect_ratio=spec["aspect_ratio"], reference_count=count)
        if "upscale" in spec:
            dimensions["upscale"] = spec["upscale"]
        operation = "image.edit" if count or action == "edit" else "image.generate"
        return channel_quote(result, channel_for(engine), actor, spec["model"], operation,
                             dimensions, flow_project=project)
    if engine in {"midjourney", "apimart"}:
        channel = channel_for(engine)
        params = {k: v for k, v in args.items() if k not in {
            "project_id", "idempotency_key", "engine", "wait_seconds"}}
        try:
            normalize = midjourney.normalize if engine == "midjourney" else apimart.normalize_apimart_params
            # Quotes validate pinned references without resolving or staging local media.
            spec = normalize(dict(params, model=model, action=action), style_id_pattern=FIXED)
        except ValueError as exc:
            if str(exc) == "invalid_channel_account_id":
                return invalid("channel_account_id")
            return invalid("parameters")
        basis["model"] = spec["model"]
        fields = ("speed", "stealth") if engine == "midjourney" else ("speed",)
        pricing = {key: spec[key] for key in fields if key in spec}
        basis.update(pricing)
        return channel_quote(result, channel, actor, spec["model"], "image." + action, pricing)
    return result
