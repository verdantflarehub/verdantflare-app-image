"""Personal Muse is catalog-only. Never infer a different execution channel."""
import re
from fractions import Fraction

from .execution_fields import LIMITS


_ORDER_CONTROLS = frozenset(LIMITS)


def selected(channel, model):
    if isinstance(channel, str) and channel.strip().lower() == "muse":
        return True
    if not isinstance(model, str):
        return False
    name = model.strip().lower()
    return bool(re.fullmatch(r"muse(?:[-_ .:]+(?:image|video)(?:[-_ .:]+[a-z0-9]+)*)?", name))


def display_specs(info):
    """Keep encoded dimensions intact. EXIF 5 through 8 exchange the display axes."""
    w, h, orientation = (info.get(k) for k in ("width", "height", "orientation"))
    if any(type(v) is not int or v < 1 for v in (w, h, orientation)) or orientation > 8:
        raise ValueError("invalid_image_specs")
    ratio = Fraction(h, w) if orientation >= 5 else Fraction(w, h)
    if info.get("aspect_ratio") != f"{ratio.numerator}:{ratio.denominator}":
        raise ValueError("invalid_image_specs")
    return dict(orientation=orientation, aspect_ratio=info["aspect_ratio"])


def catalog_notices(capabilities):
    """Keep website information separate from selectable queue engines."""
    if not isinstance(capabilities, dict):
        return []
    notices = capabilities.get("catalog_notices", [
        {"channel_id": "muse", "media": "image", "state": "website_only"}
    ])
    if not isinstance(notices, list) or not notices:
        return []
    engines = capabilities.get("engines", [])
    if not isinstance(engines, list):
        return []
    for engine in engines:
        if not isinstance(engine, dict) or not engine.get("engine"):
            continue
        if str(engine.get("channel") or engine["engine"]).lower() != "muse":
            continue
        models = engine.get("supported_models")
        if not isinstance(models, list):
            catalog = engine.get("model_catalog")
            models = [item["model_id"] for item in catalog if isinstance(item, dict)
                      and item.get("model_id")] if isinstance(catalog, list) else []
            if not models:
                models = [engine.get("model")]
        if any(isinstance(model, str) and model.strip() for model in models):
            return [item for item in notices if isinstance(item, dict)
                    and not (item.get("channel_id") == "muse" and item.get("media") == "image")]
    return list(notices)


def unavailable():
    return {"error": {"code": "channel_unavailable", "channel": "muse",
                      "reason_code": "website_only", "retryable": False}}


def submit_intent(orders, *, task, key, account, model, operation, parameters):
    """Private host adapter only. No public MCP tool admits live Muse jobs."""
    if orders.media != "image" or operation not in ("generate", "edit"):
        raise ValueError("wrong_domain")
    if not isinstance(parameters, dict) or parameters.get("engine") != "muse":
        raise ValueError("wrong_channel")
    if (not isinstance(model, str) or model != parameters.get("model")
            or not re.fullmatch(r"muse-image(?:-[a-z0-9]+)*", model)):
        raise ValueError("wrong_model")
    if not _ORDER_CONTROLS.isdisjoint(parameters):
        raise ValueError("unsupported_parameter")
    return orders.submit(task=task, key=key, account=account, model=model,
                         operation=operation, parameters=parameters)
