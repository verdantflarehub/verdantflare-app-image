"""APIMart Midjourney v8.2 / Niji 8 metadata and parameter normalization."""
from __future__ import annotations

from urllib.parse import urlsplit

DEFAULT_APIMART_MODEL = "midjourney-v8.2"
SUPPORTED_APIMART_MODELS = ("midjourney-v8.2", "midjourney-niji-8")
APIMART_ASPECT_RATIOS = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3")
APIMART_SPEEDS = ("fast", "relax", "turbo")

APIMART_MODEL_CATALOG = (
    {
        "model_id": "midjourney-v8.2",
        "display_name": "Midjourney v8.2",
        "card_title": "Midjourney v8.2",
        "card_group": "midjourney-v8.2",
        "operations": ["image.generate", "image.edit"],
        "execution_state": "enabled",
    },
    {
        "model_id": "midjourney-niji-8",
        "display_name": "Midjourney Niji 8",
        "card_title": "Midjourney Niji 8",
        "card_group": "midjourney-niji-8",
        "operations": ["image.generate", "image.edit"],
        "execution_state": "enabled",
    },
)


def normalize_apimart_params(params: dict) -> dict:
    p = dict(params)
    if p.get("action") == "inpaint" or p.get("mask_artifact_id") is not None or p.get("mask") is not None:
        raise ValueError("unsupported_parameter")
    model = p.get("model") or DEFAULT_APIMART_MODEL
    if model not in SUPPORTED_APIMART_MODELS:
        raise ValueError("capability_not_supported")
    p["model"] = model
    prompt = p.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("invalid_prompt")
    aspect_ratio = p.get("aspect_ratio")
    if aspect_ratio is not None and aspect_ratio not in APIMART_ASPECT_RATIOS:
        raise ValueError("unsupported_aspect_ratio")
    speed = p.get("speed")
    if speed is not None:
        if not isinstance(speed, str) or speed.lower() not in APIMART_SPEEDS:
            raise ValueError("unsupported_parameter")
        p["speed"] = speed.lower()
    else:
        p["speed"] = "fast"
    for key, low, high in (("stylize", 0, 1000), ("chaos", 0, 100), ("seed", 0, 4294967295), ("cw", 0, 100), ("upscale_index", 1, 4)):
        val = p.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or val < low or val > high:
                raise ValueError("unsupported_parameter")
    for key in ("sref", "cref"):
        val = p.get(key)
        if val is not None and val != "":
            if not isinstance(val, str):
                raise ValueError("unsupported_parameter")
            parsed = urlsplit(val.strip())
            if parsed.scheme != "https" or not parsed.hostname:
                raise ValueError("unsupported_parameter")
            p[key] = val.strip()
    if p.get("upscale") is not None:
        raw_up = p["upscale"]
        if isinstance(raw_up, bool):
            p["upscale"] = raw_up
        elif isinstance(raw_up, str) and raw_up.strip().lower() in {"2k", "4k", "true", "1", "yes"}:
            p["upscale"] = True
        elif isinstance(raw_up, str) and raw_up.strip().lower() in {"", "false", "0", "no"}:
            p["upscale"] = False
        else:
            raise ValueError("unsupported_parameter")
    return p
