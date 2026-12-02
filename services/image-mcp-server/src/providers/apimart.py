"""APIMart Midjourney v8.2 / Niji 8 metadata and parameter normalization."""
from __future__ import annotations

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
    return p
