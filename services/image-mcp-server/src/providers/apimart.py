"""APIMart Midjourney v9 / v8.2 / Niji 8 metadata and parameter normalization."""
from __future__ import annotations

import re
from urllib.parse import urlsplit

DEFAULT_APIMART_MODEL = "midjourney-v8.2"
SUPPORTED_APIMART_MODELS = ("midjourney-v9", "midjourney-v8.2", "midjourney-niji-8")
APIMART_ASPECT_RATIOS = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3")
APIMART_SPEEDS = ("fast", "relax", "turbo")
_INLINE_DRAFT = re.compile(r"(?:^|\s)--draft(?:\s|$)", re.IGNORECASE)
_INLINE_STYLE_RAW = re.compile(r"(?:^|\s)--style\s+raw(?:\s|$)", re.IGNORECASE)
_INLINE_THINKING = re.compile(r"(?:^|\s)--thinking(?:\s|$)", re.IGNORECASE)
_SREF_TOKEN = re.compile(r"^(?:\d+|random)$", re.IGNORECASE)

APIMART_MODEL_CATALOG = (
    {
        "model_id": "midjourney-v9",
        "display_name": "Midjourney v9",
        "card_title": "Midjourney v9",
        "card_group": "midjourney-v9",
        "operations": ["image.generate"],
        "execution_state": "enabled",
    },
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
    default_model = "midjourney-v8.2" if p.get("action") == "edit" else DEFAULT_APIMART_MODEL
    model = p.get("model") or default_model
    if model not in SUPPORTED_APIMART_MODELS:
        raise ValueError("capability_not_supported")
    if p.get("action") == "edit" and model == "midjourney-v9":
        raise ValueError("capability_not_supported")
    p["model"] = model
    prompt = p.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("invalid_prompt")
    if re.search(r"(?:^|\s)--(?:v|niji|iw)\b", prompt, re.I) or any(k in p for k in ("style_weights", "styles")):
        raise ValueError("unsupported_parameter")
    if p.get("action") == "edit" and _INLINE_DRAFT.search(prompt):
        raise ValueError("unsupported_parameter")
    if model in ("midjourney-v9", "midjourney-v8.2") and _INLINE_STYLE_RAW.search(prompt):
        raise ValueError("unsupported_parameter")
    if model != "midjourney-v9" and (p.get("thinking") is True or _INLINE_THINKING.search(prompt)):
        raise ValueError("unsupported_parameter")
    if model == "midjourney-niji-8" and (p.get("cref") is not None or p.get("cw") is not None):
        raise ValueError("unsupported_parameter")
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
    for key, low, high in (
        ("stylize", 0, 1000),
        ("chaos", 0, 100),
        ("weird", 0, 3000),
        ("seed", 0, 4294967295),
        ("sw", 0, 1000),
        ("cw", 0, 100),
        ("upscale_index", 1, 4),
    ):
        val = p.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or val < low or val > high:
                raise ValueError("unsupported_parameter")
    iw = p.get("iw")
    if iw is not None:
        limit = 2 if model == "midjourney-niji-8" else 3
        if type(iw) not in (int, float) or not 0 <= iw <= limit:
            raise ValueError("unsupported_parameter")
    if "style_references" in p:
        refs = p["style_references"]
        if not isinstance(refs, list) or not 1 <= len(refs) <= 4:
            raise ValueError("invalid_style_references")
        seen = set()
        for ref in refs:
            if (not isinstance(ref, dict) or set(ref) != {"artifact_id", "weight"}
                    or not isinstance(ref["artifact_id"], str)
                    or not re.fullmatch(r"art-[0-9a-f]{16}", ref["artifact_id"])
                    or ref["artifact_id"] in seen
                    or type(ref["weight"]) is not int or not 1 <= ref["weight"] <= 100):
                raise ValueError("invalid_style_references")
            seen.add(ref["artifact_id"])
        if re.search(r"(?:^|\s)--(?:sref|sw)\b", prompt, re.I):
            raise ValueError("unsupported_parameter")
        p.setdefault("sw", 100)
    sref = p.get("sref")
    if sref is not None and sref != "":
        if not isinstance(sref, str) or len(sref.strip()) > 4096:
            raise ValueError("unsupported_parameter")
        tokens = sref.strip().split()
        if not tokens or len(tokens) > 16:
            raise ValueError("unsupported_parameter")
        for tok in tokens:
            if not _SREF_TOKEN.match(tok):
                parsed = urlsplit(tok)
                if parsed.scheme != "https" or not parsed.hostname:
                    raise ValueError("unsupported_parameter")
        p["sref"] = " ".join(tokens)
    cref = p.get("cref")
    if cref is not None and cref != "":
        if not isinstance(cref, str):
            raise ValueError("unsupported_parameter")
        parsed = urlsplit(cref.strip())
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("unsupported_parameter")
        p["cref"] = cref.strip()
    for key, max_len in (("negative_prompt", 2000), ("personalize", 512)):
        val = p.get(key)
        if val is not None and val != "":
            if not isinstance(val, str) or len(val.strip()) > max_len:
                raise ValueError("unsupported_parameter")
            p[key] = val.strip()
    for flag in ("hd", "raw", "thinking"):
        val = p.get(flag)
        if val is not None:
            if not isinstance(val, bool):
                raise ValueError("unsupported_parameter")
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
