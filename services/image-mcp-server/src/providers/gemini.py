from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

UNIVERSAL_CONSTRAINTS = (
    "No text, no letters, no words, no typography, no watermarks anywhere in the image. "
    "Pure illustrative and cinematic visual artwork."
)
FIX_TEXT = "The image is purely visual artwork with absolutely NO text, labels, words, or letters."
DEFAULT_GEMINI_MODEL = "gemini-nano-banana-3"
ADVERTISED_GEMINI_MODELS = (
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3-pro-image",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite-image",
)
SUPPORTED_GEMINI_MODELS = {
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-lite-image",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-image-preview",
    "gemini-3-pro-image-preview",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
}
GEMINI_MODEL_ALIASES = {
    "gemini-3.1-flash-image-preview": "gemini-3.1-flash-image",
    "gemini-3-pro-image-preview": "gemini-3-pro-image",
}
GEMINI_MODEL_CATALOG = (
    {
        "model_id": "gemini-nano-banana-3",
        "display_name": "Nano Banana 3",
        "official_title": "Gemini Nano Banana 3",
        "model_logo": "nano-banana.png",
        "model_logo_mime": "image/png",
        "mark": "NB3",
        "biz": "新一代主力图像生成与分层编辑（默认）",
        "price_per_image_usd": "0.0336",
        "pricing_line": "Text: $1.50 / $7.50 · Image: 1K $0.0336 / 2K $0.0504 / 4K $0.1134",
        "release_meta": "发布: 2026-12-08 · 支持分层/SVG/对象级精修",
        "desc": "Google 最新一代多模态生图与精修模型 (Gemini Nano Banana 3)，支持 3–6 层自动分层、可编辑 SVG、对象级局部修改与物理阴影倒影联动。",
    },
    {
        "model_id": "gemini-nano-banana-2.1",
        "display_name": "Nano Banana 2.1",
        "official_title": "Gemini Nano Banana 2.1",
        "model_logo": "nano-banana.png",
        "model_logo_mime": "image/png",
        "mark": "NB2",
        "biz": "主力图像生成（默认）",
        "price_per_image_usd": "0.0336",
        "pricing_line": "Text: $1.50 / $7.50 · Image: 1K $0.0336 / 2K $0.0504 / 4K $0.1134",
        "release_meta": "发布: 2026-10-06 · 知识截止: 2025-01",
        "desc": "Google 新一代 Flash 级高保真多模态生图与编辑模型 (Gemini Nano Banana 2.1)，兼具增强事实准确性、高视觉保真度与多轮一致性。",
    },
    {
        "model_id": "gemini-3-pro-image",
        "display_name": "Nano Banana Pro",
        "official_title": "Gemini 3 Pro Image",
        "model_logo": "nano-banana.png",
        "model_logo_mime": "image/png",
        "mark": "GP3",
        "biz": "旗舰图像生成",
        "price_per_image_usd": "0.1344",
        "pricing_line": "Text: $2.00 / $12.00 · Image: 1K/2K $0.1344 / 4K $0.24",
        "release_meta": "发布: 2026-05-29 · 知识截止: 2025-01",
        "desc": "Google 旗舰光学摄影感多模态生图与编辑模型 (Gemini 3 Pro Image)，具备强空间肢体理解与复杂长提示词遵循能力。",
    },
    {
        "model_id": "gemini-3.1-flash-image",
        "display_name": "Nano Banana 2",
        "official_title": "Gemini 3.1 Flash Image",
        "model_logo": "nano-banana.png",
        "model_logo_mime": "image/png",
        "mark": "GF3",
        "biz": "极速图像生成",
        "price_per_image_usd": "0.0672",
        "pricing_line": "Text: $0.50 / $3.00 · Image: 1K $0.0672 / 2K $0.1008 / 4K $0.1512",
        "release_meta": "发布: 2026-05-29 · 知识截止: 2025-01",
        "desc": "Google Pro 级视觉智能与 Flash 级效率生图底座 (Gemini 3.1 Flash Image)，支持多参考图融合与现实锚定生成。",
    },
    {
        "model_id": "gemini-3.1-flash-lite-image",
        "display_name": "Nano Banana 2 Lite",
        "official_title": "Gemini 3.1 Flash Lite Image",
        "model_logo": "nano-banana.png",
        "model_logo_mime": "image/png",
        "mark": "GFL",
        "biz": "轻量规模生成",
        "price_per_image_usd": "0.0336",
        "pricing_line": "Text: $0.25 / $1.50 · Image: Input $0.25 / Output $0.0336/张",
        "release_meta": "发布: 2026-07-01 · 知识截止: 2025-01",
        "desc": "Google 最具性价比的轻量级图像生成与编辑底座 (Gemini 3.1 Flash Lite Image)，面向大规模高并发草图与分镜出图。",
    },
)
GEMINI_COMPAT_MODEL_CATALOG = (
    {
        "model_id": "gemini-2.5-flash-image",
        "display_name": "Nano Banana",
        "official_title": "Gemini 2.5 Flash Image",
        "model_logo": "nano-banana.png",
        "model_logo_mime": "image/png",
        "mark": "GF2",
        "biz": "经典图像生成（兼容保留）",
        "price_per_image_usd": "0.039",
        "pricing_line": "Paid · 历史任务兼容保留（新任务默认路由 Nano Banana 2.1）",
        "release_meta": "Gemini 2.5 系列 · 兼容保留",
        "desc": "Google 初代 Nano Banana 原生多模态生图与编辑模型 (Gemini 2.5 Flash Image)，供存量任务复现与兼容调用。",
    },
)
GOOGLE_SUPPORTED_ASPECT_RATIOS = {"1:1", "3:4", "4:3", "9:16", "16:9"}
ASPECT_RATIO_FALLBACK_MAP: dict[str, tuple[str, str]] = {
    "2:3": ("3:4", "[Vertical Portrait 2:3 / 3:4 Aspect Ratio]"),
    "3:2": ("4:3", "[Horizontal Landscape 3:2 / 4:3 Aspect Ratio]"),
}


class GeminiProviderError(Exception):
    pass


def _normalize_aspect_ratio(aspect_ratio: str | None) -> tuple[str | None, str | None]:
    if not aspect_ratio or not isinstance(aspect_ratio, str):
        return None, None
    ratio = aspect_ratio.strip()
    if not ratio:
        return None, None
    if ratio in GOOGLE_SUPPORTED_ASPECT_RATIOS:
        return ratio, None
    if ratio in ASPECT_RATIO_FALLBACK_MAP:
        return ASPECT_RATIO_FALLBACK_MAP[ratio]
    return None, f"[Aspect Ratio {ratio}]"



def _detect_mime_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and b"WEBP" in data[:12]:
        return "image/webp"
    return "image/png"


class GeminiProvider:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        anthropic_base_url: str | None = None,
        anthropic_token: str | None = None,
        proxy_url: str | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        self.base_url = (
            base_url
            or os.environ.get("GEMINI_BASE_URL")
            or "https://generativelanguage.googleapis.com"
        ).rstrip("/")

        self.anthropic_base_url = (
            anthropic_base_url or os.environ.get("ANTHROPIC_BASE_URL") or ""
        ).rstrip("/")
        self.anthropic_token = (
            anthropic_token or os.environ.get("ANTHROPIC_AUTH_TOKEN") or ""
        ).strip()
        # Google AI Studio 在部分集群需要显式 HTTP CONNECT 代理；使用专用
        # GEMINI_PROXY_URL，避免把所有供应商请求隐式改走海外代理。
        self.proxy_url = (
            proxy_url
            or os.environ.get("GEMINI_PROXY_URL")
            or os.environ.get("GEMINI_HTTPS_PROXY")
            or ""
        ).strip().rstrip("/")

    def _urlopen(self, request: urllib.request.Request, timeout: int):
        if not self.proxy_url:
            return urllib.request.urlopen(request, timeout=timeout)
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler(
                {"http": self.proxy_url, "https": self.proxy_url}
            )
        )
        return opener.open(request, timeout=timeout)

    def _ensure_auth(self) -> str:
        """返回鉴权通道: 优先使用 'google' 原生通道，回退到 'anthropic'"""
        if self.api_key:
            return "google"
        if self.anthropic_base_url and self.anthropic_token:
            return "anthropic"
        raise GeminiProviderError(
            "缺少有效的 Gemini API 凭据，请配置 GEMINI_API_KEY (+ GEMINI_BASE_URL) 或 ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN"
        )

    def _extract_image_bytes(self, data: dict[str, Any]) -> bytes:
        # 1. Anthropic 格式
        content = data.get("content", [])
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "image":
                    src = block.get("source", {})
                    if src.get("type") == "base64" and src.get("data"):
                        return base64.b64decode(src["data"])
                elif btype == "text":
                    text = block.get("text", "")
                    m = re.search(r"data:image\/(?:png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)", text)
                    if m:
                        b64_clean = re.sub(r"\s+", "", m.group(1))
                        return base64.b64decode(b64_clean)

        # 2. Google REST 格式
        candidates = data.get("candidates", [])
        for cand in candidates:
            finish_reason = cand.get("finishReason")
            if finish_reason in ("IMAGE_SAFETY", "SAFETY"):
                raise GeminiProviderError(f"Gemini 安全审核拦截 (finishReason: {finish_reason})：内容触发了云端安全策略")
            if finish_reason == "IMAGE_OTHER":
                raise GeminiProviderError(f"Gemini 后置安全审查拦截 (finishReason: IMAGE_OTHER)：生成图像被云端安全策略阻断")

            parts = cand.get("content", {}).get("parts", [])
            for p in parts:
                inline = p.get("inlineData")
                if inline and inline.get("data"):
                    return base64.b64decode(inline["data"])

        raise GeminiProviderError("Gemini 响应未返回有效图像数据")

    def _generate_anthropic(
        self,
        prompt: str,
        model: str,
        source_images: list[bytes] | None = None,
        source_image_bytes: bytes | None = None,
        mask_bytes: bytes | None = None,
        timeout: int = 120,
    ) -> bytes:
        base = self.anthropic_base_url
        if base.endswith("/messages"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/messages"
        else:
            url = f"{base}/v1/messages"

        content: list[dict[str, Any]] = []

        images: list[bytes] = []
        if source_images:
            images.extend(source_images)
        elif source_image_bytes:
            images.append(source_image_bytes)

        for img in images:
            b64 = base64.b64encode(img).decode("utf-8")
            mime = _detect_mime_type(img)
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": b64,
                },
            })

        content.append({"type": "text", "text": prompt})

        payload = {
            "model": model,
            "max_tokens": 4096,
            "messages": [
                {
                    "role": "user",
                    "content": content if len(content) > 1 else prompt,
                }
            ],
        }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "x-api-key": self.anthropic_token,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with self._urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return self._extract_image_bytes(data)

    def _generate_google(
        self,
        prompt: str,
        model: str,
        source_images: list[bytes] | None = None,
        source_image_bytes: bytes | None = None,
        mask_bytes: bytes | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        timeout: int = 120,
    ) -> bytes:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1beta"):
            base = base[:-7]
        url = f"{base}/v1beta/models/{model}:generateContent?key={self.api_key}"

        parts: list[dict[str, Any]] = []

        images: list[bytes] = []
        if source_images:
            images.extend(source_images)
        elif source_image_bytes:
            images.append(source_image_bytes)

        for img in images:
            b64 = base64.b64encode(img).decode("utf-8")
            mime = _detect_mime_type(img)
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})

        parts.append({"text": prompt})
        generation_config: dict[str, Any] = {
            "responseModalities": ["IMAGE", "TEXT"],
        }
        image_cfg: dict[str, Any] = {}
        if aspect_ratio:
            image_cfg["aspectRatio"] = aspect_ratio
        if resolution and resolution.strip().lower() in {"1k", "2k", "4k"} and model != "gemini-2.5-flash-image":
            image_cfg["imageSize"] = resolution.strip().upper()
        if image_cfg:
            generation_config["imageConfig"] = image_cfg
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": generation_config,
            "safetySettings": [
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            ],
        }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        if self.api_key.startswith("sk-"):
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=body,
            headers=headers,
            method="POST",
        )

        with self._urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return self._extract_image_bytes(data)

    def generate(
        self,
        prompt: str,
        model: str = DEFAULT_GEMINI_MODEL,
        source_images: list[bytes] | None = None,
        source_image_bytes: bytes | None = None,
        mask_bytes: bytes | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        retries: int = 2,
    ) -> bytes:
        if mask_bytes is not None:
            raise GeminiProviderError("Gemini does not support mask_bytes / inpainting mask")
        channel = self._ensure_auth()
        api_aspect_ratio, prompt_prefix = _normalize_aspect_ratio(aspect_ratio)

        clean_prompt = prompt.strip()
        if prompt_prefix and prompt_prefix not in clean_prompt:
            clean_prompt = f"{prompt_prefix} {clean_prompt}"
        elif channel != "google" and api_aspect_ratio:
            fallback_prefix = f"[Aspect Ratio {api_aspect_ratio}]"
            if fallback_prefix not in clean_prompt:
                clean_prompt = f"{fallback_prefix} {clean_prompt}"
        if "no text" not in clean_prompt.lower() and "no watermarks" not in clean_prompt.lower():
            clean_prompt = f"{clean_prompt}\n\n{UNIVERSAL_CONSTRAINTS}"

        for attempt in range(1, retries + 1):
            curr_prompt = clean_prompt if attempt == 1 else f"{clean_prompt}\n\n{FIX_TEXT}"

            try:
                if channel == "google":
                    return self._generate_google(
                        prompt=curr_prompt,
                        model=model,
                        source_images=source_images,
                        source_image_bytes=source_image_bytes,
                        mask_bytes=mask_bytes,
                        aspect_ratio=api_aspect_ratio,
                        resolution=resolution,
                    )
                else:
                    return self._generate_anthropic(
                        prompt=curr_prompt,
                        model=model,
                        source_images=source_images,
                        source_image_bytes=source_image_bytes,
                        mask_bytes=mask_bytes,
                    )
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if attempt == retries:
                    raise GeminiProviderError(f"Gemini API 失败 HTTP {exc.code}: {detail}") from exc
            except Exception as exc:
                if attempt == retries:
                    raise GeminiProviderError(f"Gemini 网络连接失败: {exc}") from exc

            time.sleep(2)

        raise GeminiProviderError("Gemini 响应未返回有效图像数据")
