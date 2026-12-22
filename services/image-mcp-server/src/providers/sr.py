"""Self-hosted image-sr (Kandinsky-ImageSR-2.0) provider client for image-mcp-server."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any

import httpx


FORBIDDEN_PARAMS = ("prompt", "mask_artifact_id", "channel_account_id", "budget_limit")
SUPPORTED_ENGINES = ("kandinsky-imagesr-2.0", "image-sr")


def project_receipt_key(project_id: str, request_id: str) -> str:
    """Derive a collision-free 32-hex project-scoped internal receipt key."""
    raw = f"{project_id}:{request_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def caller_request_digest(
    *,
    source_artifact_id: str,
    scale: int,
    creativity: int,
    engine: str,
    seed_input: int | None,
) -> str:
    payload = {
        "source_artifact_id": source_artifact_id,
        "scale": int(scale),
        "creativity": int(creativity),
        "engine": str(engine),
        "seed_input": int(seed_input) if seed_input is not None else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def internal_params_digest(
    *,
    source_artifact_id: str,
    scale: int,
    creativity: int,
    engine: str,
    seed: int,
) -> str:
    payload = {
        "source_artifact_id": source_artifact_id,
        "scale": int(scale),
        "creativity": int(creativity),
        "engine": str(engine),
        "seed": int(seed),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ImageSRProvider:
    def __init__(self, base_url: str | None = None, timeout_seconds: float | None = None) -> None:
        self.base_url = (base_url or os.environ.get("IMAGE_SR_BASE_URL", "http://image-sr:8080")).rstrip("/")
        self.timeout_seconds = float(timeout_seconds or os.environ.get("IMAGE_SR_HTTP_TIMEOUT", "150"))
        self.max_output_pixels = int(os.environ.get("IMAGE_SR_MAX_OUTPUT_PIXELS", "40000000"))
        self.enabled = os.environ.get("IMAGE_SR_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
        self.request_token = os.environ.get("IMAGE_SR_REQUEST_TOKEN", "").strip()
        self.default_model = "kandinsky-imagesr-2.0"
        self._status_lock = threading.Lock()
        self._status_ttl_seconds = float(os.environ.get("IMAGE_SR_STATUS_TTL_SECONDS", "60"))
        self._snapshot_state: str | None = None
        self._snapshot_updated_mono: float | None = None
        self._snapshot_updated_at: str | None = None
        self._snapshot_vram_mib: int | None = None

    def record_runtime_state(self, state: str, *, vram_mib: int | None = None) -> None:
        """Update pure in-memory runtime snapshot from real execution/lease write paths only."""
        norm = str(state or "").strip().lower()
        if norm not in ("running", "idle", "unknown"):
            norm = "unknown"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._status_lock:
            self._snapshot_state = norm
            self._snapshot_updated_mono = time.monotonic()
            self._snapshot_updated_at = now_iso
            self._snapshot_vram_mib = vram_mib

    def read_only_status_snapshot(self, *, active_tasks: int = 0) -> dict[str, Any]:
        """Pure in-memory read-only status snapshot. Never probes HTTP, K8s, or :5056."""
        now_mono = time.monotonic()
        with self._status_lock:
            cached_state = self._snapshot_state
            updated_mono = self._snapshot_updated_mono
            updated_at = self._snapshot_updated_at
            vram_mib = self._snapshot_vram_mib
        expired = (
            cached_state is None
            or updated_mono is None
            or (now_mono - updated_mono) > self._status_ttl_seconds
        )
        if active_tasks > 0:
            effective_state = "running"
            effective_vram = vram_mib
        elif expired:
            effective_state = "unknown"
            effective_vram = None
        else:
            effective_state = cached_state or "unknown"
            effective_vram = vram_mib
        return {
            "engine": self.default_model,
            "service": "image-sr",
            "channel": "none",
            "enabled": self.enabled,
            "state": effective_state,
            "vram_mib": effective_vram,
            "active_tasks": int(active_tasks),
            "updated_at": None if expired and active_tasks == 0 else updated_at,
            "ttl_seconds": self._status_ttl_seconds,
            "scales": [1, 2, 4],
            "creativity_range": [0, 8],
            "default_creativity": 2,
            "max_output_pixels": self.max_output_pixels,
        }

    def _headers(self, *, receipt_store_id: str | None = None, lease_headers: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        token = self.request_token or os.environ.get("IMAGE_SR_REQUEST_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if receipt_store_id:
            headers["X-VF-SR-Receipt-Store"] = receipt_store_id
        if lease_headers:
            headers.update(lease_headers)
        return headers

    def normalize(self, params: dict[str, Any]) -> dict[str, Any]:
        for key in FORBIDDEN_PARAMS:
            if params.get(key) not in (None, ""):
                raise ValueError(f"INVALID_ARGUMENT: image-sr does not support parameter '{key}'")

        source_artifact_id = str(params.get("source_artifact_id") or "").strip()
        if not source_artifact_id:
            raise ValueError("INVALID_ARGUMENT: source_artifact_id is required")

        scale = int(params.get("scale", 2))
        if scale not in (1, 2, 4):
            raise ValueError("INVALID_ARGUMENT: scale must be 1, 2, or 4")

        creativity = int(params.get("creativity", 2))
        if not (0 <= creativity <= 8):
            raise ValueError("INVALID_ARGUMENT: creativity must be between 0 and 8")

        req_engine = str(params.get("engine") or self.default_model).strip().lower()
        if req_engine not in SUPPORTED_ENGINES:
            raise ValueError(f"INVALID_ARGUMENT: unsupported image-sr engine '{req_engine}'")
        resolved_model = self.default_model

        raw_seed = params.get("seed")
        seed_input: int | None = None
        if raw_seed is not None:
            seed_input = int(raw_seed)
            if seed_input < 0:
                raise ValueError("INVALID_ARGUMENT: seed must be a non-negative integer")
            resolved_seed = seed_input
        else:
            resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)

        request_id = str(params.get("request_id") or "").strip().lower()
        if request_id and not re.fullmatch(r"[0-9a-f]{32}", request_id):
            raise ValueError("INVALID_ARGUMENT: request_id must be 32 lowercase hex characters")

        return {
            "action": "upscale",
            "source_artifact_id": source_artifact_id,
            "scale": scale,
            "creativity": creativity,
            "engine": resolved_model,
            "model": resolved_model,
            "seed": resolved_seed,
            "seed_input": seed_input,
            "request_id": request_id,
            "request_digest": caller_request_digest(
                source_artifact_id=source_artifact_id,
                scale=scale,
                creativity=creativity,
                engine=resolved_model,
                seed_input=seed_input,
            ),
        }

    def health_details(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/health")
                data = resp.json() if resp.content else {}
                return {
                    "ok": resp.status_code == 200 and bool(data.get("models_loaded")),
                    "status_code": resp.status_code,
                    **data,
                }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def health(self) -> bool:
        return bool(self.health_details().get("ok"))

    def upscale(
        self,
        *,
        source_image_path: str | Path,
        output_path: str | Path,
        scale: int,
        creativity: int,
        seed: int,
        receipt_key: str,
        params_digest: str,
        receipt_store_id: str | None = None,
        lease_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "source_image_path": str(source_image_path),
            "output_path": str(output_path),
            "scale": int(scale),
            "creativity": int(creativity),
            "seed": int(seed),
            "receipt_key": receipt_key,
            "params_digest": params_digest,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/v1/upscale",
                headers=self._headers(receipt_store_id=receipt_store_id, lease_headers=lease_headers),
                json=payload,
            )
            if resp.status_code not in (200, 202):
                detail = resp.text[:400]
                raise RuntimeError(f"image-sr HTTP {resp.status_code}: {detail}")
            return resp.json()

    def get_receipt(
        self,
        receipt_key: str,
        *,
        params_digest: str | None = None,
        receipt_store_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        query = {"params_digest": params_digest} if params_digest else None
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/v1/receipts/{receipt_key}",
                headers=self._headers(receipt_store_id=receipt_store_id),
                params=query,
            )
            return resp.status_code, (resp.json() if resp.content else {})

    def seal_receipt(
        self,
        receipt_key: str,
        *,
        params_digest: str,
        receipt_store_id: str | None = None,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{self.base_url}/v1/receipts/{receipt_key}/seal",
                headers=self._headers(receipt_store_id=receipt_store_id),
                json={"params_digest": params_digest},
            )
            resp.raise_for_status()
            return resp.json()

    def reclaim_guard(
        self,
        *,
        lease_id: str,
        fencing_token: int,
        runtime_token: str = "",
    ) -> dict[str, Any] | None:
        hdrs: dict[str, str] = {"Content-Type": "application/json"}
        tok = (runtime_token or self.request_token or "").strip()
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{self.base_url}/internal/v1/gpu-guard/reclaim",
                    headers=hdrs,
                    json={"lease_id": lease_id, "fencing_token": int(fencing_token)},
                )
                if resp.status_code == 200:
                    return resp.json()
        except Exception:
            pass
        return None

    def upscale_capability(self, *, probe_remote: bool = True) -> dict[str, Any]:
        # Cold dashboard reads return local limits while the background refresh probes SR.
        ready = probe_remote and bool(self.health_details().get("ok"))
        return {
            "engine": self.default_model,
            "service": "image-sr",
            "channel": "none",
            "enabled": self.enabled,
            "scales": [1, 2, 4],
            "creativity_range": [0, 8],
            "default_creativity": 2,
            "max_output_pixels": self.max_output_pixels,
            "preflight": {
                "tool_registered": True,
                "orchestration_alive": True,
                "backend_ready": ready,
                "reason": ("ready" if ready else "scaled_to_zero") if probe_remote else "not_checked",
            },
        }

    def capability(self) -> dict[str, Any]:
        return {
            "engine": "image-sr",
            "channel": "none",
            "channel_name": "本地",
            "model": self.default_model,
            "supported_models": [self.default_model],
            "enabled": self.enabled,
            "project_write_authorization_required": True,
            "model_catalog": [
                {
                    "model_id": self.default_model,
                    "display_name": "Kandinsky ImageSR 2.0",
                    "card_title": "Kandinsky ImageSR 2.0",
                    "card_group": "Kandinsky ImageSR 2.0",
                    "mark": "SR",
                    "biz": "图像超分与质感精修",
                    "operations": ["upscale"],
                    "execution_state": "enabled" if self.enabled else "disabled",
                    "input_summary": "1张源图 · 支持 1x/2x/4x 免 Prompt 超分精修",
                    "output_summary": f"最高 {self.max_output_pixels // 1_000_000}MP 无损 PNG",
                }
            ],
        }
