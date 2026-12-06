"""Configuration settings for verdantflare image-sr service."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_root: Path
    receipts_db: Path
    backend: str
    device: str
    dtype: str
    tile_size: int
    timeout_seconds: int
    startup_timeout_seconds: int
    max_output_pixels: int
    request_token: str
    engine_name: str = "kandinsky-imagesr-2.0"
    service_version: str = "0.1.0"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_root=Path(os.environ.get("IMAGE_SR_MODEL_ROOT", "/models/image-sr/kandinsky-imagesr-2.0")),
            receipts_db=Path(os.environ.get("IMAGE_SR_RECEIPTS_DB", "/data/projects/image/.image-sr-receipts.db")),
            backend=os.environ.get("IMAGE_SR_BACKEND", "kandinsky").strip().lower(),
            device=os.environ.get("IMAGE_SR_DEVICE", "cuda").strip().lower(),
            dtype=os.environ.get("IMAGE_SR_DTYPE", "bfloat16").strip().lower(),
            tile_size=int(os.environ.get("IMAGE_SR_TILE_SIZE", "1024")),
            timeout_seconds=int(os.environ.get("IMAGE_SR_TIMEOUT", "120")),
            startup_timeout_seconds=int(os.environ.get("IMAGE_SR_STARTUP_TIMEOUT", "180")),
            max_output_pixels=int(os.environ.get("IMAGE_SR_MAX_OUTPUT_PIXELS", "40000000")),
            request_token=os.environ.get("IMAGE_SR_REQUEST_TOKEN", ""),
        )
