"""Pydantic request/response schemas for image-sr."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class UpscaleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_image_path: str = Field(..., min_length=1)
    output_path: str = Field(..., min_length=1)
    scale: Literal[1, 2, 4] = 2
    creativity: int = Field(2, ge=0, le=8)
    seed: int = Field(..., ge=0)
    receipt_key: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    params_digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")


class SealReceiptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    params_digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")


class ReclaimGuardRequest(BaseModel):
    lease_id: str = ""
    fencing_token: int = 0


class RevokeLeaseRequest(BaseModel):
    lease_id: str
    fencing_token: int = 0


class UpscaleExecution(BaseModel):
    engine: str
    backend: str
    backend_version: str
    model_revision: str
    model_sha256: str
    scale: int
    creativity: int
    seed: int
    tile_size: int
    inference_time_ms: int
    gpu_uuid: str = ""


class UpscaleResponse(BaseModel):
    status: str
    receipt_key: str
    receipt_store_id: str
    output_path: str
    output_sha256: str
    width: int
    height: int
    bytes: int
    media_type: str = "image/png"
    execution: UpscaleExecution


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    receipt_store_id: str
    active_tasks: int
    residency_state: str
    backend: str
    provider: str
    model_revision: str
    model_manifest_sha256: str
    runtime_identity: dict[str, Any]
    detail: str = ""
