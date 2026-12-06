"""FastAPI application entrypoint for VerdantFlare image-sr microservice."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hmac
import json
import os
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.errors import ImageSRPipelineError
from src.gpu_guard import LeaseFenceError, LeaseFenceGuard, default_guard_state_path, is_cuda_mode
from src.pipeline import ImageSRPipeline
from src.receipts import ReceiptStoreChanged, Receipts
from src.schemas import (
    HealthResponse,
    ReclaimGuardRequest,
    RevokeLeaseRequest,
    SealReceiptRequest,
    UpscaleRequest,
)
from src.settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    pipeline = ImageSRPipeline(cfg)
    gpu_guard = LeaseFenceGuard(
        expected_consumer_kind="image-sr",
        identity=pipeline.runtime_identity,
        state_path=default_guard_state_path("image-sr"),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(pipeline.start)
        try:
            yield
        finally:
            await asyncio.to_thread(pipeline.close)

    app = FastAPI(
        title="VerdantFlare Image SR",
        version=cfg.service_version,
        description="Internal self-hosted image super-resolution service backed by Kandinsky-ImageSR-2.0",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.gpu_guard = gpu_guard
    app.state.settings = cfg

    @app.exception_handler(ImageSRPipelineError)
    async def pipeline_exception_handler(_request: Request, exc: ImageSRPipelineError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": exc.error_code, "message": exc.message, "status": "error"},
        )

    @app.exception_handler(LeaseFenceError)
    async def lease_fence_exception_handler(_request: Request, exc: LeaseFenceError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": exc.error_code, "message": exc.message, "status": "error"},
        )

    @app.exception_handler(ReceiptStoreChanged)
    async def receipt_store_changed_handler(_request: Request, _exc: ReceiptStoreChanged):
        return JSONResponse(
            status_code=409,
            content={"error_code": "RECEIPT_STORE_CHANGED", "message": "receipt store identity changed", "status": "error"},
        )

    def _authorize_request(request: Request, receipt_key: str) -> JSONResponse | None:
        token = cfg.request_token or os.environ.get("IMAGE_SR_REQUEST_TOKEN", "")
        if token and not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            return JSONResponse(status_code=401, content={"error_code": "UNAUTHORIZED", "status": "error"})
        if not re.fullmatch(r"[0-9a-f]{32}", receipt_key):
            return JSONResponse(status_code=422, content={"error_code": "INVALID_RECEIPT_KEY", "status": "error"})
        return None

    def _receipts_for(request: Request) -> Receipts:
        expected_store = request.headers.get("x-vf-sr-receipt-store", "").strip() or None
        return Receipts(db_path=cfg.receipts_db, expected_id=expected_store)

    @app.get("/live")
    def live():
        return {"status": "alive"}

    @app.get("/health", response_model=HealthResponse)
    def health_check():
        data = dict(pipeline.health())
        data["receipt_store_id"] = Receipts(db_path=cfg.receipts_db).identity()
        data["residency_state"] = "S2" if (data.get("status") == "healthy" and is_cuda_mode(data)) else "S3"
        return JSONResponse(status_code=200 if data["status"] == "healthy" else 503, content=data)

    @app.post("/v1/upscale")
    def upscale_image(req: UpscaleRequest, request: Request):
        denial = _authorize_request(request, req.receipt_key)
        if denial is not None:
            return denial

        receipts = _receipts_for(request)
        claimed, store_id = receipts.claim(req.receipt_key, req.params_digest)
        if not claimed:
            current = receipts.get(req.receipt_key)
            assert current is not None
            if current["params_digest"] != req.params_digest:
                return JSONResponse(
                    status_code=409,
                    content={"error_code": "RECEIPT_CONFLICT", "message": "receipt_key params_digest mismatch", "status": "error"},
                )
            if current["status"] == "running":
                return JSONResponse(status_code=202, content=current)
            if current["status"] == "completed" and isinstance(current.get("result"), dict):
                return JSONResponse(status_code=200, content=current["result"])
            return JSONResponse(status_code=409, content={"error_code": "REQUEST_ALREADY_TERMINATED", "receipt": current, "status": "error"})

        cuda_active = is_cuda_mode(pipeline.health())
        grant = None
        unheadered_exec_id = None
        try:
            grant = gpu_guard.validate_request(request.headers, cuda_active=cuda_active)
            unheadered_exec_id = gpu_guard.begin_unheadered_execution() if (cuda_active and grant is None) else None
            result = pipeline.upscale(
                source_image_path=req.source_image_path,
                output_path=req.output_path,
                scale=req.scale,
                creativity=req.creativity,
                seed=req.seed,
            )
        except (ImageSRPipelineError, LeaseFenceError) as exc:
            if unheadered_exec_id is not None:
                gpu_guard.end_unheadered_execution(unheadered_exec_id)
            if grant is not None:
                gpu_guard.finish_failed_request(grant)
            receipts.finish(req.receipt_key, "failed", {"error_code": exc.error_code, "message": exc.message})
            raise
        except Exception as exc:
            if unheadered_exec_id is not None:
                gpu_guard.end_unheadered_execution(unheadered_exec_id)
            if grant is not None:
                gpu_guard.finish_failed_request(grant)
            receipts.finish(req.receipt_key, "failed", {"error_code": "INTERNAL_ERROR", "message": str(exc)})
            raise

        if unheadered_exec_id is not None:
            gpu_guard.end_unheadered_execution(unheadered_exec_id)

        payload = {
            "status": "completed",
            "receipt_key": req.receipt_key,
            "receipt_store_id": store_id,
            **result,
        }
        receipts.finish(req.receipt_key, "completed", payload)

        headers = {}
        if grant is not None:
            proof = gpu_guard.seal_and_build_reclaim_proof(
                grant,
                active_tasks=pipeline.active_tasks,
                reclaimed=pipeline.active_tasks == 0,
            )
            headers["X-VF-Reclaim-Proof"] = json.dumps(proof)
        return JSONResponse(status_code=200, content=payload, headers=headers)

    @app.get("/v1/receipts/{receipt_key}")
    def get_receipt(receipt_key: str, request: Request, params_digest: str | None = None):
        denial = _authorize_request(request, receipt_key)
        if denial is not None:
            return denial
        receipts = _receipts_for(request)
        record = receipts.get(receipt_key)
        if record is None:
            return JSONResponse(status_code=404, content={"error_code": "RECEIPT_NOT_FOUND", "status": "error"})
        if params_digest is not None and record["params_digest"] != params_digest:
            return JSONResponse(status_code=409, content={"error_code": "RECEIPT_CONFLICT", "status": "error"})
        return JSONResponse(status_code=202 if record["status"] == "running" else 200, content=record)

    @app.post("/v1/receipts/{receipt_key}/seal")
    def seal_receipt(receipt_key: str, req: SealReceiptRequest, request: Request):
        denial = _authorize_request(request, receipt_key)
        if denial is not None:
            return denial
        receipts = _receipts_for(request)
        record = receipts.seal_absent(receipt_key, req.params_digest)
        if record["params_digest"] != req.params_digest:
            return JSONResponse(status_code=409, content={"error_code": "RECEIPT_CONFLICT", "status": "error"})
        return JSONResponse(status_code=200, content=record)

    @app.post("/internal/v1/gpu-guard/reclaim")
    async def reclaim_guard(req: ReclaimGuardRequest, request: Request):
        gpu_guard.verify_runtime_token(request.headers.get("authorization"))
        if pipeline.active_tasks > 0:
            proof = gpu_guard.reclaim_and_seal(
                lease_id=req.lease_id,
                fencing_token=req.fencing_token,
                active_tasks=pipeline.active_tasks,
            )
            proof["worker_settled"] = False
            return JSONResponse(status_code=409, content=proof)
        settled = await asyncio.to_thread(pipeline.evict_idle_vram)
        proof = gpu_guard.reclaim_and_seal(
            lease_id=req.lease_id,
            fencing_token=req.fencing_token,
            active_tasks=pipeline.active_tasks,
        )
        proof["worker_settled"] = bool(settled and proof.get("reclaimed"))
        return JSONResponse(status_code=200 if proof["worker_settled"] else 409, content=proof)

    @app.post("/internal/v1/gpu-residency/revoke-lease")
    async def revoke_lease(req: RevokeLeaseRequest, request: Request):
        gpu_guard.verify_runtime_token(request.headers.get("authorization"))
        return gpu_guard.revoke_lease(req.lease_id, req.fencing_token)

    @app.post("/internal/v1/gpu-residency/evict-vram")
    async def evict_vram(request: Request):
        gpu_guard.verify_runtime_token(request.headers.get("authorization"))
        settled = await asyncio.to_thread(pipeline.evict_idle_vram)
        proof = gpu_guard.reclaim_and_seal(active_tasks=pipeline.active_tasks)
        proof["worker_settled"] = bool(settled)
        proof["residency_state"] = pipeline.health().get("residency_state", "S3")
        return JSONResponse(status_code=200 if settled else 409, content=proof)

    return app


app = create_app()
