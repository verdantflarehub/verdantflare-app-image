import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.gpu_guard import LeaseFenceError, LeaseFenceGuard, default_guard_state_path, is_cuda_mode
from src.schemas import FuseRequest, FuseResponse, DetectRequest, DetectResponse, HealthResponse
from src.pipeline import FaceFusionPipeline, FaceFusionPipelineError
from src.receipts import ReceiptStoreChanged, Receipts, request_digest

pipeline = FaceFusionPipeline()
gpu_guard = LeaseFenceGuard(
    expected_consumer_kind="face-fusion",
    identity=pipeline.runtime_identity,
    state_path=default_guard_state_path("face-fusion"),
)


class RevokeLeaseRequest(BaseModel):
    lease_id: str
    fencing_token: int = 0


class ReclaimGuardRequest(BaseModel):
    lease_id: str = ""
    fencing_token: int = 0


@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(pipeline.start)
    try:
        yield
    finally:
        await asyncio.to_thread(pipeline.close)


app = FastAPI(title="VerdantFlare Image Face Fusion", version="0.2.6",
              description="Internal service backed by official FaceFusion 3.9.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(FaceFusionPipelineError)
async def pipeline_exception_handler(request: Request, exc: FaceFusionPipelineError):
    return JSONResponse(status_code=exc.status_code,
                        content={"error_code": exc.error_code, "message": exc.message, "status": "error"})


@app.exception_handler(LeaseFenceError)
async def lease_fence_exception_handler(request: Request, exc: LeaseFenceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error_code": exc.error_code, "message": exc.message, "status": "error"},
    )


@app.get("/live")
def live():
    return {"status": "alive"}


@app.get("/health", response_model=HealthResponse)
def health_check():
    data = dict(pipeline.health())
    data.setdefault("active_tasks", pipeline.active_tasks)
    data.setdefault("residency_state", "S2" if (data.get("status") == "healthy" and is_cuda_mode(data)) else "S3")
    data.setdefault("runtime_identity", pipeline.runtime_identity.to_dict())
    return JSONResponse(status_code=200 if data["status"] == "healthy" else 503, content=data)


@app.post("/v1/detect", response_model=DetectResponse)
def detect_face(req: DetectRequest, request: Request):
    cuda_active = is_cuda_mode(pipeline.health())
    grant = gpu_guard.validate_request(request.headers, cuda_active=cuda_active)
    unheadered_exec_id = gpu_guard.begin_unheadered_execution() if (cuda_active and grant is None) else None
    try:
        result = pipeline.detect_face(req.image_path, req.target_face_index)
    except Exception:
        if unheadered_exec_id is not None:
            gpu_guard.end_unheadered_execution(unheadered_exec_id)
        if grant is not None:
            gpu_guard.finish_failed_request(grant)
        raise
    if unheadered_exec_id is not None:
        gpu_guard.end_unheadered_execution(unheadered_exec_id)
    headers = {}
    if grant is not None:
        proof = gpu_guard.seal_and_build_reclaim_proof(
            grant,
            active_tasks=pipeline.active_tasks,
            reclaimed=pipeline.active_tasks == 0,
        )
        headers["X-VF-Reclaim-Proof"] = json.dumps(proof)
    return JSONResponse(status_code=200, content=result, headers=headers)


@app.post("/v1/fuse", response_model=FuseResponse)
def fuse_face(req: FuseRequest, request: Request):
    return run_fuse(req, request)


@app.post("/internal/v1/fuse/requests")
def tracked_fuse_face(req: FuseRequest, request: Request):
    request_id = request.headers.get("x-vf-face-request-id", "")
    denial = authorize_receipt(request, request_id)
    if denial is not None:
        return denial
    receipts = Receipts(request.headers.get("x-vf-face-receipt-store", ""))
    digest = request_digest(req.model_dump())
    if not receipts.claim(request_id, digest):
        current = receipts.get(request_id)
        if current["request_digest"] != digest:
            return JSONResponse({"error": "request_identity_conflict"}, status_code=409)
        # A duplicate request returns only the original receipt. It never enters the worker.
        return JSONResponse(current, status_code=202 if current["status"] == "running" else 200)
    try:
        response = run_fuse(req, request)
    except (FaceFusionPipelineError, LeaseFenceError) as exc:
        receipts.finish(request_id, "failed", {"error_code": exc.error_code})
        raise
    # Record success only after the receiver has finished producing this file.
    output = Path(req.output_path)
    with output.open("rb") as artifact:
        os.fsync(artifact.fileno())
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    receipts.finish(request_id, "completed", {"output_sha256": digest, "fusion": json.loads(response.body)})
    headers = {"X-VF-Reclaim-Proof": response.headers["X-VF-Reclaim-Proof"]} if "X-VF-Reclaim-Proof" in response.headers else {}
    return JSONResponse(receipts.get(request_id), headers=headers)


def authorize_receipt(request: Request, request_id: str):
    token = os.environ.get("FACEFUSION_REQUEST_TOKEN", "")
    if not token or not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    if not re.fullmatch(r"[0-9a-f]{32}", request_id):
        return JSONResponse({"error": "invalid_request_id"}, status_code=400)
    return None


@app.exception_handler(ReceiptStoreChanged)
async def receipt_store_changed(_request, _error):
    return JSONResponse({"error": "receipt_store_changed"}, status_code=409)


@app.get("/internal/v1/fuse/receipt-store")
def receipt_store(request: Request):
    denial = authorize_receipt(request, "0" * 32)
    if denial is not None:
        return denial
    return {"receipt_store_id": Receipts().identity()}


@app.get("/internal/v1/fuse/requests/{request_id}")
def fuse_receipt(request_id: str, request: Request):
    denial = authorize_receipt(request, request_id)
    if denial is not None:
        return denial
    receipts = Receipts(request.headers.get("x-vf-face-receipt-store", ""))
    receipt = receipts.get(request_id)
    if receipt is None:
        return JSONResponse({"error": "request_not_found"}, status_code=404)
    return receipt


class SealFaceRequest(BaseModel):
    request_digest: str


@app.post("/internal/v1/fuse/requests/{request_id}/seal")
def seal_unaccepted_face_request(request_id: str, input: SealFaceRequest, request: Request):
    denial = authorize_receipt(request, request_id)
    if denial is not None:
        return denial
    if not re.fullmatch(r"[0-9a-f]{64}", input.request_digest):
        return JSONResponse({"error": "invalid_request_digest"}, status_code=400)
    receipts = Receipts(request.headers.get("x-vf-face-receipt-store", ""))
    receipt = receipts.seal_absent(request_id, input.request_digest)
    if receipt["request_digest"] != input.request_digest:
        return JSONResponse({"error": "request_identity_conflict"}, status_code=409)
    return receipt


def run_fuse(req: FuseRequest, request: Request):
    cuda_active = is_cuda_mode(pipeline.health())
    grant = gpu_guard.validate_request(request.headers, cuda_active=cuda_active)
    unheadered_exec_id = gpu_guard.begin_unheadered_execution() if (cuda_active and grant is None) else None
    try:
        result = pipeline.fuse(**req.model_dump())
    except Exception:
        if unheadered_exec_id is not None:
            gpu_guard.end_unheadered_execution(unheadered_exec_id)
        if grant is not None:
            gpu_guard.finish_failed_request(grant)
        raise
    if unheadered_exec_id is not None:
        gpu_guard.end_unheadered_execution(unheadered_exec_id)
    headers = {}
    if grant is not None:
        proof = gpu_guard.seal_and_build_reclaim_proof(
            grant,
            active_tasks=pipeline.active_tasks,
            reclaimed=pipeline.active_tasks == 0,
        )
        headers["X-VF-Reclaim-Proof"] = json.dumps(proof)
    return JSONResponse(status_code=200, content=result, headers=headers)


@app.post("/internal/v1/gpu-guard/reclaim")
async def reclaim_guard(req: ReclaimGuardRequest, request: Request):
    gpu_guard.verify_runtime_token(request.headers.get("authorization"))
    proof = gpu_guard.reclaim_and_seal(
        lease_id=req.lease_id,
        fencing_token=req.fencing_token,
        active_tasks=pipeline.active_tasks,
    )
    return JSONResponse(status_code=200 if proof["reclaimed"] else 409, content=proof)


@app.post("/internal/v1/gpu-residency/revoke-lease")
async def revoke_lease(req: RevokeLeaseRequest, request: Request):
    gpu_guard.verify_runtime_token(request.headers.get("authorization"))
    return gpu_guard.revoke_lease(req.lease_id, req.fencing_token)


@app.post("/internal/v1/gpu-residency/evict-vram")
async def evict_vram(request: Request):
    gpu_guard.verify_runtime_token(request.headers.get("authorization"))
    await asyncio.to_thread(pipeline.evict_idle_vram)
    proof = gpu_guard.reclaim_and_seal(active_tasks=pipeline.active_tasks)
    proof["residency_state"] = pipeline.health().get("residency_state", "S3")
    return proof
