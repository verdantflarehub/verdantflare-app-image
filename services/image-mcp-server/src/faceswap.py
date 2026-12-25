from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from .artifacts import ArtifactNotFound, ArtifactRecord, ArtifactStore
from .gpu_lease import LeaseBusy, SchedulerLeaseClient, SchedulerLeaseGrant


def resolve_source_face_path(
    artifacts: ArtifactStore,
    source_identity_artifact_id: str,
    project_id: str,
) -> Path:
    """解析基准角色卡物理路径（优先 ArtifactStore，兜底静态资产库路径）。"""
    # 1. 尝试从当前项目 Artifact 库读取
    try:
        source_rec = artifacts.get(source_identity_artifact_id, project_id)
        p = artifacts.content_path(source_rec)
        if p.is_file():
            return p
    except Exception:
        pass

    # 2. 尝试全局搜索 Artifact 库
    try:
        source_rec = artifacts.get(source_identity_artifact_id)
        p = artifacts.content_path(source_rec)
        if p.is_file():
            return p
    except Exception:
        pass

    # 3. 检查是否为直接文件路径
    candidate = Path(source_identity_artifact_id)
    if candidate.is_file():
        return candidate.resolve()

    # 4. 检查标准持久化资产路径与本地开发文档路径
    search_paths = [
        artifacts.root_dir / project_id / "assets" / source_identity_artifact_id,
        artifacts.root_dir / project_id / "assets" / f"{source_identity_artifact_id}.png",
        artifacts.root_dir / "assets" / source_identity_artifact_id,
        artifacts.root_dir / "assets" / f"{source_identity_artifact_id}.png",
        Path("/data/projects/creator/assets") / source_identity_artifact_id,
        Path("/data/projects/creator/assets") / f"{source_identity_artifact_id}.png",
        Path("docs/assets") / source_identity_artifact_id,
        Path("docs/assets") / f"{source_identity_artifact_id}.png",
    ]
    parents = Path(__file__).resolve().parents
    if len(parents) > 4:
        search_paths.extend([
            parents[4] / "docs" / "assets" / source_identity_artifact_id,
            parents[4] / "docs" / "assets" / f"{source_identity_artifact_id}.png",
        ])
    for sp in search_paths:
        if sp.is_file():
            return sp.resolve()

    raise FileNotFoundError(f"基准角色卡资产未找到: {source_identity_artifact_id}")


def resolve_target_image_path(
    artifacts: ArtifactStore,
    target_artifact_id: str,
    project_id: str | None = None,
) -> tuple[ArtifactRecord, Path]:
    """解析阶段一原始大片物理路径。"""
    if project_id:
        try:
            rec = artifacts.get(target_artifact_id, project_id)
            p = artifacts.content_path(rec)
            if p.is_file():
                return rec, p.resolve()
        except Exception:
            pass

    try:
        rec = artifacts.get(target_artifact_id)
        p = artifacts.content_path(rec)
        if p.is_file():
            return rec, p.resolve()
    except Exception as exc:
        raise ArtifactNotFound(f"目标大片 Artifact 未找到: {target_artifact_id}") from exc

    raise FileNotFoundError(f"目标大片文件不存在: {p}")


async def handle_faceswap(
    artifacts: ArtifactStore,
    target_artifact_id: str,
    source_identity_artifact_id: str,
    identity_strength: float = 0.95,
    restore_face: bool = True,
    restoration_fidelity: float = 0.85,
    project_id: str | None = None,
    target_face_index: int = 0,
    scheduler: SchedulerLeaseClient | None = None,
    http_client: httpx.AsyncClient | None = None,
    request_id: str | None = None,
    store=None,
    actor=None,
) -> dict[str, Any]:
    """执行阶段二骨相置换与面容超分融合，内部向 image-face-fusion 发起零网络拷贝 RPC。"""
    # 1. 字段校验与范围规约
    strength = max(0.5, min(1.0, float(identity_strength)))
    fidelity = max(0.0, min(1.0, float(restoration_fidelity)))
    face_idx = max(0, int(target_face_index))

    # 2. 解析目标大片物理文件
    try:
        target_rec, target_path = resolve_target_image_path(
            artifacts=artifacts,
            target_artifact_id=target_artifact_id,
            project_id=project_id,
        )
    except Exception as exc:
        return {
            "status": "failed",
            "error": f"目标大片解析失败: {exc}",
        }

    resolved_project_id = project_id or target_rec.project_id

    # 3. 解析基准角色卡物理文件
    try:
        source_path = resolve_source_face_path(
            artifacts=artifacts,
            source_identity_artifact_id=source_identity_artifact_id,
            project_id=resolved_project_id,
        )
    except Exception as exc:
        return {
            "status": "failed",
            "error": f"基准角色卡解析失败: {exc}",
        }

    # 4. 规划零网络拷贝物理输出路径
    output_artifact_id = f"art-{uuid.uuid4().hex[:16]}"
    output_filename = f"fused-{Path(target_rec.filename).stem}.png"

    project_dir = artifacts._project_dir(resolved_project_id)
    output_physical_path = project_dir / f"{output_artifact_id}-{output_filename}"

    # 5. 构造微服务请求负载
    api_url = os.environ.get("IMAGE_FACE_FUSION_API_URL", "http://image-face-fusion:8000").rstrip("/")
    fuse_endpoint = api_url + ("/internal/v1/fuse/requests" if request_id else "/v1/fuse")
    timeout_sec = float(os.environ.get("IMAGE_FACE_FUSION_TIMEOUT", "150.0"))

    payload = {
        "target_image_path": str(target_path),
        "source_face_path": str(source_path),
        "target_face_index": face_idx,
        "identity_strength": strength,
        "restore_face": bool(restore_face),
        "restoration_fidelity": fidelity,
        "output_path": str(output_physical_path.resolve()),
    }

    context = {
        "project_id": resolved_project_id,
        "artifact_id": output_artifact_id,
        "filename": output_filename,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metadata": {
            "type": "face_fusion",
            "stage": 2,
            "target_artifact_id": target_artifact_id,
            "source_identity_artifact_id": source_identity_artifact_id,
            "identity_strength": strength,
            "restore_face": bool(restore_face),
            "restoration_fidelity": fidelity,
            "target_face_index": face_idx,
        },
        "origin": api_url,
        "request_digest": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(),
        ).hexdigest(),
    }
    request_headers = {}
    if request_id is not None:
        request_headers = {
            "X-VF-Face-Request-ID": request_id,
            "Authorization": "Bearer " + os.environ["FACEFUSION_REQUEST_TOKEN"],
        }
        identity_url = f"{api_url}/internal/v1/fuse/receipt-store"
        try:
            if http_client is None:
                async with httpx.AsyncClient(timeout=5, trust_env=False, follow_redirects=False) as client:
                    identity = await client.get(identity_url, headers=request_headers)
            else:
                identity = await http_client.get(identity_url, headers=request_headers)
            identity.raise_for_status()
            store_id = identity.json()["receipt_store_id"]
            if not isinstance(store_id, str) or not re.fullmatch(r"[0-9a-f]{32}", store_id):
                raise ValueError("invalid_receipt_store")
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return {"status": "failed", "error": "facefusion_recovery_unavailable"}
        context["receipt_store_id"] = store_id
        request_headers["X-VF-Face-Receipt-Store"] = store_id
        if actor:
            context["actor"] = actor
        store.record_face_request(request_id, resolved_project_id, context)

    # 6. 发起内部 HTTP RPC（仅在 CUDA 运行态下向 :5056 申请 face-fusion 共享切片并注入 6 元组）
    sched = scheduler or SchedulerLeaseClient.from_environment()
    if getattr(artifacts, "root_dir", None):
        sched.configure_journal(Path(artifacts.root_dir) / "gpu_pending_releases.json")
    grant: SchedulerLeaseGrant | None = None
    runtime_ident: dict[str, Any] = {}
    reclaim_proof: dict[str, Any] | None = None
    settled = False
    target_bound = False
    submitted = False

    async def _run_rpc(client: httpx.AsyncClient) -> httpx.Response:
        nonlocal grant, runtime_ident, reclaim_proof, settled, target_bound, submitted
        if sched.enabled:
            cuda_active = False
            try:
                h_resp = await client.get(f"{api_url}/health", timeout=5.0)
                if h_resp.status_code == 200:
                    h_data = h_resp.json()
                    if isinstance(h_data, dict):
                        ep = str(h_data.get("execution_provider") or "").lower()
                        cuda_active = bool(h_data.get("cuda_available")) or ("cuda" in ep) or ("tensorrt" in ep)
                        if isinstance(h_data.get("runtime_identity"), dict):
                            runtime_ident = dict(h_data["runtime_identity"])
            except Exception:
                cuda_active = False

            if cuda_active:
                vis = runtime_ident.get("visible_gpu_uuids")
                grant = await asyncio.to_thread(
                    sched.acquire_for_queue,
                    consumer_kind="face-fusion",
                    task_id=output_artifact_id,
                    stage_id="fuse",
                    k8s_slots_required=0,
                    pod_uid=str(runtime_ident.get("pod_uid") or ""),
                    container_id=str(runtime_ident.get("container_id") or ""),
                    boot_id=str(runtime_ident.get("boot_id") or ""),
                    visible_gpu_uuids=vis if isinstance(vis, (list, tuple)) else None,
                )
                if grant is not None:
                    if not grant.is_target_bound and runtime_ident.get("pod_uid"):
                        await asyncio.to_thread(sched.bind_target, grant, runtime_identity=runtime_ident)
                    target_bound = grant.is_target_bound

        if grant is not None:
            submitted = True
            r = await client.post(fuse_endpoint, json=payload, headers={**grant.headers(), **request_headers})
            raw_proof = r.headers.get("x-vf-reclaim-proof", "").strip()
            if raw_proof:
                try:
                    parsed = json.loads(raw_proof)
                    if isinstance(parsed, dict):
                        reclaim_proof = parsed
                except Exception:
                    reclaim_proof = None
            if reclaim_proof is None:
                tok = (
                    os.environ.get("IMAGE_RUNTIME_TOKEN", "").strip()
                    or sched.token
                )
                try:
                    rec_resp = await client.post(
                        f"{api_url}/internal/v1/gpu-guard/reclaim",
                        json={"lease_id": grant.lease_id, "fencing_token": grant.fencing_token},
                        headers={"Authorization": f"Bearer {tok}"} if tok else {},
                        timeout=5.0,
                    )
                    if rec_resp.status_code == 200:
                        rec_data = rec_resp.json()
                        if isinstance(rec_data, dict):
                            reclaim_proof = rec_data
                except Exception:
                    pass
            settled = bool(
                isinstance(reclaim_proof, dict)
                and reclaim_proof.get("reclaimed") is True
                and reclaim_proof.get("proof_source") == "receiver_guard"
                and reclaim_proof.get("token_sealed") is True
            )
            return r
        submitted = True
        r = await client.post(fuse_endpoint, json=payload, headers=request_headers)
        settled = True
        return r

    try:
        if http_client is not None:
            resp = await _run_rpc(http_client)
        else:
            async with httpx.AsyncClient(timeout=timeout_sec, trust_env=request_id is None) as client:
                resp = await _run_rpc(client)
    except LeaseBusy as exc:
        return {
            "status": "failed",
            "error": f"waiting_gpu_lease: {exc.holder or exc}",
        }
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        return {"status": "failed", "error": f"人脸融合微服务连接失败: {exc}",
                "_execution_unconfirmed": request_id is not None and submitted}
    except httpx.TimeoutException:
        return {
            "status": "failed",
            "error": f"人脸融合微服务请求超时（超过 {timeout_sec} 秒）",
            "_execution_unconfirmed": submitted,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "error": f"调用人脸融合微服务失败 ({fuse_endpoint}): {exc}",
            "_execution_unconfirmed": submitted,
        }
    finally:
        if grant is not None:
            try:
                if not target_bound:
                    rel_mode = "abort_unstarted"
                    rel_settled = False
                elif settled and reclaim_proof:
                    rel_mode = "warm_idle_settled"
                    rel_settled = True
                else:
                    rel_mode = ""
                    rel_settled = False
                await asyncio.to_thread(
                    sched.release,
                    grant,
                    worker_settled=rel_settled,
                    runtime_identity=runtime_ident if target_bound else None,
                    reclaim_mode=rel_mode,
                    reclaim_proof=reclaim_proof if rel_settled else None,
                )
            except Exception:
                pass

    if request_id is not None and resp.status_code != 200:
        return {"status": "pending", "_execution_unconfirmed": True}
    if resp.status_code != 200:
        return {
            "status": "failed",
            "error": f"人脸融合微服务返回错误 ({resp.status_code}): {resp.text}",
        }

    try:
        fuse_data = resp.json()
    except Exception:
        return {
            "status": "failed",
            "error": f"解析人脸融合微服务响应失败: {resp.text}",
            "_execution_unconfirmed": request_id is not None,
        }

    if request_id is not None:
        result = apply_face_receipt(artifacts, context, request_id, fuse_data)
        return result if result is not None else {"status": "pending", "_execution_unconfirmed": True}
    if fuse_data.get("status") != "success":
        return {
            "status": "failed",
            "error": fuse_data.get("detail") or fuse_data.get("error") or "人脸融合执行失败",
        }

    return publish_face_result(artifacts, context, fuse_data)


def publish_face_result(artifacts: ArtifactStore, context: dict, fuse_data: dict, *, expected_sha256=None) -> dict:
    project_id = context["project_id"]
    artifact_id = context["artifact_id"]
    filename = context["filename"]
    output = artifacts._project_dir(project_id) / f"{artifact_id}-{filename}"
    if not output.is_file() or output.stat().st_size == 0:
        if expected_sha256:
            raise ValueError("facefusion_result_unavailable")
        return {"status": "failed", "error": "融合微服务未生成有效的产物文件或文件为空"}
    data = output.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("facefusion_result_digest_mismatch")

    width, height = 0, 0
    try:
        with Image.open(output) as image:
            image.verify()
        with Image.open(output) as image:
            width, height = image.size
    except Exception:
        if expected_sha256:
            raise ValueError("facefusion_invalid_image") from None

    metrics = {
        "arcface_similarity": fuse_data.get("arcface_similarity", 0.0),
        "detected_faces": fuse_data.get("detected_faces", 1),
        "inference_time_ms": fuse_data.get("inference_time_ms", 0),
        "pipeline": fuse_data.get("pipeline", ""),
        "execution": fuse_data.get("execution", {}),
        "width": width,
        "height": height,
    }
    record = ArtifactRecord(
        artifact_id=artifact_id, project_id=project_id, filename=filename, media_type="image/png",
        size_bytes=len(data), sha256=digest, created_at=context["created_at"],
        metadata={**context["metadata"], **metrics},
    )
    meta = artifacts._meta_path(project_id, artifact_id)
    temporary = meta.with_name(f".{meta.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(record.to_dict(), file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, meta)
        except FileExistsError:
            if json.loads(meta.read_text(encoding="utf-8")) != record.to_dict():
                raise ValueError("facefusion_artifact_conflict") from None
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(meta.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return {"status": "completed", "project_id": project_id, "artifact": record.to_dict(),
            "download_path": artifacts.download_path(artifact_id), "metrics": metrics}


def apply_face_receipt(artifacts, context, request_id, receipt):
    if not isinstance(receipt, dict) or receipt.get("request_id") != request_id:
        return None
    if receipt.get("request_digest") != context["request_digest"] or not isinstance(receipt.get("result"), dict):
        return None
    proof = receipt["result"]
    if receipt.get("status") == "failed" and isinstance(proof.get("error_code"), str):
        return {"status": "failed", "error": proof["error_code"]}
    if receipt.get("status") != "completed" or not isinstance(proof.get("fusion"), dict) or proof["fusion"].get("status") != "success":
        return None
    digest = proof.get("output_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
        return None
    return publish_face_result(artifacts, context, proof["fusion"], expected_sha256=digest)


_archive_locks = [threading.Lock() for _ in range(32)]


def archive_face_result(store, artifacts, saved, actor, recheck):
    with _archive_locks[hash(saved["request_id"]) % len(_archive_locks)]:
        return _archive_face_result(store, artifacts, saved, actor, recheck)


def _archive_face_result(store, artifacts, saved, actor, recheck):
    from .order_media import publish_original, verify_original
    from .tasks import TaskRecord

    request_id = saved["request_id"]
    project = saved["project_id"]
    context = saved["request_data"]
    result = saved["result"]
    asset = result["artifact"]
    if (not actor or context.get("actor") != actor or result.get("request_id") != request_id
            or result.get("status") != "completed" or result.get("project_id") != project
            or asset.get("artifact_id") != context["artifact_id"] or asset.get("project_id") != project
            or asset.get("media_type") != "image/png" or not re.fullmatch(r"[0-9a-f]{32}", request_id)):
        raise ValueError("face_receipt_mismatch")
    key = "face-" + request_id
    task = TaskRecord(task_id=key, project_id=project, idempotency_key=request_id, order_id=key,
                      engine="facefusion", status="completed", created_at=asset["created_at"],
                      updated_at=asset["created_at"], request_params={"channel_authority": actor})
    expected = dict(sha256=asset["sha256"], size=asset["size_bytes"], mime="image/png")
    recheck()
    pinned = store.station_output(task, actor, 0)
    if pinned:
        if any(pinned[k] != v for k, v in expected.items()):
            raise ValueError("face_receipt_mismatch")
        ref = verify_original(store, task, actor, 0, pinned)
    else:
        # A lost commit response can outlive the local output.
        try:
            ref = verify_original(store, task, actor, 0, expected)
        except ValueError as exc:
            if str(exc) != "original_receipt_required":
                raise
            record = artifacts.get(context["artifact_id"], project)
            path = artifacts.content_path(record)
            if (record.to_dict() != asset or path.is_symlink() or not path.is_file()
                    or path.stat().st_size != expected["size"] or expected["size"] <= 0):
                raise ValueError("face_receipt_mismatch")
            ref = publish_original(store, task, 0, path.read_bytes(), expected["mime"], expected["sha256"],
                                   recheck=recheck)
        else:
            recheck()
            store.pin_station_output(task, actor, 0, expected["sha256"], expected["size"], expected["mime"], ref)
    recheck()
    return dict(request_id=request_id, status="completed", project_id=project,
                station_receipt={"artifact_id": "vfa1_" + ref["version_id"]}, **expected)


async def recover_face_request(store, artifacts: ArtifactStore, request_id: str, client=None) -> dict:
    saved = store.get_face_request(request_id)
    if saved is None:
        return {"request_id": request_id, "status": "not_found"}
    if saved["result"] is not None:
        return saved["result"]

    pending = {"request_id": request_id, "status": "pending"}
    if not saved["recoverable"]:
        return pending
    context = saved["request_data"]
    token = os.environ.get("FACEFUSION_REQUEST_TOKEN", "")
    current_origin = os.environ.get("IMAGE_FACE_FUSION_API_URL", "http://image-face-fusion:8000").rstrip("/")
    if not token or current_origin != context["origin"]:
        return pending

    async def read(http):
        url = f"{current_origin}/internal/v1/fuse/requests/{request_id}"
        headers = {"Authorization": "Bearer " + token, "X-VF-Face-Receipt-Store": context["receipt_store_id"]}
        response = await http.get(url, headers=headers)
        if response.status_code == 404:
            failure = response.json()
            if isinstance(failure, dict) and failure.get("error") == "request_not_found":
                return await http.post(url + "/seal", headers=headers, json={"request_digest": context["request_digest"]})
        return response

    try:
        if client is None:
            async with httpx.AsyncClient(timeout=5, trust_env=False, follow_redirects=False) as http:
                response = await read(http)
        else:
            response = await read(client)
        if response.status_code != 200:
            return pending
        result = apply_face_receipt(artifacts, context, request_id, response.json())
        if result is None:
            return pending
        return store.settle_face_request(request_id, {"request_id": request_id, **result})
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
        return pending
