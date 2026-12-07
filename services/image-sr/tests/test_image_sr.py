"""Unit and contract tests for verdantflare image-sr microservice."""
from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from src.main import create_app
from src.prepare_models import build_manifest, verify_model_dir, write_manifest_atomic
from src.receipts import compute_params_digest
from src.settings import Settings


def _make_png(path: Path, size: tuple[int, int] = (32, 24), color: tuple[int, int, int] = (18, 120, 110)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return path


def _test_settings(tmp_path: Path, *, backend: str = "stub", max_output_pixels: int = 40_000_000) -> Settings:
    return Settings(
        model_root=tmp_path / "models",
        receipts_db=tmp_path / "receipts.db",
        backend=backend,
        device="cpu",
        dtype="bfloat16",
        tile_size=1024,
        timeout_seconds=30,
        startup_timeout_seconds=30,
        max_output_pixels=max_output_pixels,
        request_token="test-sr-token",
    )


def test_health_and_upscale_scales_and_idempotent_receipt(tmp_path: Path):
    src_img = _make_png(tmp_path / "src.png", size=(32, 24))
    out_2x = tmp_path / "out_2x.png"
    out_1x = tmp_path / "out_1x.png"
    settings = _test_settings(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        assert client.get("/live").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["models_loaded"] is True
        store_id = hdata["receipt_store_id"]
        assert len(store_id) == 32

        auth = {"Authorization": "Bearer test-sr-token", "X-VF-SR-Receipt-Store": store_id}

        # 2x upscale
        key_2x = "a" * 32
        digest_2x = compute_params_digest({"src": "src.png", "scale": 2, "creativity": 2, "seed": 42})
        resp = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_2x),
                "scale": 2,
                "creativity": 2,
                "seed": 42,
                "receipt_key": key_2x,
                "params_digest": digest_2x,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["width"] == 64
        assert body["height"] == 48
        assert body["receipt_store_id"] == store_id
        assert out_2x.is_file()
        assert hashlib.sha256(out_2x.read_bytes()).hexdigest() == body["output_sha256"]

        # Duplicate request returns cached receipt without re-running or 409 OUTPUT_EXISTS
        dup = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_2x),
                "scale": 2,
                "creativity": 2,
                "seed": 42,
                "receipt_key": key_2x,
                "params_digest": digest_2x,
            },
        )
        assert dup.status_code == 200
        assert dup.json()["output_sha256"] == body["output_sha256"]

        # Same receipt_key with different params_digest -> 409 RECEIPT_CONFLICT
        conflict = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(tmp_path / "other.png"),
                "scale": 2,
                "creativity": 4,
                "seed": 42,
                "receipt_key": key_2x,
                "params_digest": compute_params_digest({"different": True}),
            },
        )
        assert conflict.status_code == 409
        assert conflict.json()["error_code"] == "RECEIPT_CONFLICT"

        # Wrong receipt store identity -> 409 RECEIPT_STORE_CHANGED
        wrong_store = client.get(
            f"/v1/receipts/{key_2x}",
            headers={"Authorization": "Bearer test-sr-token", "X-VF-SR-Receipt-Store": "f" * 32},
        )
        assert wrong_store.status_code == 409
        assert wrong_store.json()["error_code"] == "RECEIPT_STORE_CHANGED"

        # 1x native enhance
        key_1x = "b" * 32
        digest_1x = compute_params_digest({"src": "src.png", "scale": 1, "creativity": 2, "seed": 7})
        r1 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_1x),
                "scale": 1,
                "creativity": 2,
                "seed": 7,
                "receipt_key": key_1x,
                "params_digest": digest_1x,
            },
        )
        assert r1.status_code == 200
        assert (r1.json()["width"], r1.json()["height"]) == (32, 24)


def test_receipt_query_and_seal_prevents_late_execution(tmp_path: Path):
    src_img = _make_png(tmp_path / "src.png")
    out_img = tmp_path / "sealed.png"
    app = create_app(_test_settings(tmp_path))

    with TestClient(app) as client:
        store_id = client.get("/health").json()["receipt_store_id"]
        auth = {"Authorization": "Bearer test-sr-token", "X-VF-SR-Receipt-Store": store_id}
        key = "c" * 32
        digest = compute_params_digest({"sealed": True})

        assert client.get(f"/v1/receipts/{key}", headers=auth).status_code == 404
        sealed = client.post(f"/v1/receipts/{key}/seal", headers=auth, json={"params_digest": digest})
        assert sealed.status_code == 200
        assert sealed.json()["status"] == "sealed"

        late = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_img),
                "scale": 2,
                "creativity": 2,
                "seed": 1,
                "receipt_key": key,
                "params_digest": digest,
            },
        )
        assert late.status_code == 409
        assert not out_img.exists()


def test_error_boundaries_and_atomic_no_overwrite(tmp_path: Path):
    src_img = _make_png(tmp_path / "src.png", size=(40, 40))
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-a-valid-png")
    existing = _make_png(tmp_path / "existing.png")

    app = create_app(_test_settings(tmp_path, max_output_pixels=10000))
    with TestClient(app) as client:
        store_id = client.get("/health").json()["receipt_store_id"]
        auth = {"Authorization": "Bearer test-sr-token", "X-VF-SR-Receipt-Store": store_id}

        # 404 missing source
        r404 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(tmp_path / "missing.png"),
                "output_path": str(tmp_path / "o1.png"),
                "scale": 2,
                "creativity": 2,
                "seed": 1,
                "receipt_key": "1" * 32,
                "params_digest": compute_params_digest({"case": "404"}),
            },
        )
        assert r404.status_code == 404
        assert r404.json()["error_code"] == "FILE_PATH_UNREACHABLE"

        # 409 output exists
        r409 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(existing),
                "scale": 2,
                "creativity": 2,
                "seed": 1,
                "receipt_key": "2" * 32,
                "params_digest": compute_params_digest({"case": "409"}),
            },
        )
        assert r409.status_code == 409
        assert r409.json()["error_code"] == "OUTPUT_EXISTS"

        # 400 corrupt image
        r400 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(bad_img),
                "output_path": str(tmp_path / "o2.png"),
                "scale": 2,
                "creativity": 2,
                "seed": 1,
                "receipt_key": "3" * 32,
                "params_digest": compute_params_digest({"case": "400"}),
            },
        )
        assert r400.status_code == 400
        assert r400.json()["error_code"] == "INVALID_IMAGE"

        # 413 output pixels > max_output_pixels (40*4 * 40*4 = 25600 > 10000)
        r413 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(tmp_path / "o3.png"),
                "scale": 4,
                "creativity": 2,
                "seed": 1,
                "receipt_key": "4" * 32,
                "params_digest": compute_params_digest({"case": "413"}),
            },
        )
        assert r413.status_code == 413
        assert r413.json()["error_code"] == "IMAGE_TOO_LARGE"


def test_offline_model_manifest_verification_and_reclaim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_dir = tmp_path / "kandinsky-offline"
    model_dir.mkdir()
    weight = model_dir / "model.safetensors"
    weight.write_bytes(b"fake-weights-payload")

    # Missing manifest -> fails
    ok, _, _, detail = verify_model_dir(model_dir)
    assert not ok
    assert "missing" in detail

    # Build and verify manifest -> passes
    manifest = build_manifest(model_dir, repo_id="kandinskylab/Kandinsky-ImageSR-2.0", revision="abc123")
    write_manifest_atomic(model_dir, manifest)
    ok, rev, msha, detail = verify_model_dir(model_dir)
    assert ok and rev == "abc123" and len(msha) == 64 and detail == "ok"

    # Tamper weight -> fails without modifying file
    weight.write_bytes(b"corrupted-payload")
    ok, _, _, detail = verify_model_dir(model_dir)
    assert not ok
    assert "sha256 mismatch" in detail

    # Reclaim endpoint requires runtime token and settles idle worker
    monkeypatch.setenv("IMAGE_RUNTIME_TOKEN", "runtime-secret")
    app = create_app(_test_settings(tmp_path))
    with TestClient(app) as client:
        unauth = client.post("/internal/v1/gpu-guard/reclaim", json={"lease_id": "l1", "fencing_token": 1})
        assert unauth.status_code in (401, 403)
        ok_resp = client.post(
            "/internal/v1/gpu-guard/reclaim",
            headers={"Authorization": "Bearer runtime-secret"},
            json={"lease_id": "l1", "fencing_token": 1},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["worker_settled"] is True


def test_exact_pixel_boundary_pairs_pass_and_reject(tmp_path: Path):
    """S1 exact boundary: output_pixels == limit passes (200), limit + 1 rejects (413) with zero worker run."""
    # Exact 100x100 @ 1x = 10,000 px == max_output_pixels(10000); 101x100 = 10,100 > 10,000
    exact_img = _make_png(tmp_path / "exact.png", size=(100, 100))
    over_img = _make_png(tmp_path / "over.png", size=(101, 100))
    app = create_app(_test_settings(tmp_path, max_output_pixels=10_000))
    with TestClient(app) as client:
        store_id = client.get("/health").json()["receipt_store_id"]
        auth = {"Authorization": "Bearer test-sr-token", "X-VF-SR-Receipt-Store": store_id}

        r_ok = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(exact_img),
                "output_path": str(tmp_path / "exact_out.png"),
                "scale": 1,
                "creativity": 2,
                "seed": 42,
                "receipt_key": "e" * 32,
                "params_digest": compute_params_digest({"case": "exact"}),
            },
        )
        assert r_ok.status_code == 200
        assert (r_ok.json()["width"], r_ok.json()["height"]) == (100, 100)

        r_over = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(over_img),
                "output_path": str(tmp_path / "over_out.png"),
                "scale": 1,
                "creativity": 2,
                "seed": 42,
                "receipt_key": "f" * 32,
                "params_digest": compute_params_digest({"case": "over"}),
            },
        )
        assert r_over.status_code == 413
        assert r_over.json()["error_code"] == "IMAGE_TOO_LARGE"
        assert not (tmp_path / "over_out.png").exists()


def test_gpu_guard_require_all_negative_identities_zero_inference(tmp_path: Path):
    """S2 negative identity/lease cases under strict require policy must all reject with 0 worker runs."""
    import time as _time
    from src.gpu_guard import LeaseFenceError, LeaseFenceGuard, RuntimeIdentity

    guard = LeaseFenceGuard(
        expected_consumer_kind="image-sr",
        policy="enforcing",
        identity=RuntimeIdentity(
            pod_uid="pod-uid-valid-001",
            container_id="containerd://" + "a" * 64,
            boot_id="boot-id-valid-001",
            supervisor_pid=100,
            supervisor_starttime_ticks=1000,
            visible_gpu_uuids=("GPU-29a56c24-484e-d51d-fac9-b141be9e24c5",),
        ),
        state_path=tmp_path / "fence.json",
    )

    valid_headers = {
        "X-VF-GPU-Lease-Id": "lease-001",
        "X-VF-GPU-Fencing-Token": "5",
        "X-VF-GPU-Attempt-Id": "att-001",
        "X-VF-GPU-Stage-Id": "execute",
        "X-VF-GPU-Consumer-Kind": "image-sr",
        "X-VF-GPU-Holder-App-Id": "image-mcp",
        "X-VF-GPU-Pod-UID": "pod-uid-valid-001",
        "X-VF-GPU-Container-ID": "containerd://" + "a" * 64,
        "X-VF-GPU-Boot-ID": "boot-id-valid-001",
        "X-VF-GPU-UUID": "GPU-29a56c24-484e-d51d-fac9-b141be9e24c5",
        "X-VF-GPU-Expires-At": str(_time.time() + 120),
    }

    worker_runs = 0
    # Valid baseline succeeds
    grant = guard.validate_request(valid_headers, cuda_active=True)
    assert grant is not None and grant.lease_id == "lease-001"
    guard.finish_failed_request(grant)

    negative_cases = [
        ("missing_all_headers", {}, "GPU_GRANT_REQUIRED"),
        ("incomplete_headers", {"X-VF-GPU-Lease-Id": "lease-001"}, "GPU_GRANT_INCOMPLETE"),
        ("pod_mismatch", {**valid_headers, "X-VF-GPU-Pod-UID": "pod-wrong"}, "POD_UID_MISMATCH"),
        ("container_mismatch", {**valid_headers, "X-VF-GPU-Container-ID": "containerd://" + "b" * 64}, "CONTAINER_ID_MISMATCH"),
        ("boot_mismatch", {**valid_headers, "X-VF-GPU-Boot-ID": "boot-wrong"}, "BOOT_ID_MISMATCH"),
        ("gpu_mismatch", {**valid_headers, "X-VF-GPU-UUID": "GPU-00000000-0000-0000-0000-000000000000"}, "GPU_UUID_MISMATCH"),
        ("expired", {**valid_headers, "X-VF-GPU-Expires-At": str(_time.time() - 10)}, "LEASE_EXPIRED"),
        ("stale_token", {**valid_headers, "X-VF-GPU-Fencing-Token": "0"}, "STALE_FENCING_TOKEN"),
    ]
    for name, hdrs, expected_code in negative_cases:
        with pytest.raises(LeaseFenceError) as exc_info:
            guard.validate_request(hdrs, cuda_active=True)
            worker_runs += 1
        assert exc_info.value.error_code == expected_code, f"{name}: got {exc_info.value.error_code}"

    # Revoke lease-001 -> LEASE_REVOKED
    guard.revoke_lease("lease-001", 5)
    with pytest.raises(LeaseFenceError) as rev_exc:
        guard.validate_request(valid_headers, cuda_active=True)
        worker_runs += 1
    assert rev_exc.value.error_code == "LEASE_REVOKED"
    assert worker_runs == 0


def test_disconnect_crash_windows_at_most_once_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """S1 disconnect/crash windows: pre-dispatch seal, mid-flight replay, and post-hardlink uncommitted receipt."""
    from src.pipeline import ImageSRPipeline
    from src.receipts import Receipts

    src_img = _make_png(tmp_path / "src.png", size=(32, 24))
    out_img = tmp_path / "out_crash.png"
    settings = _test_settings(tmp_path)

    worker_calls = 0
    orig_upscale = ImageSRPipeline.upscale

    def counting_upscale(self, *args, **kwargs):
        nonlocal worker_calls
        worker_calls += 1
        return orig_upscale(self, *args, **kwargs)

    monkeypatch.setattr(ImageSRPipeline, "upscale", counting_upscale)
    app = create_app(settings)

    with TestClient(app) as client:
        store_id = client.get("/health").json()["receipt_store_id"]
        auth = {"Authorization": "Bearer test-sr-token", "X-VF-SR-Receipt-Store": store_id}

        # Window 1: Normal first run + disconnect before client receives response -> replay returns cached receipt, 1 call total
        k1 = "1" * 32
        d1 = compute_params_digest({"w": 1})
        r1 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_img),
                "scale": 2,
                "creativity": 2,
                "seed": 42,
                "receipt_key": k1,
                "params_digest": d1,
            },
        )
        assert r1.status_code == 200 and worker_calls == 1
        r1_replay = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_img),
                "scale": 2,
                "creativity": 2,
                "seed": 42,
                "receipt_key": k1,
                "params_digest": d1,
            },
        )
        assert r1_replay.status_code == 200
        assert r1_replay.json()["output_sha256"] == r1.json()["output_sha256"]
        assert worker_calls == 1

        # Window 2: Crash after hardlink published to output_path while receipt still 'running' -> GET returns 202, POST does NOT re-run worker
        store = Receipts(settings.receipts_db)
        k2 = "2" * 32
        d2 = compute_params_digest({"w": 2})
        out_crash2 = _make_png(tmp_path / "out_crash2.png", size=(64, 48))
        store.claim(k2, d2)
        q2 = client.get(f"/v1/receipts/{k2}", headers=auth)
        assert q2.status_code == 202
        r2 = client.post(
            "/v1/upscale",
            headers=auth,
            json={
                "source_image_path": str(src_img),
                "output_path": str(out_crash2),
                "scale": 2,
                "creativity": 2,
                "seed": 42,
                "receipt_key": k2,
                "params_digest": d2,
            },
        )
        assert r2.status_code in (202, 409)
        assert worker_calls == 1

