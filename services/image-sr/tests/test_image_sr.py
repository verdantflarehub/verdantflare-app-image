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
