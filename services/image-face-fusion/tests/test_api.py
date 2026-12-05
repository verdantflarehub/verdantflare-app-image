import os
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from PIL import Image
from starlette.testclient import TestClient

from src.main import app


class TestImageFaceFusionAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.temp_dir = tempfile.mkdtemp(prefix="test_face_fusion_")
        self.temp_path = Path(self.temp_dir)

        # Create dummy target 4K canvas image
        self.target_img_path = self.temp_path / "canvas_4k.png"
        img_target = Image.new("RGB", (2160, 3840), color=(180, 150, 130))
        img_target.save(self.target_img_path, format="PNG")

        # Create dummy source face identity image
        self.source_img_path = self.temp_path / "xiaoyue_id.png"
        img_source = Image.new("RGB", (1024, 1536), color=(220, 200, 190))
        img_source.save(self.source_img_path, format="PNG")

        self.output_img_path = self.temp_path / "fused_output.png"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_health_unready_and_liveness(self):
        with mock.patch("src.main.pipeline.health", return_value={
            "status": "not_ready", "cuda_available": False,
            "execution_provider": "unavailable", "models_loaded": {},
        }):
            self.assertEqual(self.client.get("/health").status_code, 503)
        self.assertEqual(self.client.get("/live").status_code, 200)

    def test_health_ready(self):
        with mock.patch("src.main.pipeline.health", return_value={
            "status": "healthy", "cuda_available": False,
            "execution_provider": "CPUExecutionProvider", "models_loaded": {"fixture": True},
        }):
            self.assertEqual(self.client.get("/health").status_code, 200)

    @mock.patch("src.main.pipeline.detect_face")
    def test_detect_face_success(self, mock_detect):
        """Test POST /v1/detect succeeds for valid image."""
        mock_detect.return_value = {
            "face_count": 1,
            "pitch": 2.5,
            "yaw": -1.0,
            "roll": 0.5,
            "confidence": 0.98,
            "bounding_box": [100, 200, 300, 400],
            "pose_safe": True,
        }
        payload = {"image_path": str(self.target_img_path), "target_face_index": 1}
        resp = self.client.post("/v1/detect", json=payload)
        self.assertEqual(resp.status_code, 200)
        mock_detect.assert_called_once_with(str(self.target_img_path), 1)
        data = resp.json()
        self.assertGreaterEqual(data["face_count"], 1)
        self.assertIn("pitch", data)
        self.assertIn("yaw", data)
        self.assertIn("roll", data)
        self.assertTrue(data["pose_safe"])
        self.assertEqual(len(data["bounding_box"]), 4)

    def test_detect_face_file_not_found(self):
        """Test POST /v1/detect returns 404 for nonexistent image."""
        payload = {"image_path": "/nonexistent/path/image.png"}
        resp = self.client.post("/v1/detect", json=payload)
        self.assertEqual(resp.status_code, 404)
        data = resp.json()
        self.assertEqual(data["error_code"], "FILE_PATH_UNREACHABLE")

    @mock.patch("src.main.pipeline.fuse")
    def test_fuse_face_success(self, mock_fuse):
        """Test POST /v1/fuse executes end-to-end and outputs file with metrics."""
        self.output_img_path.touch()
        mock_fuse.return_value = {
            "status": "success",
            "output_path": str(self.output_img_path),
            "detected_faces": 1,
            "arcface_similarity": 0.892,
            "inference_time_ms": 120,
            "pipeline": "facefusion-3.9.0+hyperswap_1a_256+codeformer",
        }
        payload = {
            "target_image_path": str(self.target_img_path),
            "source_face_path": str(self.source_img_path),
            "target_face_index": 0,
            "identity_strength": 0.95,
            "restore_face": True,
            "restoration_fidelity": 0.85,
            "output_path": str(self.output_img_path),
        }
        resp = self.client.post("/v1/fuse", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "success")
        self.assertTrue(self.output_img_path.is_file())
        self.assertGreaterEqual(data["arcface_similarity"], 0.85)
        self.assertGreaterEqual(data["inference_time_ms"], 0)
        self.assertEqual(data["pipeline"], "facefusion-3.9.0+hyperswap_1a_256+codeformer")

    def test_fuse_face_validation_error(self):
        """Test POST /v1/fuse rejects invalid identity_strength."""
        payload = {
            "target_image_path": str(self.target_img_path),
            "source_face_path": str(self.source_img_path),
            "identity_strength": 1.5,  # Out of range [0.5, 1.0]
            "output_path": str(self.output_img_path),
        }
        resp = self.client.post("/v1/fuse", json=payload)
        self.assertEqual(resp.status_code, 422)

    @mock.patch("src.main.pipeline.fuse")
    def test_tracked_fuse_persists_original_result_and_deduplicates(self, fuse):
        self.output_img_path.write_bytes(b"isolated finite output")
        fuse.return_value = {"status": "success", "output_path": str(self.output_img_path),
                             "detected_faces": 1, "arcface_similarity": 0.9,
                             "inference_time_ms": 2, "pipeline": "fixture"}
        request_id = "a" * 32
        token = "s" * 32
        headers = {"Authorization": f"Bearer {token}", "X-VF-Face-Request-ID": request_id}
        payload = {"target_image_path": str(self.target_img_path),
                   "source_face_path": str(self.source_img_path), "output_path": str(self.output_img_path)}
        path = f"/internal/v1/fuse/requests/{request_id}"
        with mock.patch.dict(os.environ, {"FACEFUSION_REQUEST_TOKEN": token,
                                          "FACEFUSION_RECEIPTS_DB": str(self.temp_path / "receipts.sqlite")}):
            self.assertEqual(self.client.get(path).status_code, 401)
            store_id = self.client.get("/internal/v1/fuse/receipt-store", headers=headers).json()["receipt_store_id"]
            headers["X-VF-Face-Receipt-Store"] = store_id
            self.assertEqual(self.client.get(path, headers=headers).status_code, 404)
            self.assertEqual(self.client.post("/internal/v1/fuse/requests", headers=headers, json=payload).status_code, 200)
            recovered = TestClient(app).get(path, headers=headers).json()
            self.assertEqual(recovered["request_id"], request_id)
            self.assertEqual(recovered["status"], "completed")
            duplicate = self.client.post("/internal/v1/fuse/requests", headers=headers, json=payload)
            self.assertEqual(duplicate.json(), recovered)
            self.assertEqual(self.client.post("/internal/v1/fuse/requests", headers=headers, json={**payload, "restore_face": False}).status_code, 409)
        fuse.assert_called_once()

    @mock.patch("src.main.pipeline.fuse")
    def test_unaccepted_request_can_be_sealed_without_late_execution(self, fuse):
        from src.receipts import request_digest
        from src.schemas import FuseRequest

        request_id = "b" * 32
        headers = {"Authorization": "Bearer " + "s" * 32, "X-VF-Face-Request-ID": request_id}
        payload = FuseRequest(target_image_path=str(self.target_img_path), source_face_path=str(self.source_img_path),
                              output_path=str(self.output_img_path)).model_dump()
        path = f"/internal/v1/fuse/requests/{request_id}/seal"
        with mock.patch.dict(os.environ, {"FACEFUSION_REQUEST_TOKEN": "s" * 32,
                                          "FACEFUSION_RECEIPTS_DB": str(self.temp_path / "receipts.sqlite")}):
            store_id = self.client.get("/internal/v1/fuse/receipt-store", headers=headers).json()["receipt_store_id"]
            headers["X-VF-Face-Receipt-Store"] = store_id
            data = {"request_digest": request_digest(payload)}
            with mock.patch.dict(os.environ, {"FACEFUSION_RECEIPTS_DB": str(self.temp_path / "replaced.sqlite")}):
                self.assertEqual(self.client.post(path, headers=headers, json=data).status_code, 409)
            sealed = self.client.post(path, headers=headers, json=data)
            self.assertEqual(sealed.json()["result"], {"error_code": "request_not_accepted"})
            late = self.client.post("/internal/v1/fuse/requests", headers=headers, json=payload)
            self.assertEqual(late.json(), sealed.json())
        fuse.assert_not_called()

    def test_fuse_face_missing_source(self):
        """Test POST /v1/fuse returns 404 when source image is missing."""
        payload = {
            "target_image_path": str(self.target_img_path),
            "source_face_path": "/missing/source_id.png",
            "output_path": str(self.output_img_path),
        }
        resp = self.client.post("/v1/fuse", json=payload)
        self.assertEqual(resp.status_code, 404)
        data = resp.json()
        self.assertEqual(data["error_code"], "FILE_PATH_UNREACHABLE")


if __name__ == "__main__":
    unittest.main()
