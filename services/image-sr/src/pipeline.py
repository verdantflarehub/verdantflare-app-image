"""Parent-process supervisor and atomic file publisher for image-sr."""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import threading
import uuid

from PIL import Image

from src.errors import ImageSRPipelineError
from src.gpu_guard import RuntimeIdentity, detect_runtime_identity
from src.prepare_models import verify_model_dir
from src.settings import Settings
from src.worker import worker_main


def _fsync_parent_dir(path: Path) -> None:
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(str(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ImageSRPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.runtime_identity: RuntimeIdentity = detect_runtime_identity()
        self._state_lock = threading.RLock()
        self._busy_lock = threading.Lock()
        self._active_tasks = 0
        self._ctx = mp.get_context("spawn")
        self._proc: mp.Process | None = None
        self._conn = None
        self._ready = False
        self._detail = "not_started"
        self._model_revision = ""
        self._model_manifest_sha256 = ""

    @property
    def active_tasks(self) -> int:
        with self._state_lock:
            return self._active_tasks

    def start(self) -> None:
        with self._state_lock:
            if self._proc is not None and self._proc.is_alive() and self._ready:
                return
            self._terminate_worker_locked()
            if self.settings.backend == "kandinsky":
                ok, rev, msha, detail = verify_model_dir(self.settings.model_root)
                self._model_revision = rev
                self._model_manifest_sha256 = msha
                if not ok:
                    self._ready = False
                    self._detail = detail
                    return
            else:
                self._model_revision = "stub-test"
                self._model_manifest_sha256 = "0" * 64

            parent_conn, child_conn = self._ctx.Pipe(duplex=True)
            cfg = {
                "backend": self.settings.backend,
                "model_root": str(self.settings.model_root),
                "device": self.settings.device,
                "dtype": self.settings.dtype,
            }
            proc = self._ctx.Process(target=worker_main, args=(child_conn, cfg), daemon=True)
            proc.start()
            child_conn.close()

            if not parent_conn.poll(self.settings.startup_timeout_seconds):
                self._kill_process(proc)
                parent_conn.close()
                self._ready = False
                self._detail = "worker_startup_timeout"
                return

            init_msg = parent_conn.recv()
            if init_msg.get("event") != "ready":
                self._kill_process(proc)
                parent_conn.close()
                self._ready = False
                self._detail = str(init_msg.get("error") or "worker_init_failed")
                return

            self._proc = proc
            self._conn = parent_conn
            self._ready = True
            self._detail = "ok"

    def close(self) -> None:
        with self._state_lock:
            self._terminate_worker_locked()
            self._ready = False
            self._detail = "closed"

    def evict_idle_vram(self) -> bool:
        with self._state_lock:
            if self._active_tasks > 0:
                return False
            self._terminate_worker_locked()
            self._ready = False
            self._detail = "evicted_idle"
            return True

    def _terminate_worker_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            self._kill_process(self._proc)
            self._proc = None

    @staticmethod
    def _kill_process(proc: mp.Process) -> None:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)

    def health(self) -> dict:
        with self._state_lock:
            alive = self._proc is not None and self._proc.is_alive() and self._ready
            cuda_active = self.settings.backend == "kandinsky" and self.settings.device == "cuda"
            return {
                "status": "healthy" if alive else "unhealthy",
                "models_loaded": alive,
                "active_tasks": self._active_tasks,
                "backend": self.settings.backend,
                "provider": "cuda" if cuda_active else "cpu",
                "cuda_available": cuda_active,
                "execution_provider": "CUDAExecutionProvider" if cuda_active else "CPUExecutionProvider",
                "model_revision": self._model_revision,
                "model_manifest_sha256": self._model_manifest_sha256,
                "runtime_identity": self.runtime_identity.to_dict(),
                "detail": self._detail if not alive else "ok",
            }

    def upscale(
        self,
        *,
        source_image_path: str,
        output_path: str,
        scale: int,
        creativity: int,
        seed: int,
    ) -> dict:
        if scale not in (1, 2, 4):
            raise ImageSRPipelineError(422, "INVALID_PARAMETERS", "scale must be 1, 2, or 4")
        if not (0 <= creativity <= 8):
            raise ImageSRPipelineError(422, "INVALID_PARAMETERS", "creativity must be in 0..8")

        src = Path(source_image_path)
        dst = Path(output_path)
        if not src.is_file():
            raise ImageSRPipelineError(404, "FILE_PATH_UNREACHABLE", f"source image not found: {source_image_path}")
        if dst.exists():
            raise ImageSRPipelineError(409, "OUTPUT_EXISTS", f"output path already exists: {output_path}")

        try:
            with Image.open(src) as img:
                img.verify()
            with Image.open(src) as img:
                in_w, in_h = img.size
        except Exception as exc:
            raise ImageSRPipelineError(400, "INVALID_IMAGE", f"unreadable image: {exc}") from exc

        projected_pixels = (in_w * scale) * (in_h * scale)
        if projected_pixels > self.settings.max_output_pixels:
            raise ImageSRPipelineError(
                413,
                "IMAGE_TOO_LARGE",
                f"projected output pixels {projected_pixels} exceeds max {self.settings.max_output_pixels}",
            )

        if not self._busy_lock.acquire(blocking=False):
            raise ImageSRPipelineError(503, "WORKER_BUSY", "image-sr worker is currently busy")

        temp_file: Path | None = None
        try:
            with self._state_lock:
                if self._proc is None or not self._proc.is_alive() or not self._ready:
                    self.start()
                if not self._ready or self._conn is None or self._proc is None or not self._proc.is_alive():
                    raise ImageSRPipelineError(503, "MODEL_NOT_READY", f"image-sr worker not ready: {self._detail}")
                self._active_tasks += 1

            dst.parent.mkdir(parents=True, exist_ok=True)
            temp_file = dst.parent / f".image-sr-tmp-{uuid.uuid4().hex}.png"

            try:
                self._conn.send(
                    {
                        "cmd": "upscale",
                        "source_image_path": str(src),
                        "temp_output_path": str(temp_file),
                        "scale": scale,
                        "creativity": creativity,
                        "seed": seed,
                    }
                )
                if not self._conn.poll(self.settings.timeout_seconds):
                    with self._state_lock:
                        self._terminate_worker_locked()
                        self._ready = False
                        self._detail = "worker_timeout"
                    raise ImageSRPipelineError(504, "WORKER_TIMEOUT", "image-sr inference timed out")
                reply = self._conn.recv()
            except ImageSRPipelineError:
                raise
            except Exception as exc:
                with self._state_lock:
                    self._terminate_worker_locked()
                    self._ready = False
                    self._detail = f"worker_crashed: {exc}"
                raise ImageSRPipelineError(503, "WORKER_EXITED", f"worker exited unexpectedly: {exc}") from exc

            if not reply.get("ok"):
                raise ImageSRPipelineError(
                    500,
                    str(reply.get("error_code") or "INFERENCE_FAILED"),
                    str(reply.get("message") or "inference failed"),
                )

            if not temp_file.is_file():
                raise ImageSRPipelineError(500, "OUTPUT_MISSING", "worker completed without writing output")

            with Image.open(temp_file) as out_img:
                out_img.verify()
            with Image.open(temp_file) as out_img:
                out_w, out_h = out_img.size

            with temp_file.open("r+b") as f:
                os.fsync(f.fileno())
                f.seek(0)
                output_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
            output_bytes = temp_file.stat().st_size

            try:
                os.link(temp_file, dst)
            except FileExistsError as exc:
                raise ImageSRPipelineError(409, "OUTPUT_EXISTS", f"output path already exists: {output_path}") from exc
            finally:
                if temp_file.exists():
                    temp_file.unlink(missing_ok=True)
                temp_file = None

            _fsync_parent_dir(dst.parent)

            gpu_uuid = self.runtime_identity.visible_gpu_uuids[0] if self.runtime_identity.visible_gpu_uuids else ""
            return {
                "status": "completed",
                "output_path": str(dst),
                "output_sha256": output_sha256,
                "width": out_w,
                "height": out_h,
                "bytes": output_bytes,
                "media_type": "image/png",
                "execution": {
                    "engine": self.settings.engine_name,
                    "backend": self.settings.backend,
                    "backend_version": self.settings.service_version,
                    "model_revision": self._model_revision,
                    "model_sha256": self._model_manifest_sha256,
                    "scale": scale,
                    "creativity": creativity,
                    "seed": seed,
                    "tile_size": self.settings.tile_size,
                    "inference_time_ms": int(reply.get("inference_time_ms") or 0),
                    "gpu_uuid": gpu_uuid,
                },
            }
        finally:
            if temp_file is not None and temp_file.exists():
                temp_file.unlink(missing_ok=True)
            with self._state_lock:
                if self._active_tasks > 0:
                    self._active_tasks -= 1
            self._busy_lock.release()
