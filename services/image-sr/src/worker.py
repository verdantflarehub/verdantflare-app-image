"""Dedicated spawn GPU worker for Kandinsky-ImageSR-2.0 inference."""
from __future__ import annotations

from multiprocessing.connection import Connection
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageFilter


def _load_kandinsky_pipeline(model_root: str, device: str, dtype_name: str):
    import torch  # type: ignore

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)

    try:
        from kandinsky_image_sr import KandinskyImageSRPipeline  # type: ignore

        try:
            pipe = KandinskyImageSRPipeline.from_pretrained(
                model_root,
                dtype=torch_dtype,
                local_files_only=True,
            )
        except TypeError:
            pipe = KandinskyImageSRPipeline.from_pretrained(
                model_root,
                torch_dtype=torch_dtype,
                local_files_only=True,
            )
    except ImportError:
        from diffusers import DiffusionPipeline  # type: ignore

        pipe = DiffusionPipeline.from_pretrained(
            model_root,
            torch_dtype=torch_dtype,
            local_files_only=True,
            trust_remote_code=True,
        )

    if device == "cuda" and torch.cuda.is_available():
        pipe = pipe.to("cuda")
    return pipe, torch


def _run_stub_upscale(source_path: str, temp_output_path: str, scale: int, creativity: int) -> tuple[int, int]:
    with Image.open(source_path) as img:
        rgb = img.convert("RGB")
        target_w = rgb.width * scale
        target_h = rgb.height * scale
        out = rgb.resize((target_w, target_h), Image.Resampling.BICUBIC) if scale > 1 else rgb.copy()
        if creativity > 0:
            out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=min(150, 20 * creativity), threshold=3))
        out.save(temp_output_path, format="PNG")
        return out.width, out.height


def worker_main(conn: Connection, config: dict[str, Any]) -> None:
    backend = config["backend"]
    model_root = config["model_root"]
    device = config["device"]
    dtype_name = config["dtype"]

    pipe = None
    torch_mod = None
    try:
        if backend == "kandinsky":
            pipe, torch_mod = _load_kandinsky_pipeline(model_root, device, dtype_name)
        elif backend != "stub":
            raise ValueError(f"unsupported IMAGE_SR_BACKEND: {backend}")
        conn.send({"event": "ready", "backend": backend, "device": device})
    except BaseException as exc:
        conn.send({"event": "init_error", "error": f"{type(exc).__name__}: {exc}"})
        return

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None or msg.get("cmd") == "shutdown":
            break
        if msg.get("cmd") == "ping":
            conn.send({"ok": True})
            continue
        if msg.get("cmd") == "upscale":
            started = time.monotonic()
            try:
                source_path = msg["source_image_path"]
                temp_output_path = msg["temp_output_path"]
                scale = int(msg["scale"])
                creativity = int(msg["creativity"])
                seed = int(msg["seed"])

                if backend == "stub":
                    width, height = _run_stub_upscale(source_path, temp_output_path, scale, creativity)
                else:
                    assert pipe is not None and torch_mod is not None
                    import inspect

                    torch_mod.manual_seed(seed)
                    if device == "cuda" and torch_mod.cuda.is_available():
                        torch_mod.cuda.manual_seed_all(seed)
                    call_kwargs: dict[str, Any] = {
                        "upscale_factor": scale,
                        "creativity": creativity,
                    }
                    sig = inspect.signature(pipe.__call__)
                    if "generator" in sig.parameters:
                        call_kwargs["generator"] = torch_mod.Generator(
                            device=device if device == "cuda" else "cpu"
                        ).manual_seed(seed)
                    with Image.open(source_path) as img:
                        rgb = img.convert("RGB")
                        result = pipe(rgb, **call_kwargs)
                    out_img = result.images[0]
                    Path(temp_output_path).parent.mkdir(parents=True, exist_ok=True)
                    out_img.save(temp_output_path, format="PNG")
                    width, height = out_img.width, out_img.height

                elapsed_ms = int((time.monotonic() - started) * 1000)
                conn.send({"ok": True, "width": width, "height": height, "inference_time_ms": elapsed_ms})
            except BaseException as exc:
                conn.send({"ok": False, "error_code": "INFERENCE_FAILED", "message": f"{type(exc).__name__}: {exc}"})
