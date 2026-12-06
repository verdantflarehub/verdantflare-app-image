FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    IMAGE_SR_MODEL_ROOT=/models/image-sr/kandinsky-imagesr-2.0 \
    IMAGE_SR_RECEIPTS_DB=/data/projects/image/.image-sr-receipts.db \
    IMAGE_SR_BACKEND=kandinsky \
    IMAGE_SR_DEVICE=cuda \
    IMAGE_SR_DTYPE=bfloat16

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml upstream.lock.json /app/
RUN python3.12 -m pip install --no-cache-dir --break-system-packages \
    fastapi uvicorn[standard] pydantic Pillow httpx \
    torch diffusers transformers accelerate safetensors huggingface-hub && \
    python3.12 -m pip install --no-cache-dir --break-system-packages \
    "kandinsky-image-sr @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/main/python/kandinsky_image_sr-1.1.1-py3-none-any.whl"

COPY src /app/src

EXPOSE 8080

CMD ["python3.12", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
