"""Offline model preparation and SHA-256 manifest verifier for Kandinsky-ImageSR-2.0."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


MANIFEST_NAME = "model_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_model_dir(model_root: Path) -> tuple[bool, str, str, str]:
    """Verify offline model directory against model_manifest.json.

    Returns (ok, revision, manifest_sha256, detail).
    Never downloads or mutates model files.
    """
    manifest_path = model_root / MANIFEST_NAME
    if not manifest_path.is_file():
        return False, "", "", f"missing {MANIFEST_NAME} under {model_root}"
    try:
        raw = manifest_path.read_bytes()
        manifest_sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return False, "", "", f"invalid {MANIFEST_NAME}: {exc}"

    files = data.get("files")
    revision = str(data.get("revision") or "")
    if not isinstance(files, dict) or not files:
        return False, revision, manifest_sha, "manifest contains no tracked model files"

    for rel_path, expected_sha in sorted(files.items()):
        target = (model_root / rel_path).resolve()
        try:
            target.relative_to(model_root.resolve())
        except ValueError:
            return False, revision, manifest_sha, f"manifest path escapes model_root: {rel_path}"
        if not target.is_file():
            return False, revision, manifest_sha, f"missing model file: {rel_path}"
        actual_sha = sha256_file(target)
        if actual_sha != str(expected_sha).lower():
            return False, revision, manifest_sha, f"sha256 mismatch for {rel_path}"

    return True, revision, manifest_sha, "ok"


def build_manifest(model_root: Path, *, repo_id: str, revision: str) -> dict:
    """Compute immutable SHA-256 manifest for all non-manifest files under model_root."""
    files: dict[str, str] = {}
    for path in sorted(model_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(model_root).as_posix()
        if rel == MANIFEST_NAME or rel.startswith(".cache/"):
            continue
        files[rel] = sha256_file(path)
    if not files:
        raise RuntimeError(f"no model files found under {model_root}")
    return {
        "repo_id": repo_id,
        "revision": revision,
        "files": files,
    }


def write_manifest_atomic(model_root: Path, manifest: dict) -> Path:
    manifest_path = model_root / MANIFEST_NAME
    model_root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=str(model_root))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, manifest_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return manifest_path


def prepare_models() -> int:
    model_root = Path(os.environ.get("IMAGE_SR_MODEL_ROOT", "/models/image-sr/kandinsky-imagesr-2.0"))
    repo_id = os.environ.get("IMAGE_SR_MODEL_REPO", "kandinskylab/Kandinsky-ImageSR-2.0")
    revision = os.environ.get("IMAGE_SR_MODEL_REVISION", "main")
    source = os.environ.get("IMAGE_SR_MODEL_SOURCE", "huggingface").strip().lower()

    if (model_root / MANIFEST_NAME).is_file():
        ok, rev, msha, detail = verify_model_dir(model_root)
        if ok:
            print(json.dumps({"status": "verified_existing", "revision": rev, "manifest_sha256": msha}))
            return 0
        print(json.dumps({"status": "corrupted_existing", "detail": detail}), file=sys.stderr)
        return 1

    model_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".image-sr-stage-", dir=str(model_root.parent)))
    try:
        if source == "modelscope":
            from modelscope import snapshot_download  # type: ignore

            snapshot_download(repo_id, revision=revision, local_dir=str(staging))
        else:
            from huggingface_hub import snapshot_download  # type: ignore

            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(staging),
                local_dir_use_symlinks=False,
            )
        manifest = build_manifest(staging, repo_id=repo_id, revision=revision)
        write_manifest_atomic(staging, manifest)
        if model_root.exists():
            raise RuntimeError(f"target model_root already exists: {model_root}")
        shutil.move(str(staging), str(model_root))
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    ok, rev, msha, detail = verify_model_dir(model_root)
    if not ok:
        raise RuntimeError(f"post-download verification failed: {detail}")
    print(json.dumps({"status": "prepared", "revision": rev, "manifest_sha256": msha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(prepare_models())
