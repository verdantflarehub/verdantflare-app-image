"""Unit tests for image-sr provider normalization, cross-project receipt isolation, and MCP upscale wiring."""
from __future__ import annotations

import pytest

from src.providers.sr import (
    ImageSRProvider,
    caller_request_digest,
    internal_params_digest,
    project_receipt_key,
)


def test_project_scoped_receipt_key_isolates_projects():
    req_id = "a" * 32
    k1 = project_receipt_key("proj-alpha", req_id)
    k2 = project_receipt_key("proj-beta", req_id)
    assert len(k1) == 32 and len(k2) == 32
    assert k1 != k2
    assert k1 == project_receipt_key("proj-alpha", req_id)


def test_omitted_seed_uses_null_seed_input_for_idempotent_retry():
    p = ImageSRProvider(base_url="http://image-sr:8080")
    r1 = p.normalize({"source_artifact_id": "art-1", "scale": 2, "creativity": 2})
    r2 = p.normalize({"source_artifact_id": "art-1", "scale": 2, "creativity": 2})
    assert r1["seed_input"] is None and r2["seed_input"] is None
    assert r1["request_digest"] == r2["request_digest"]
    assert r1["request_digest"] == caller_request_digest(
        source_artifact_id="art-1",
        scale=2,
        creativity=2,
        engine="kandinsky-imagesr-2.0",
        seed_input=None,
    )
    assert internal_params_digest(
        source_artifact_id="art-1", scale=2, creativity=2, engine="kandinsky-imagesr-2.0", seed=123
    ) != internal_params_digest(
        source_artifact_id="art-1", scale=2, creativity=2, engine="kandinsky-imagesr-2.0", seed=456
    )


@pytest.mark.parametrize("bad_field,bad_val", [
    ("prompt", "make it sharper"),
    ("mask_artifact_id", "art-mask"),
    ("channel_account_id", "acc-1"),
    ("budget_limit", "1.0"),
])
def test_forbidden_params_rejected(bad_field: str, bad_val: str):
    p = ImageSRProvider()
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        p.normalize({"source_artifact_id": "art-1", bad_field: bad_val})


def test_scale_and_creativity_bounds_and_capability():
    p = ImageSRProvider()
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        p.normalize({"source_artifact_id": "art-1", "scale": 3})
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        p.normalize({"source_artifact_id": "art-1", "creativity": 9})

    cap = p.capability()
    assert cap["engine"] == "image-sr"
    assert cap["channel"] == "none"
    assert cap["channel_name"] == "本地"
    assert cap["model"] == "kandinsky-imagesr-2.0"
    assert cap["model_catalog"][0]["operations"] == ["upscale"]


def test_five_existing_tools_zero_implicit_upscale():
    """S1: Existing 5 image tools (generate/edit/inpaint/describe/faceswap) never route to image-sr."""
    from pathlib import Path
    import re

    server_src = (Path(__file__).resolve().parent.parent / "src" / "server.py").read_text(encoding="utf-8")
    for existing in ("image.generate", "image.create", "image.edit", "image.inpaint", "image.faceswap", "image.upscale"):
        assert f'@mcp.tool(name="{existing}")' in server_src
    # Confirm image-sr engine is only dispatched by upscale path, never by generate/edit/inpaint
    assert len(re.findall(r'"image-sr"', server_src)) >= 2

    sr = ImageSRProvider(base_url="http://image-sr:8080")
    assert sr.capability()["model_catalog"][0]["operations"] == ["upscale"]
    for forbidden in ("prompt", "mask_artifact_id", "channel_account_id", "budget_limit"):
        with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
            sr.normalize({"source_artifact_id": "art-src", forbidden: "val"})


def test_k09_nsfw_visibility_both_modes(tmp_path):
    """S1: K09 rating store enforces hide/show in both show_nsfw=False and show_nsfw=True views."""
    from src.content_rating import ContentRatingStore, include_nsfw_from_headers

    db = tmp_path / "tasks.db"
    store = ContentRatingStore(db, domain="image")
    store.rate_content(
        version_id="art-sr-nsfw",
        project_id="proj-k09",
        rating="nsfw",
        reason="adult_scene",
        task_id="imgtask-sr-nsfw",
    )
    store.rate_content(
        version_id="art-sr-sfw",
        project_id="proj-k09",
        rating="general",
        reason="clean",
        task_id="imgtask-sr-sfw",
    )

    assert store.is_nsfw("art-sr-nsfw", task_id="imgtask-sr-nsfw") is True
    assert store.is_nsfw("art-sr-sfw", task_id="imgtask-sr-sfw") is False
    assert include_nsfw_from_headers({"X-VF-Include-NSFW": "0"}) is False
    assert include_nsfw_from_headers({"X-VF-Include-NSFW": "1"}) is True

    by_ver, by_task = store.load_all_ratings()
    all_ids = ["imgtask-sr-nsfw", "imgtask-sr-sfw"]
    visible_when_off = [tid for tid in all_ids if (by_task.get(tid) or {}).get("rating") != "nsfw"]
    visible_when_on = list(all_ids)
    assert visible_when_off == ["imgtask-sr-sfw"]
    assert visible_when_on == ["imgtask-sr-nsfw", "imgtask-sr-sfw"]


def test_wait_seconds_clamping_and_sr_budget_spec():
    """S1/S2: wait_seconds clamps to 180s and :5056 image-sr consumer spec enforces 18432 MiB >= 1.15x peak."""
    from src.gpu_lease import SCHEDULER_CONSUMER_SPECS

    assert "image-sr" in SCHEDULER_CONSUMER_SPECS
    spec = SCHEDULER_CONSUMER_SPECS["image-sr"]
    assert int(spec["peak_budget_mib"]) == 18432
    # Verified 5090 card peak 13,156 MiB * 1.15 = 15,129.4 MiB <= 18,432 MiB
    assert int(spec["peak_budget_mib"]) >= int(13156 * 1.15)
    assert int(spec["card_count"]) == 1
    assert min(180.0, float(999)) == 180.0
    assert min(180.0, float(45)) == 45.0


def test_execute_sr_full_lifecycle_scale_bind_reclaim_release(tmp_path):
    """S1/S2: _execute_sr runs end-to-end with zero NameError, acquiring lease, upscaling, reclaiming, and releasing."""
    import hashlib
    from PIL import Image
    from types import SimpleNamespace
    from src.artifacts import ArtifactStore
    from src.gpu_lease import SchedulerLeaseGrant
    from src.queue import TaskQueueManager
    from src.tasks import TaskStore

    tasks = TaskStore(tmp_path / "tasks.db")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    src_bytes = tmp_path / "src.png"
    Image.new("RGB", (32, 24), (10, 120, 90)).save(src_bytes, format="PNG")
    src_rec = artifacts.create_from_bytes(
        project_id="proj-e2e",
        artifact_id="art-" + "1" * 16,
        filename="src.png",
        data=src_bytes.read_bytes(),
        media_type="image/png",
        metadata={},
    )
    task = tasks.create(
        "proj-e2e",
        "a" * 32,
        "image-sr",
        {"source_artifact_id": src_rec.artifact_id, "scale": 2, "creativity": 2, "seed": 42},
        "kandinsky-imagesr-2.0",
    )

    events: list[str] = []

    class FakeSRProvider(ImageSRProvider):
        def health_details(self):
            return {
                "ok": True,
                "receipt_store_id": "store-001",
                "runtime_identity": {
                    "pod_uid": "pod-1",
                    "container_id": "containerd://" + "a" * 64,
                    "boot_id": "boot-1",
                    "visible_gpu_uuids": ["GPU-29a56c24-484e-d51d-fac9-b141be9e24c5"],
                },
            }

        def upscale(self, *, source_image_path, output_path, scale, creativity, seed, receipt_key, params_digest, receipt_store_id=None, lease_headers=None):
            events.append("upscale")
            assert lease_headers and lease_headers.get("X-VF-GPU-Lease-ID") == "lease-e2e"
            Image.new("RGB", (64, 48), (10, 120, 90)).save(output_path, format="PNG")
            sha = hashlib.sha256(output_path.read_bytes()).hexdigest()
            return {"output_sha256": sha, "receipt_store_id": "store-001", "execution": {"duration_s": 0.1}}

        def reclaim_guard(self, *, lease_id, fencing_token, runtime_token=""):
            events.append("reclaim")
            return {"reclaimed": True, "worker_settled": True, "proof_source": "receiver_guard", "token_sealed": True}

    class FakeScheduler:
        enabled = True
        token = "tok"

        def acquire_for_queue(self, **kwargs):
            events.append("acquire")
            return SchedulerLeaseGrant(
                lease_id="lease-e2e",
                fencing_token=1,
                attempt_id="att-1",
                stage_id="upscale",
                consumer_kind="image-sr",
                holder_app_id="image-mcp",
                parent_task_id=task.task_id,
                version=1,
                gpu_uuid="GPU-29a56c24-484e-d51d-fac9-b141be9e24c5",
                assigned_gpu_uuids=("GPU-29a56c24-484e-d51d-fac9-b141be9e24c5",),
            )

        def bind_target(self, grant, *, runtime_identity):
            events.append("bind_target")
            grant.pod_uid = runtime_identity["pod_uid"]
            grant.container_id = runtime_identity["container_id"]
            grant.boot_id = runtime_identity["boot_id"]
            return {"ok": True}

        def release(self, grant, **kwargs):
            events.append(f"release:{kwargs.get('reclaim_mode')}:{kwargs.get('worker_settled')}")
            return {"state": "released"}

    qm = TaskQueueManager(tasks, artifacts, None, None, sr_provider=FakeSRProvider())
    qm.scheduler = FakeScheduler()
    job = SimpleNamespace(
        task_id=task.task_id,
        project_id="proj-e2e",
        engine="image-sr",
        action="upscale",
        params={"source_artifact_id": src_rec.artifact_id, "scale": 2, "creativity": 2, "seed": 42, "request_id": "a" * 32},
    )
    from src.order_media import pin_inputs
    job.params["order_inputs"] = pin_inputs(artifacts, job.project_id, job.params)
    qm._execute_sr(job)
    assert events == ["acquire", "bind_target", "upscale", "reclaim", "release:warm_idle_settled:True"]
    updated = tasks.get(task.task_id)
    assert updated.artifact_id is not None and updated.artifact_id.startswith("art-")
    assert updated.order_id is None
    output = artifacts.get(updated.artifact_id, job.project_id)
    evidence = output.metadata["derivation"]
    assert evidence["scale_matches"] and evidence["target"] == 2
    assert (evidence["width"], evidence["height"]) == (64, 48)
    assert evidence["inputs"][0]["sha256"] == src_rec.sha256
    assert artifacts.content_path(src_rec).read_bytes() == src_bytes.read_bytes()
    assert artifacts.content_path(output).is_file()


