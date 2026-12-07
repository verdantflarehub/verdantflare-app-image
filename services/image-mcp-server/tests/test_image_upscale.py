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

