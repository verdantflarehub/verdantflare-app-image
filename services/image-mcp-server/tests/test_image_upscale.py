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
