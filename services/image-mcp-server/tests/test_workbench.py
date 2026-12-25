"""Local normalization only. No provider calls."""
import pytest
from src.providers.midjourney import normalize
from src.providers.apimart import normalize_apimart_params


@pytest.mark.parametrize("channel", ["midjourney", "apimart"])
@pytest.mark.parametrize("intent", ["text", "reference", "edit"])
@pytest.mark.parametrize("version", ["v9", "v8.2", "niji-8"])
def test_workbench(channel, intent, version):
    selected = "midjourney-" + version
    action = "edit" if intent == "edit" else "generate"
    executed = "midjourney-v8.2" if version == "v9" and action == "edit" else selected
    params = dict(action=action, prompt="cloud", model=executed, sw=100, sref="1234")
    if intent == "reference":
        params["reference_artifact_ids"] = ["art-0123456789abcdef"]
    if intent == "edit":
        params["source_artifact_id"] = "art-0123456789abcdef"
    validate = normalize if channel == "midjourney" else normalize_apimart_params
    result = validate(params)
    assert result["model"] == executed and result["sw"] == 100 and "iw" not in result
    assert result["action"] == action
    if channel == "midjourney":
        code = {"midjourney-v8.2":"v8_2","midjourney-v9":"v9","midjourney-niji-8":"niji_8"}[executed]
        assert result["capability_id"] == f"mj.{code}.{action}"
        if executed == "midjourney-v9" and intent == "reference":
            assert validate(dict(params, iw=0))["iw"] == 0
        else:
            with pytest.raises(ValueError, match="midjourney iw requires"):
                validate(dict(params, iw=0))
    if executed != "midjourney-v9":
        with pytest.raises(ValueError):
            validate(dict(params, thinking=True))
    if action == "edit":
        with pytest.raises(ValueError):
            validate(dict(params, model="midjourney-v9"))
    for extra in ({"style_weights":[50]}, {"styles":[{}]}, {"prompt":"cloud --iw 1"},
                  {"prompt":"cloud --v 9"}, {"prompt":"cloud --niji 8"}):
        with pytest.raises(ValueError):
            validate({**params, **extra})


@pytest.mark.parametrize("normalize_request", [normalize, normalize_apimart_params])
def test_weighted_styles(normalize_request):
    refs = [dict(artifact_id="art-" + c * 16, weight=w) for c,w in [("a",30),("b",50)]]
    p = dict(model="midjourney-v9", action="generate", prompt="cloud", thinking=True,
             style_references=refs, sw=100, chaos=20, personalize="729ga9i")
    v = normalize_request(p)
    assert v["style_references"] == refs and v["sw"] == 100 and v["thinking"]
    assert not v.get("reference_artifact_ids") and v["action"] == "generate"
    for bad in [refs * 3, refs[:1]*2, [dict(refs[0], artifact_id="https://example.com")],
                [dict(refs[0], weight=True)], [dict(refs[0], weight=101)], [dict(refs[0], weight=0)]]:
        with pytest.raises(ValueError):
            normalize_request(dict(p, style_references=bad))
