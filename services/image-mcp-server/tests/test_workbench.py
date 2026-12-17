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
        with pytest.raises(ValueError, match="unsupported_parameter"):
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
