"""Personal Muse is catalog-only. Never infer a different execution channel."""
import re


def selected(channel, model):
    if isinstance(channel, str) and channel.strip().lower() == "muse":
        return True
    if not isinstance(model, str):
        return False
    name = model.strip().lower()
    return bool(re.fullmatch(r"muse(?:[-_ .:]+(?:image|video)(?:[-_ .:]+[a-z0-9]+)*)?", name))


def unavailable():
    return {"error": {"code": "channel_unavailable", "channel": "muse",
                      "reason_code": "website_only", "retryable": False}}


def quote(result):
    """No pricing authority yet. Never imply free or query another adapter."""
    result["basis"]["engine"] = "muse"
    result.update(status="unknown", reason="estimate_unavailable", points=None,
                  items=[{"source": "muse", "amount": None, "unit": None}])
    return result


def submit_intent(orders, *, task, key, account, model, operation, parameters):
    """Private host adapter only. No public MCP tool admits live Muse jobs."""
    if orders.media != "image" or operation not in ("generate", "edit"):
        raise ValueError("wrong_domain")
    if not isinstance(parameters, dict) or parameters.get("engine") != "muse":
        raise ValueError("wrong_channel")
    if (not isinstance(model, str) or model != parameters.get("model")
            or not re.fullmatch(r"muse-image(?:-[a-z0-9]+)*", model)):
        raise ValueError("wrong_model")
    if parameters.keys() & {"budget", "points", "budget_limit", "approval", "approved", "approval_id"}:
        raise ValueError("unsupported_parameter")
    return orders.submit(task=task, key=key, account=account, model=model,
                         operation=operation, parameters=parameters)
