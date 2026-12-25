import json
import pytest
from concurrent.futures import ThreadPoolExecutor

from src.style_library import StyleError, StyleLibrary

USER = {"organization_id": "org", "user_id": "alice"}
REF = {"source_project_id": "demo", "artifact_id": "vfa1_019ac000-1111-7000-8000-000000000005"}
PROFILE = dict(name="春日", code="729ga9i", kind="profile", tags=["Green", "green"])


@pytest.fixture
def call(tmp_path):
    def call(action, actor=USER, allow=True, **args):
        library = StyleLibrary(tmp_path / "styles.db", b"test")
        return library.call(action, actor, args, lambda p, a: allow)
    return call


def test_restart_and_retry(call):
    request = dict(operation_id="create", item=PROFILE)
    first = call("create", **request)
    assert first["created"]
    assert call("create", **request) == first
    assert not call("create", operation_id="dup", item=dict(PROFILE, name="other"))["created"]
    with pytest.raises(StyleError, match="operation_conflict"):
        call("create", operation_id="create", item=dict(PROFILE, name="other"))
    items = call("list", tag="GREEN")["items"]
    assert len(items) == 1 and items[0]["tags"] == ["Green"] and items[0]["name"] == "春日"


def test_conflict(call):
    key = call("create", operation_id="first", item=PROFILE)["id"]
    def update(k):
        try:
            return call("update", id=key, operation_id=k, expected_version=1, patch={"name": k})
        except StyleError as error:
            return error.body
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(update, ["a", "b"]))
    assert sum(x.get("version") == 2 for x in results) == 1
    assert sum(x.get("current_version") == 2 for x in results) == 1
    assert update(call("get", id=key)["name"])["version"] == 2
    assert call("update", id=key, operation_id="noop", expected_version=2, patch={})["version"] == 2
    for patch in ({"owner": "eve"}, {"kind": "sref"}, {"code": "new"}, {"name": "x"*81}):
        with pytest.raises(StyleError, match="validation_error"):
            call("update", id=key, operation_id="bad", expected_version=2, patch=patch)


def test_scope_and_cursor(call):
    for i in range(4):
        call("create", operation_id=str(i), item=dict(kind="sref", code=str(i), name=str(i)))
    page = call("list", limit=2)
    cursor = page["next_cursor"]
    second = call("list", limit=2, cursor=cursor)
    assert len({x["id"] for x in page["items"] + second["items"]}) == 4
    for actor in (dict(USER, user_id="bob"), dict(USER, organization_id="other")):
        assert not call("list", actor)["items"]
        with pytest.raises(StyleError, match="not_found"):
            call("get", actor, id=page["items"][0]["id"])
        with pytest.raises(StyleError, match="validation_error"):
            call("list", actor, cursor=cursor, limit=2)
    for params in (dict(cursor=cursor, q="changed"), dict(cursor="!"), dict(user_id="alice")):
        with pytest.raises(StyleError, match="validation_error"):
            call("list", **params)
    with pytest.raises(StyleError, match="unauthorized"):
        call("list", {})


def test_resource_and_snapshot(call):
    combo = dict(model="midjourney-v9", images=[REF], styles=[dict(REF, weight=30)], iw=0)
    entry = dict(kind="combo", name="test", combo=combo, cover_source_project_id="demo",
                 cover_artifact_id=REF["artifact_id"])
    with pytest.raises(StyleError, match="invalid_reference"):
        call("create", operation_id="a", item=entry, allow=False)
    key = call("create", operation_id="a", item=entry)["id"]
    original = call("get", id=key)
    hidden = call("get", id=key, allow=False)
    assert hidden["cover_unavailable"] and REF["artifact_id"] not in json.dumps(hidden)
    call("update", id=key, operation_id="b", expected_version=1, patch={"combo":dict(combo, iw=2)})
    assert original["combo"]["iw"] == 0 and call("get", id=key)["combo"]["iw"] == 2
    for bad in (dict(combo, images=[REF,REF]), dict(combo, model="midjourney-niji-8", iw=2.75)):
        with pytest.raises(StyleError, match="validation_error"):
            call("create", operation_id="bad", item=dict(entry, combo=bad))

