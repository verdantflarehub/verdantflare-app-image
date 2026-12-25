"""Private Midjourney styles. All calls take a verified caller outside the payload."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

from .media_input import FIXED

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator


class StyleError(Exception):
    def __init__(self, code, status=400, **details):
        super().__init__(code)
        self.status = status
        self.body = {"code": code, "error": code, **details}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)


Name = Annotated[str, Field(min_length=1, max_length=80)]
Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")]
Artifact = Annotated[str, Field(pattern=FIXED)]
ProfileCode = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")]
SrefCode = Annotated[str, Field(pattern=r"^[0-9]{1,32}$")]
Tag = Annotated[str, Field(min_length=1, max_length=32)]


class Ref(Strict):
    source_project_id: Key
    artifact_id: Artifact


class Weighted(Ref):
    weight: int = Field(50, ge=1, le=100)


class Combo(Strict):
    model: Literal["midjourney-v9", "midjourney-v8.2", "midjourney-niji-8"]
    images: list[Ref] = Field(default_factory=list, max_length=4)
    styles: list[Weighted] = Field(default_factory=list, max_length=4)
    iw: float | None = Field(None, ge=0, le=3)
    sw: int = Field(100, ge=0, le=1000)
    profile: ProfileCode | None = None
    sref: SrefCode | None = None
    ar: str = Field("1:1", pattern=r"^[1-9][0-9]{0,3}:[1-9][0-9]{0,3}$")
    speed: Literal["fast", "relax", "turbo"] = "fast"
    raw: bool = False
    thinking: bool = False
    hd: bool = False
    negative_prompt: str = Field("", max_length=2000)
    stylize: int = Field(100, ge=0, le=1000)
    weird: int = Field(0, ge=0, le=3000)
    seed: int | None = Field(None, ge=0, le=4294967295)
    chaos: int = Field(0, ge=0, le=100)

    @model_validator(mode="after")
    def check(self):
        for refs in (self.images, self.styles):
            if len({r.artifact_id for r in refs}) != len(refs):
                raise ValueError("duplicate")
        if self.thinking and self.model != "midjourney-v9":
            raise ValueError("thinking")
        if self.iw is not None and (not self.images or self.model == "midjourney-niji-8" and self.iw > 2):
            raise ValueError("iw")
        return self


class Entry(Strict):
    name: Name
    notes: str = Field("", max_length=1000)
    tags: list[Tag] = Field(default_factory=list, max_length=20)
    starred: bool = False
    cover_source_project_id: Key | None = None
    cover_artifact_id: Artifact | None = None

    @field_validator("tags")
    @classmethod
    def unique(cls, value):
        tags = {}
        for tag in value:
            tags.setdefault(tag.casefold(), tag)
        return list(tags.values())

    @model_validator(mode="after")
    def cover(self):
        if bool(self.cover_source_project_id) != bool(self.cover_artifact_id):
            raise ValueError("cover")
        return self


class Profile(Entry):
    kind: Literal["profile"]
    code: ProfileCode


class Sref(Entry):
    kind: Literal["sref"]
    code: SrefCode


class Image(Entry, Ref):
    kind: Literal["image"]


class Recipe(Entry):
    kind: Literal["combo"]
    combo: Combo


Item = Annotated[Profile | Sref | Image | Recipe, Field(discriminator="kind")]
ITEM = TypeAdapter(Item)


class Create(Strict):
    operation_id: Key
    item: Item


class Get(Strict):
    id: Key


class Update(Get):
    operation_id: Key
    expected_version: int = Field(ge=1)
    patch: dict


class Search(Strict):
    kind: Literal["profile", "sref", "image", "combo"] | None = None
    q: str = Field("", max_length=128)
    tag: Tag | None = None
    starred: bool | None = None
    limit: int = Field(20, ge=1, le=100)
    cursor: str | None = Field(None, max_length=1024)


OPERATIONS = {"create": Create, "update": Update, "get": Get, "list": Search}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def references(item):
    if item.get("cover_artifact_id"):
        yield item, "cover_"
    if item["kind"] == "image":
        yield item, ""
    if item["kind"] == "combo":
        for group in ("images", "styles"):
            for ref in item["combo"][group]:
                yield ref, ""


class StyleLibrary:
    def __init__(self, path: Path, secret: bytes):
        self.path = path
        self.secret = secret

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not version:
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE IF NOT EXISTS style_entries(
                        org TEXT, owner TEXT, id TEXT, version INTEGER, updated INTEGER,
                        kind TEXT, code TEXT, content TEXT, PRIMARY KEY(org,owner,id));
                    CREATE UNIQUE INDEX IF NOT EXISTS style_code ON style_entries(org,owner,kind,code)
                        WHERE code IS NOT NULL;
                    CREATE INDEX IF NOT EXISTS style_order ON style_entries(org,owner,updated DESC,id DESC);
                    CREATE TABLE IF NOT EXISTS style_operations(
                        org TEXT, owner TEXT, op TEXT, digest TEXT, result TEXT, PRIMARY KEY(org,owner,op));
                    PRAGMA user_version=1;
                    COMMIT;
                """)
            elif version != 1:
                raise StyleError("unsupported_schema", 503)
            return db
        except Exception:
            db.close()
            raise

    def call(self, action, caller, payload, accessible):
        if not isinstance(caller, dict):
            raise StyleError("unauthorized", 401)
        scope = (caller.get("organization_id"), caller.get("user_id"))
        if not all(isinstance(v, str) and v.strip() for v in scope):
            raise StyleError("unauthorized", 401)
        if action not in OPERATIONS:
            raise StyleError("not_found", 404)
        try:
            req = OPERATIONS[action].model_validate(payload)
            with closing(self._open()) as db:
                if action == "list":
                    return self._list(db, scope, req, accessible)
                if action == "get":
                    return self._public(self._find(db, scope, req.id), accessible)
                return self._write(db, scope, req, accessible)
        except (ValidationError, ValueError, TypeError, OverflowError):
            raise StyleError("validation_error") from None
        except sqlite3.OperationalError:
            raise StyleError("busy", 503) from None

    @staticmethod
    def _find(db, scope, entry_id):
        row = db.execute("SELECT * FROM style_entries WHERE org=? AND owner=? AND id=?",
                         (*scope, entry_id)).fetchone()
        if row is None:
            raise StyleError("not_found", 404)
        return row

    @staticmethod
    def _public(row, accessible):
        item = json.loads(row["content"])
        for ref, prefix in references(item):
            if not accessible(ref[prefix + "source_project_id"], ref[prefix + "artifact_id"]):
                del ref[prefix + "source_project_id"], ref[prefix + "artifact_id"]
                ref[prefix + "unavailable"] = True
        return dict(item, id=row["id"], version=row["version"], updated_at_us=row["updated"])

    def _write(self, db, scope, req, accessible):
        digest = fingerprint(req.model_dump())
        op = (*scope, req.operation_id)
        with db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT digest,result FROM style_operations WHERE org=? AND owner=? AND op=?", op).fetchone()
            if prior:
                if prior["digest"] != digest:
                    raise StyleError("operation_conflict", 409)
                return json.loads(prior["result"])
            if isinstance(req, Update):
                row = self._find(db, scope, req.id)
                if row["version"] != req.expected_version:
                    raise StyleError("version_conflict", 409, current_version=row["version"])
                old = json.loads(row["content"])
                allowed = set(Entry.model_fields)
                if row["kind"] == "combo":
                    allowed.add("combo")
                if req.patch.keys() - allowed:
                    raise StyleError("validation_error")
                item = ITEM.validate_python({**old, **req.patch}).model_dump()
            else:
                item = req.item.model_dump()
            for ref, prefix in references(item):
                if not accessible(ref[prefix + "source_project_id"], ref[prefix + "artifact_id"]):
                    raise StyleError("invalid_reference", 422)
            now = time.time_ns() // 1000
            if isinstance(req, Update):
                changed = sorted(k for k in req.patch if old[k] != item[k])
                if changed:
                    db.execute("""UPDATE style_entries SET version=version+1,updated=?,content=?
                                  WHERE org=? AND owner=? AND id=? AND version=?""",
                               (now, canonical(item), *scope, req.id, req.expected_version))
                result = dict(id=req.id, version=req.expected_version + bool(changed), changed_fields=changed)
            else:
                key = (*scope, item["kind"], item.get("code"))
                found = db.execute("SELECT id,version FROM style_entries WHERE org=? AND owner=? AND kind=? AND code=?", key).fetchone()
                if found:
                    result = dict(id=found["id"], version=found["version"], created=False)
                else:
                    entry_id = "st_" + uuid.uuid4().hex
                    db.execute("INSERT INTO style_entries VALUES(?,?,?,?,?,?,?,?)",
                               (*scope, entry_id, 1, now, item["kind"], item.get("code"), canonical(item)))
                    result = dict(id=entry_id, version=1, created=True)
            db.execute("INSERT INTO style_operations VALUES(?,?,?,?,?)", (*op, digest, canonical(result)))
            return result

    def _list(self, db, scope, req, accessible):
        filters = fingerprint([scope, req.model_dump(exclude={"cursor"})])
        query = "SELECT * FROM style_entries WHERE org=? AND owner=?"
        args = list(scope)
        if req.cursor:
            raw = base64.b64decode(req.cursor, altchars=b"-_", validate=True)
            message, signature = raw[:-32], raw[-32:]
            if not self.secret or not hmac.compare_digest(hmac.digest(self.secret, message, "sha256"), signature):
                raise StyleError("validation_error")
            match, expiry, updated, last_id = json.loads(message)
            if match != filters or expiry <= time.time():
                raise StyleError("validation_error")
            query += " AND (updated,id)<(?,?)"
            args.extend((updated, last_id))
        if req.kind:
            query += " AND kind=?"
            args.append(req.kind)
        page = []
        cursor = None
        for row in db.execute(query + " ORDER BY updated DESC,id DESC", args):
            item = json.loads(row["content"])
            tags = {t.casefold() for t in item["tags"]}
            if req.tag and req.tag.casefold() not in tags:
                continue
            if req.starred is not None and req.starred != item["starred"]:
                continue
            if req.q and req.q != row["code"] and not any(req.q.casefold() in v.casefold() for v in [item["name"], *tags]):
                continue
            if len(page) == req.limit:
                if not self.secret:
                    raise StyleError("cursor_key_missing", 503)
                last = page[-1]
                message = canonical([filters, int(time.time()) + 900, last["updated"], last["id"]]).encode()
                cursor = base64.urlsafe_b64encode(message + hmac.digest(self.secret, message, "sha256")).decode()
                break
            page.append(row)
        return {"items": [self._public(row, accessible) for row in page], "next_cursor": cursor}

