"""Shared service boundary for the internal web proxy and MCP tools."""
import asyncio
import httpx
from .budget import obsolete
from .media_input import TOOLS, bind_inputs, public_schema, public_result
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import UnexpectedToolError
import json
import os
import re
import uuid

from mcp import types
from starlette.responses import JSONResponse

from .artifacts import ArtifactError, ArtifactNotFound
from .channel_authority import CALLER, authorize
from .style_library import OPERATIONS, StyleError, StyleLibrary
from .tasks import TaskAdmissionClosed, TaskNotFound


def enabled(key):
    return os.getenv("IMAGE_STYLES_" + key, "").lower() in ("1", "true")


class StyleAPI:
    def __init__(self, tasks, artifacts, client):
        self.tasks, self.artifacts, self.client = tasks, artifacts, client
        self.library = StyleLibrary(tasks.db_path.with_name("styles.db"),
                                    os.getenv("IMAGE_STYLES_CURSOR_SECRET", "").encode())
        self.ui = enabled("UI")
        self.mcp = enabled("MCP")
        self.write = enabled("WRITE")

    def execute(self, action, payload):
        caller = CALLER.get()
        if not caller or not all(str(caller.get(k) or "").strip() for k in ("user_id", "organization_id")):
            raise StyleError("unauthorized", 401)
        projects = {}
        writing = action in ("create", "update")

        def accessible(project, artifact):
            if project not in projects:
                try:
                    authorize(self.client, project, caller, require_write=False)
                    projects[project] = True
                except ValueError as exc:
                    if writing and str(exc) != "project_access_denied":
                        raise StyleError("authorization_unavailable", 503) from None
                    projects[project] = False
            if not projects[project]:
                return False
            try:
                from .imports import ImportStore

                def recheck():
                    if authorize(self.client, project, caller, require_write=False) != caller:
                        raise ValueError("project_access_denied")

                ImportStore(self.artifacts).bind_station(self.client, caller, recheck, project, None, None, artifact)
                return True
            except (ArtifactError, ArtifactNotFound, ValueError, OSError, httpx.HTTPError):
                return False

        activity = None
        try:
            if writing:
                if not self.write:
                    raise StyleError("style_library_write_disabled", 503)
                activity = self.tasks.begin_activity("batch")
            return self.library.call(action, caller, payload, accessible)
        except TaskAdmissionClosed:
            raise StyleError("style_library_write_disabled", 503) from None
        finally:
            if activity:
                self.tasks.finish_activity(activity)

    async def http(self, request):
        if not self.ui:
            return JSONResponse({"code": "not_found"}, 404)
        if not CALLER.get() or "token" in request.query_params:
            return JSONResponse({"code": "unauthorized"}, 401)
        try:
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > 65536:
                    raise StyleError("validation_error", 413)
            try:
                body = json.loads(raw)
            except ValueError:
                raise StyleError("validation_error") from None
            data = await asyncio.to_thread(self.execute, request.path_params["action"], body)
            return JSONResponse(data)
        except StyleError as exc:
            return JSONResponse(exc.body, exc.status)

    def register(self, mcp, schemas):
        if not self.mcp:
            return
        descriptions = {
            "list": "Search your private styles by name, code, kind, tag or star.",
            "get": "Read a private style by id, including its current version.",
            "create": "Save a private profile, sref, image or combo. Does not generate images.",
            "update": "Patch a private style at expected_version with a unique operation_id.",
        }

        mcp.styles = self
        for action, model in OPERATIONS.items():
            schema = {"name": "image.style_" + action, "description": descriptions[action],
                      "inputSchema": model.model_json_schema()}
            schemas.append(schema)
            mcp.style_tools[schema["name"]] = types.Tool.model_validate(schema)


class ImageServer(MCPServer):
    """Pass original style arguments to the same strict validator used by HTTP."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.style_tools = {}

    async def list_tools(self):
        tools = await super().list_tools()
        return [*(t.model_copy(update={"input_schema": public_schema(t.name, t.input_schema)}) for t in tools),
                *self.style_tools.values()]

    async def call_tool(self, name, arguments, context=None):
        if isinstance(arguments, dict) and (error := obsolete(arguments)):
            data = {"error": error}
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                        structured_content=data, is_error=True)
        if name.startswith("image.") and name not in self.style_tools:
            schema = next((t.input_schema for t in await self.list_tools() if t.name == name), None)
            if schema and (not isinstance(arguments, dict) or arguments.keys() - schema["properties"].keys()):
                data = {"error": {"code": "invalid_arguments", "retryable": False}}
                return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                            structured_content=data, is_error=True)
        if name in TOOLS:
            from . import muse
            if isinstance(arguments, dict) and muse.selected(arguments.get("engine"), arguments.get("model")):
                host = getattr(self, "muse_host", None)
                if (host is not None and name in {"image.create", "image.generate", "image.edit"}
                        and (name == "image.edit") == ("source_artifact_id" in arguments)):
                    import sqlite3
                    from . import server
                    from .tasks import TaskConflict
                    try:
                        data = await asyncio.to_thread(
                            host.create, "image", dict(arguments), server.tasks,
                            lambda project: server.authorize(server.authority_client, project, require_write=True))
                        return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                                    structured_content=data, is_error=False)
                    except (ValueError, RuntimeError, OSError, sqlite3.Error, TaskConflict, TaskNotFound, httpx.HTTPError):
                        data = {"error": {"code": "muse_submission_unconfirmed", "retryable": False}}
                else:
                    data = muse.unavailable()
                return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                            structured_content=data, is_error=True)
            try:
                from .tryon_inputs import is_edit
                if is_edit(name, arguments):
                    # Preserve the fixed IDs. Admission checks the full recorded
                    # edit instead of importing these into the project library.
                    arguments = bind_inputs(arguments, lambda project, ids: {key: key for key in ids})
                else:
                    arguments = await asyncio.to_thread(bind_inputs, arguments, self.resolve_inputs)
            except (ValueError, ArtifactError, ArtifactNotFound, OSError, httpx.HTTPError):
                data = {"error": {"code": "invalid_or_unavailable_media", "retryable": False}}
                return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                            structured_content=data, is_error=True)
        if name == "artifact.import" or (name.startswith("image.import_") and name != "image.import_delete") or (
                name == "image.import" and (not isinstance(arguments, dict)
                or set(arguments) != {"project_id", "artifact_id", "purpose"}
                or not all(isinstance(value, str) for value in arguments.values()))):
            data = {"error": {"code": "fixed_artifact_id_required", "retryable": False}}
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                        structured_content=data, is_error=True)
        if name not in self.style_tools:
            try:
                reply = await super().call_tool(name, arguments, context)
            except UnexpectedToolError as exc:
                cause = exc.__cause__
                if (name not in {"image.status", "image.wait", "image.result"}
                        or not isinstance(cause, TaskNotFound)
                        or str(cause) in {"turn_unavailable", "output_not_found"}):
                    raise
                # Hidden and missing submissions must be indistinguishable.
                data = {"error": {
                    "code": "submission_not_found", "retryable": False,
                    "message": "未查到可见任务。请核对原项目、账号和任务号，或用原项目和幂等键查询 image.status。仍无记录时请凭回执联系管理员核查渠道，不要重复下单。",
                }}
                return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
                                            structured_content=data, is_error=True)
            if name in {"image.budget", "image.capabilities", "image.import", "image.import_delete", "image.archive_for_video"}:
                return reply
            raw = reply.structured_content or {}
            data = public_result(raw)
            # Only the caller recovering its own submission may see this key.
            # Keep it out of task reads, lists, nested results and errors.
            if name == "image.status" and not reply.is_error and isinstance(arguments, dict):
                key = raw.get("idempotency_key")
                if (data.get("task_id") and data.get("project_id") == arguments.get("project_id")
                        and isinstance(key, str) and key == arguments.get("idempotency_key")
                        and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", key)
                        and not key.lower().startswith(("art-", "art_", "data:", "file:"))):
                    data["idempotency_key"] = key
            if name == "image.result" and data.get("status") == "completed":
                slots = data.get("outputs") or []
                missing = (raw.get("artifact_id") and not data.get("artifact_id")
                           or any(not item.get("artifact_id") for item in slots)
                           or len(slots) != len(raw.get("outputs") or []))
                if missing:
                    data = {k: data[k] for k in ("task_id", "order_id", "project_id") if k in data}
                    data.update(status="collection_failed", code="original_receipt_required", can_recover=True)
                    return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                                structured_content=data, is_error=True)
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))],
                                        structured_content=data, is_error=reply.is_error)
        try:
            data = await asyncio.to_thread(self.styles.execute, name.removeprefix("image.style_"), arguments)
            error = False
        except StyleError as exc:
            request_id = context.request_id if context is not None else uuid.uuid4().hex
            data, error = {**exc.body, "request_id": request_id}, True
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
            structured_content=data, is_error=error)
