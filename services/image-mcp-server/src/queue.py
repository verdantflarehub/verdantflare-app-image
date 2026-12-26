from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sqlite3
import time
import hashlib
import json
import threading
import base64
import uuid
from contextvars import copy_context
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine

import httpx

from .artifacts import ArtifactError, ArtifactNotFound, ArtifactStore
from .gpu_lease import GpuCoordinator, K8sApi, LeaseBusy, SchedulerError, SchedulerLeaseClient
from .providers.codex import CodexProvider, DEFAULT_IMAGE_MODEL
from .providers.gemini import (
    ADVERTISED_GEMINI_MODELS,
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_CATALOG,
    GeminiProvider,
)
from .providers.moss import DEFAULT_MOSS_MODEL, MossProvider
from .providers.comfyui import ComfyUICancelResult, ComfyUIProviderError, ComfyUIWorkflowProvider
from .tasks import TaskRecord, TaskStore
from .providers.grok import GrokImageProvider, GrokError
from .providers.channel import ChannelEmptyResult, ChannelUnavailable as ChannelTransportUnavailable, ImageChannel
from .providers.google_channel import ChannelUnavailable


@dataclass
class TaskJob:
    task_id: str
    project_id: str
    engine: str
    action: str  # "generate", "edit", "inpaint"
    params: dict[str, Any]


def _image_storage_type(data: bytes) -> tuple[str, str]:
    """Return an extension and media type matching the returned image bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if data.startswith(b"RIFF") and b"WEBP" in data[:12]:
        return ".webp", "image/webp"
    # Keep test/fallback provider bytes usable while preserving the historical
    # PNG contract for providers that return an undecorated payload.
    return ".png", "image/png"


class _DynamicConcurrencyGate:
    """Thread-safe & async-aware dynamic concurrency gate (1..20, default 4) synced from ChatGPT channel."""

    def __init__(self, initial_limit: int = 4) -> None:
        self._cond = threading.Condition()
        self._limit = max(1, min(20, int(initial_limit)))
        self._active = 0
        self._async_active = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_cond: asyncio.Condition | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._cond:
            if self._loop is not loop:
                self._loop = loop
                self._async_cond = asyncio.Condition()

    @property
    def limit(self) -> int:
        with self._cond:
            return self._limit

    def _notify_async_on_loop(self) -> None:
        cond = self._async_cond
        if cond is None:
            return
        async def _wake() -> None:
            async with cond:
                cond.notify_all()
        try:
            asyncio.get_running_loop().create_task(_wake())
        except RuntimeError:
            pass

    def update_limit(self, new_limit: Any) -> None:
        if isinstance(new_limit, bool) or not isinstance(new_limit, int):
            return
        clamped = max(1, min(20, new_limit))
        loop_to_notify: asyncio.AbstractEventLoop | None = None
        with self._cond:
            if clamped != self._limit:
                self._limit = clamped
                self._cond.notify_all()
                loop_to_notify = self._loop
        if loop_to_notify is not None:
            try:
                loop_to_notify.call_soon_threadsafe(self._notify_async_on_loop)
            except RuntimeError:
                pass

    @contextmanager
    def hold(self):
        with self._cond:
            while self._active >= self._limit:
                self._cond.wait()
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    @asynccontextmanager
    async def hold_async(self):
        loop = asyncio.get_running_loop()
        self.bind_loop(loop)
        cond = self._async_cond
        assert cond is not None
        async with cond:
            while self._async_active >= self.limit:
                await cond.wait()
            self._async_active += 1
        try:
            yield
        finally:
            async with cond:
                self._async_active -= 1
                cond.notify_all()


from .providers import google_flow, midjourney
from .providers.apimart import (
    APIMART_ASPECT_RATIOS,
    APIMART_MODEL_CATALOG,
    DEFAULT_APIMART_MODEL,
    SUPPORTED_APIMART_MODELS,
    normalize_apimart_params,
)
from .providers.sr import ImageSRProvider, internal_params_digest, project_receipt_key


class TaskQueueManager:
    def __init__(
        self,
        tasks: TaskStore,
        artifacts: ArtifactStore,
        codex_provider: CodexProvider,
        gemini_provider: GeminiProvider,
        google_channel=None,
        google_authorize=None,
        grok_channel=None,
        chatgpt_channel=None,
        apimart_channel=None,
        channel_directory=None,
        moss_provider: MossProvider | None = None,
        moss_gpu: GpuCoordinator | None = None,
        scheduler: SchedulerLeaseClient | None = None,
        comfyui_provider: ComfyUIWorkflowProvider | None = None,
        flow_channel=None,
        midjourney_channel=None,
        sr_provider: ImageSRProvider | None = None,
    ) -> None:
        self.tasks = tasks
        self.artifacts = artifacts
        self.codex_provider = codex_provider
        self.gemini_provider = gemini_provider
        self.midjourney_channel = midjourney_channel
        midjourney_limit = max(1, int(os.getenv("MIDJOURNEY_IMAGE_MAX_CONCURRENCY", "4")))
        self._midjourney_limit = midjourney_limit
        self.midjourney_sem = asyncio.Semaphore(midjourney_limit)
        self.flow_channel = flow_channel
        flow_limit = max(1, int(os.getenv("GOOGLE_FLOW_IMAGE_MAX_CONCURRENCY", "2")))
        self.flow_sem = asyncio.Semaphore(flow_limit)
        self.google_channel = google_channel
        self.chatgpt_channel = chatgpt_channel
        self.grok_channel = grok_channel
        self.apimart_channel = apimart_channel
        apimart_limit = max(1, int(os.getenv("APIMART_IMAGE_MAX_CONCURRENCY", "4")))
        self.apimart_gate = _DynamicConcurrencyGate(apimart_limit)
        self.apimart_sem = asyncio.Semaphore(apimart_limit)
        self._inflight_wake_event: asyncio.Event | None = None
        self._inflight_wake_loop: asyncio.AbstractEventLoop | None = None
        self.google_authorize = google_authorize
        self.channel_directory = channel_directory
        self.google_lock = threading.Lock()
        self.chatgpt_gate = _DynamicConcurrencyGate(4)
        self._task_locks_guard = threading.Lock()
        self._task_locks: dict[str, threading.Lock] = {}
        self.grok_provider = GrokImageProvider()
        grok_limit = max(1, int(os.getenv("XAI_IMAGE_MAX_CONCURRENCY", "1")))
        self.grok_sem = asyncio.Semaphore(grok_limit)
        self.grok_lock = threading.Lock()
        self.moss_provider = moss_provider or MossProvider()
        self.moss_gpu = moss_gpu or GpuCoordinator.from_environment()
        self.scheduler = scheduler or SchedulerLeaseClient.from_environment()
        if getattr(self.tasks, "db_path", None):
            from pathlib import Path
            self.scheduler.configure_journal(Path(self.tasks.db_path).parent / "gpu_pending_releases.json")
        moss_limit = max(1, int(os.getenv("MOSS_IMAGE_MAX_CONCURRENCY", "1")))
        self.moss_sem = asyncio.Semaphore(moss_limit)
        self.comfyui_provider = comfyui_provider or ComfyUIWorkflowProvider()
        comfyui_limit = max(1, int(os.getenv("COMFYUI_IMAGE_MAX_CONCURRENCY", "4")))
        self.comfyui_sem = asyncio.Semaphore(comfyui_limit)
        self.sr_provider = sr_provider or ImageSRProvider()
        sr_limit = 1
        self.sr_sem = asyncio.Semaphore(sr_limit)

        codex_limit = max(1, min(20, int(os.environ.get("CODEX_MAX_CONCURRENCY", "20"))))
        gemini_limit = max(1, int(os.environ.get("GEMINI_MAX_CONCURRENCY", "5")))
        worker_count = max(1, int(os.environ.get("IMAGE_QUEUE_WORKERS", "20")))

        self.codex_sem = asyncio.Semaphore(codex_limit)
        self.gemini_sem = asyncio.Semaphore(gemini_limit)
        self.worker_count = worker_count
        self._channel_worker_counts: dict[str, int] = {
            "codex": codex_limit,
            "gemini": gemini_limit,
            "apimart": apimart_limit,
            "midjourney": midjourney_limit,
            "grok": grok_limit,
            "google-flow": flow_limit,
            "moss-image": moss_limit,
            "comfyui": comfyui_limit,
            "image-sr": sr_limit,
        }
        min_exec_threads = sum(self._channel_worker_counts.values()) + 4
        exec_threads = max(32, min_exec_threads, int(os.environ.get("IMAGE_EXEC_THREADS", "32")))
        self._exec_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=exec_threads,
            thread_name_prefix="img-exec",
        )
        self._stale_reconcile_seconds = max(
            60.0, float(os.environ.get("IMAGE_STALE_RECONCILE_SECONDS", "1800"))
        )
        self._low_freq_reconcile_seconds = max(
            5.0, min(60.0, float(os.environ.get("IMAGE_LOW_FREQ_RECONCILE_SECONDS", "60")))
        )
        self._last_low_freq_reconcile_at: float = 0.0

        self._queue: asyncio.Queue[TaskJob] = asyncio.Queue()
        self._channel_queues: dict[str, asyncio.Queue[TaskJob]] = {
            eng: asyncio.Queue() for eng in self._channel_worker_counts
        }
        self._worker_tasks: list[asyncio.Task] = []
        self._running = False
        self._caps_lock = threading.Lock()
        self._caps_cache: dict[str, Any] | None = None
        self._caps_until: float = 0.0
        self._caps_scope = None
        self._caps_refreshing: bool = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        loop = asyncio.get_running_loop()
        self.chatgpt_gate.bind_loop(loop)
        self.apimart_gate.bind_loop(loop)
        self._inflight_wake_loop = loop
        self._inflight_wake_event = asyncio.Event()
        if hasattr(self.tasks, "subscribe_any"):
            self.tasks.subscribe_any(loop, self._inflight_wake_event)

        # 1. 恢复异常退出的运行中任务
        recovered = self.tasks.recover_hanging_tasks()
        self.recover_grok()
        self.recover_comfyui()
        if recovered > 0:
            print(f"⚠️ [TaskQueue] 保留 {recovered} 个原调用结果未知的任务；未重新提交")

        # 2. 按渠道启动独立 Worker 协程池，杜绝跨渠道队头阻塞
        for eng, count in self._channel_worker_counts.items():
            q = self._channel_queues[eng]
            for i in range(count):
                task = asyncio.create_task(self._worker_loop(i, engine=eng, queue=q))
                self._worker_tasks.append(task)
        if self.flow_channel:
            self._worker_tasks.append(asyncio.create_task(self._collect_flow()))
        self._worker_tasks.append(asyncio.create_task(self._collect_channels()))
        if not os.getenv("IMAGEMOSS_OPERATOR_MCP_URL", "").strip():
            self._worker_tasks.append(asyncio.create_task(self._idle_moss()))

        # 3. 恢复历史未消费的 queued 任务
        pending = self.tasks.get_queued_tasks()
        for rec in pending:
            action = rec.request_params.get("action", "generate")
            await self.enqueue(rec.task_id, rec.project_id, rec.engine, action, rec.request_params)

        print(f"[TaskQueue] 队列调度器启动完毕 (Per-Channel Workers: {sum(self._channel_worker_counts.values())})")

    async def stop(self) -> None:
        self._running = False
        if self._inflight_wake_event is not None:
            if hasattr(self.tasks, "unsubscribe_any"):
                self.tasks.unsubscribe_any(self._inflight_wake_event)
            self._inflight_wake_event.set()
            self._inflight_wake_event = None
            self._inflight_wake_loop = None
        for task in self._worker_tasks:
            task.cancel()
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._worker_tasks.clear()
        print("[TaskQueue] 队列调度器已停止")

    async def enqueue(
        self,
        task_id: str,
        project_id: str,
        engine: str,
        action: str,
        params: dict[str, Any],
    ) -> None:
        job = TaskJob(
            task_id=task_id,
            project_id=project_id,
            engine=engine,
            action=action,
            params=params,
        )
        eng = engine.lower()
        if self._worker_tasks:
            target_queue = self._channel_queues.get(eng, self._queue)
        else:
            target_queue = self._queue
        await target_queue.put(job)

    def _endpoint_digest(self, engine):
        adapter = {"codex": self.chatgpt_channel, "gemini": self.google_channel,
                   "grok": self.grok_channel, "apimart": self.apimart_channel,
                   "midjourney": self.midjourney_channel, "google-flow": self.flow_channel}.get(engine)
        endpoint = getattr(adapter, "endpoint", None)
        if isinstance(endpoint, str) and endpoint:
            return hashlib.sha256(endpoint.rstrip("/").encode()).hexdigest()
        return None

    def _check_binding(self, record):
        saved = record.request_params.get("order_endpoint")
        if saved and saved != self._endpoint_digest(record.engine):
            raise ChannelUnavailable("channel_binding_changed")

    def prepare(self, engine, project_id, params, *, tryon_key=None):
        if "tryon_key" in params or "tryon_engine" in params:
            raise ValueError("reserved_channel_parameter")
        normalized = self._prepare_request(engine, project_id, params)
        if not normalized.get("channel_runtime") and not normalized.get("channel_authority"):
            if not self.google_authorize:
                raise ValueError("project_authorization_not_configured")
            actor = self.google_authorize(project_id, None)
            if engine == "comfyui":
                saved = normalized["comfyui_authority"]
                if any(saved.get(k) != actor[k] for k in ("organization_id", "user_id")):
                    raise ValueError("project_access_denied")
            normalized["channel_authority"] = actor
        if normalized.get("channel_runtime") or engine in {"image-sr", "codex", "gemini", "grok", "moss-image", "comfyui"}:
            from .order_media import pin_inputs
            if tryon_key is not None:
                from . import tryon_inputs
                if engine not in ("gemini", "codex") or normalized.get("model") != params.get("model"):
                    raise ValueError("tryon_input_unavailable")
                normalized.update(tryon_key=tryon_key, tryon_engine=engine)
                pinned = tryon_inputs.transfer(project_id, normalized, "prepare")
            else:
                pinned = pin_inputs(self.artifacts, project_id, normalized)
            if pinned:
                normalized["order_inputs"] = pinned
            if params.get("upscale") and normalized.get("upscale"):
                normalized["order_upscale_target"] = params["upscale"]
        if normalized.get("channel_runtime") and (digest := self._endpoint_digest(engine)):
            normalized["order_endpoint"] = digest
        return normalized

    def _prepare_request(self, engine, project_id, params):
        from .budget import obsolete
        if obsolete(params):
            raise ValueError("unsupported_parameter")
        if engine not in {"codex", "gemini", "grok", "apimart", "moss-image", "comfyui", "google-flow", "image-sr", "midjourney"}:
            raise ValueError("unsupported_engine")
        params = dict(params)
        # Internal route/authority cannot be supplied in generation parameters.
        for internal in ('order_inputs', 'order_set', 'order_endpoint', 'channel_runtime', 'channel_authority', 'comfyui_authority', 'comfyui_workflow'):
            if internal in params:
                raise ValueError('reserved_channel_parameter')
        if engine == "midjourney":
            if self.midjourney_channel is None or self.google_authorize is None:
                raise ValueError("channel_not_configured")
            actor = self.google_authorize(project_id, None)
            normalized = midjourney.normalize(params)
            normalized.update(selected_model=normalized["model"], executed_model=normalized["model"])
            self.midjourney_channel.check(project_id, actor, normalized)
            if normalized["action"] == "inpaint":
                normalized["selection_hashes"] = midjourney.selection_hashes(self.artifacts, project_id, normalized)
            if self.channel_directory is not None:
                origin = self.channel_directory.resolve("midjourney", normalized["capability_id"], allow_unverified=normalized.get("validation_run", False))
                if origin != self.midjourney_channel.endpoint:
                    raise ValueError("channel_disabled")
            return dict(normalized, channel_authority=actor, channel_runtime=midjourney.RUNTIME)
        if engine == "google-flow":
            if self.flow_channel is None or self.google_authorize is None:
                raise ValueError("channel_not_configured")
            actor = self.google_authorize(project_id, None)
            normalized = google_flow.normalize(params)
            self._check_channel_discovery(engine, "image", self.flow_channel)
            self.flow_channel.check(project_id, actor, normalized)
            return dict(normalized, channel_authority=actor, channel_runtime=google_flow.RUNTIME)
        if engine == 'image-sr':
            return self.sr_provider.normalize(params)
        if engine == 'moss-image':
            normalized = self.moss_provider.normalize(params)
            if normalized.get("moss_mode") == "edit":
                if self.google_authorize is None:
                    raise ValueError("project_authorization_not_configured")
                authority = self.google_authorize(project_id, None)
                for rid in [normalized["source_artifact_id"], *normalized["reference_artifact_ids"]]:
                    record = self.artifacts.get(rid, project_id)
                    from PIL import Image, ImageOps
                    with Image.open(self.artifacts.content_path(record)) as image:
                        image = ImageOps.exif_transpose(image)
                        image.load()
                        if ("A" in image.getbands() or "transparency" in image.info) and image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                            raise ValueError("INVALID_REFERENCE_IMAGE: composite transparent images before editing")
                        if rid == normalized["source_artifact_id"] and not any(
                            params.get(key) for key in ("width", "height", "size", "aspect_ratio", "resolution")
                        ):
                            params.update(width=image.width, height=image.height)
                normalized = self.moss_provider.normalize(params)
                normalized["channel_authority"] = authority
            elif (os.getenv("IMAGEMOSS_OPERATOR_MCP_URL", "").strip()
                  or os.getenv("IMAGE_ARTIFACT_SERVICE_URL") or os.getenv("IMAGE_ARTIFACT_SERVICE_TOKEN")
                  or os.getenv("IMAGE_PROJECT_SERVICE_URL")):
                if self.google_authorize is None:
                    raise ValueError("project_authorization_not_configured")
                normalized["channel_authority"] = self.google_authorize(project_id, None)
            return normalized
        if engine == 'comfyui':
            return self.comfyui_provider.normalize(
                params,
                project_id,
                self.artifacts,
                authorize_fn=self.google_authorize,
            )
        if engine == 'grok':
            params = self.grok_provider.normalize(params, project_id, self.artifacts, channel=self.grok_channel is not None)
        if engine == 'apimart':
            params = normalize_apimart_params(params)
            params.update(selected_model=params["model"], executed_model=params["model"])
        if engine == 'gemini':
            if params.get('action') == 'inpaint' or params.get('mask_artifact_id') is not None or params.get('mask') is not None:
                raise ValueError('unsupported_parameter')
            if params.get('model') not in (None, '', *ADVERTISED_GEMINI_MODELS):
                raise ValueError('capability_not_supported')
            params['model'] = DEFAULT_GEMINI_MODEL
        channel = {'gemini': self.google_channel, 'grok': self.grok_channel, 'codex': self.chatgpt_channel, 'apimart': self.apimart_channel}.get(engine)
        if self.channel_directory is not None and channel is None:
            raise ValueError('channel_not_configured')
        if channel is not None:
            has_refs = bool(
                params.get('source_artifact_id')
                or params.get('reference_artifact_ids')
                or params.get('reference_images')
                or params.get('mask_artifact_id')
            )
            discovery_action = 'edit' if (engine == 'codex' and has_refs) else params.get('action')
            self._check_channel_discovery(engine, discovery_action, channel)
            if self.google_authorize is None:
                raise ValueError('project_authorization_not_configured')
            import uuid
            if params.get('channel_account_id') is not None:
                params['channel_account_id'] = str(uuid.UUID(params['channel_account_id']))
            params['channel_authority'] = self.google_authorize(project_id, None)
            params['channel_runtime'] = {'gemini': 'google-channel-v1', 'grok': 'grok-channel-v1', 'codex': 'chatgpt-channel-v1', 'apimart': 'apimart-channel-v1'}[engine]
        elif params.get('channel_account_id') is not None:
            raise ValueError('channel_parameters_not_supported')
        if engine in ("grok", "apimart"):
            return params
        params["quality"] = params.get("quality") or ("high" if params["action"] == "generate" else "auto")
        return params

    def _check_channel_discovery(self, engine, action, channel):
        if self.channel_directory is not None:
            name = {'gemini': 'google', 'codex': 'chatgpt', 'grok': 'grok', 'google-flow': 'google-flow', 'apimart': 'apimart'}[engine]
            capability = 'image.generate' if action == 'generate' else 'image.edit'
            origin = self.channel_directory.resolve(name, "image" if engine == "google-flow" else capability)
            if not origin or origin != channel.endpoint:
                raise ValueError('channel_discovery_unavailable')
            return
        if isinstance(channel, ImageChannel) and type(channel.client) is httpx.Client:
            try:
                caps = channel.capabilities()
            except (ChannelTransportUnavailable, ChannelUnavailable):
                raise ValueError('channel_unavailable') from None
            cap_list = caps.get('capabilities') if isinstance(caps, dict) else None
            if isinstance(cap_list, list):
                want_cap = 'image.generate' if action == 'generate' else 'image.edit'
                matched = [c for c in cap_list if isinstance(c, dict) and c.get('capability_id') in (want_cap, 'image')]
                if matched and not any(c.get('execution_state') in ('enabled', 'adapter_connected_unverified') for c in matched):
                    raise ValueError('channel_unavailable')

    def _order_capabilities(self, item):
        """Only expose implemented actions on the selected, enabled adapter."""
        engine = item.get("engine")
        name, adapter = {
            "codex": ("chatgpt", self.chatgpt_channel),
            "gemini": ("google", self.google_channel),
            "grok": ("grok", self.grok_channel),
            "apimart": ("apimart", self.apimart_channel),
            "google-flow": ("google-flow", self.flow_channel),
            "midjourney": ("midjourney", self.midjourney_channel),
        }.get(engine, (None, None))
        if adapter is None or self.google_authorize is None or not item.get("enabled"):
            return {}
        actions = ["generate", "edit"]
        if engine == "codex":
            actions.extend(["inpaint", "create_set"])
        if engine == "midjourney" and any(
            m.get("reference_selection") == "enabled" for m in item.get("model_catalog", [])
        ):
            actions.append("inpaint")
        operations = {}
        for action in actions:
            operation = "generate" if action in {"generate", "create_set"} else "edit"
            if engine == "midjourney":
                if not any(action in model["operations"] or "image." + action in model["operations"]
                           for model in item["model_catalog"]):
                    continue
            elif self.channel_directory is not None:
                capability = "image" if engine == "google-flow" else "image." + operation
                if self.channel_directory.resolve(name, capability) != adapter.endpoint:
                    continue
            operations[action] = dict(track_original_request=True, cancel_before_submit=True,
                                      cancel=False, recover_per_output=action == "create_set", read_original=True)
        return operations

    def _build_capabilities(self, *, probe_remote: bool = True):
        grok = self.grok_provider.capability()
        if self.grok_channel is not None:
            grok.update(enabled=True, configured=True, adapter_version='grok-channel-v1')
        engines = [
            {
                "engine": "codex",
                "channel_name": "ChatGPT",
                "model": DEFAULT_IMAGE_MODEL,
                "modes": ["generate"], "aspect_ratios": list(APIMART_ASPECT_RATIOS),
                "max_reference_images": 1,
                "supported_models": ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare"],
                "enabled": True,
            },
            {
                "engine": "gemini",
                "channel_name": "Google",
                "model": DEFAULT_GEMINI_MODEL,
                "modes": ["generate"], "aspect_ratios": ["16:9", "9:16", "1:1", "3:4", "4:3"],
                "max_reference_images": 1,
                "enabled": True,
                "supported_models": list(ADVERTISED_GEMINI_MODELS),
                "model_catalog": [dict(item) for item in GEMINI_MODEL_CATALOG],
            },
            grok,
            {
                "engine": "apimart",
                "channel": "apimart",
                "channel_name": "APIMart",
                "model": DEFAULT_APIMART_MODEL,
                "enabled": self.apimart_channel is not None,
                "configured": self.apimart_channel is not None,
                "modes": ["generate", "edit"],
                "aspect_ratios": list(APIMART_ASPECT_RATIOS),
                "max_reference_images": 4,
                "inpaint": False,
                "supported_models": [],
                "model_catalog": [],
            }]

        remote_google = None
        remote_apimart = None
        comfyui_cap = None
        if probe_remote:
            from concurrent.futures import ThreadPoolExecutor
            need_google = self.google_channel is not None and callable(getattr(self.google_channel, 'capabilities', None))
            need_apimart = self.apimart_channel is not None and callable(getattr(self.apimart_channel, 'capabilities', None))
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_google = pool.submit(self.google_channel.capabilities) if need_google else None
                fut_apimart = pool.submit(self.apimart_channel.capabilities) if need_apimart else None
                fut_comfy = pool.submit(copy_context().run, self.comfyui_provider.capability)
                if fut_google is not None:
                    try:
                        remote_google = fut_google.result()
                    except Exception:
                        remote_google = None
                if fut_apimart is not None:
                    try:
                        remote_apimart = fut_apimart.result()
                    except Exception:
                        remote_apimart = None
                try:
                    comfyui_cap = fut_comfy.result()
                except Exception:
                    comfyui_cap = None
        if comfyui_cap is None:
            configured = self.comfyui_provider.is_configured() if hasattr(self.comfyui_provider, "is_configured") else False
            comfyui_cap = {
                "engine": "comfyui",
                "channel": "local",
                "channel_name": "本地",
                "source_badge": "本地",
                "model": "",
                "enabled": False,
                "configured": configured,
                "supported_models": [],
                "model_catalog": [],
                "models": [],
                "published_workflows": [],
            }

        for engine in engines:
            name, channel = {
                'codex': ('chatgpt', self.chatgpt_channel),
                'gemini': ('google', self.google_channel),
                'grok': ('grok', self.grok_channel),
                'apimart': ('apimart', self.apimart_channel),
            }[engine['engine']]
            if self.channel_directory is not None and channel is None:
                engine['enabled'] = False
            if channel is not None:
                engine.update(channel=name, adapter_version=name + '-channel-v1',
                    accepts_reference_artifacts=engine['engine'] != 'grok',
                    account_selection='explicit_or_configured_default',
                    project_write_authorization_required=True)
                if engine['engine'] == 'gemini' and remote_google is not None:
                    try:
                        remote = remote_google
                        if (isinstance(remote, dict)
                                and remote.get('schema_version') == 1
                                and remote.get('channel_id') == 'google'
                                and isinstance(remote.get('capabilities'), list)):
                            base_map = {item['model_id']: dict(item) for item in GEMINI_MODEL_CATALOG}
                            merged_by_model: dict[str, dict[str, Any]] = {}
                            seen_models = []
                            for cap in remote['capabilities']:
                                if not isinstance(cap, dict) or cap.get('type') != 'image':
                                    continue
                                mid = cap.get('model_id')
                                if mid not in ADVERTISED_GEMINI_MODELS:
                                    continue
                                if mid not in merged_by_model:
                                    seen_models.append(mid)
                                    base_entry = dict(base_map[mid])
                                    base_entry['operations'] = []
                                    merged_by_model[mid] = base_entry
                                entry = merged_by_model[mid]
                                op = cap.get('operation')
                                if isinstance(op, str) and op and op not in entry['operations']:
                                    entry['operations'].append(op)
                                for opt_key in ('card_group', 'official_title', 'model_logo', 'model_logo_mime', 'pricing_line', 'release_meta', 'output_summary', 'execution_state'):
                                    if cap.get(opt_key) is not None:
                                        entry[opt_key] = cap[opt_key]
                                cap_input = cap.get('input_summary')
                                if isinstance(cap_input, str) and len(cap_input) > len(str(entry.get('input_summary') or '')):
                                    entry['input_summary'] = cap_input
                            if merged_by_model:
                                engine['model_catalog'] = [merged_by_model[m] for m in seen_models]
                                engine['supported_models'] = seen_models
                    except Exception:
                        pass
                if engine['engine'] == 'apimart' and remote_apimart is not None:
                    try:
                        remote = remote_apimart
                        if (isinstance(remote, dict)
                                and remote.get('schema_version') == 1
                                and remote.get('channel_id') == 'apimart'
                                and isinstance(remote.get('capabilities'), list)):
                            if isinstance(remote.get('channel_name'), str) and remote['channel_name'].strip():
                                engine['channel_name'] = remote['channel_name'].strip()
                            if isinstance(remote.get('version'), str) and remote['version'].strip():
                                engine['channel_version'] = 'v' + remote['version'].strip().lstrip('v')
                            merged_by_model: dict[str, dict[str, Any]] = {}
                            seen_models = []
                            for cap in remote['capabilities']:
                                if not isinstance(cap, dict) or cap.get('type') != 'image':
                                    continue
                                mid = cap.get('model_id')
                                if not isinstance(mid, str) or not mid:
                                    continue
                                if mid not in merged_by_model:
                                    seen_models.append(mid)
                                    merged_by_model[mid] = {
                                        'model_id': mid,
                                        'display_name': cap.get('display_name') or cap.get('card_title') or mid,
                                        'card_title': cap.get('card_title') or cap.get('display_name') or mid,
                                        'card_group': cap.get('card_group') or mid,
                                        'mark': 'MJ' if 'midjourney' in mid and 'niji' not in mid else 'NJ' if 'niji' in mid else mid[:3].upper(),
                                        'biz': '图像生成',
                                        'operations': [],
                                        'execution_state': cap.get('execution_state') or 'enabled',
                                        'input_summary': '最多 4张参考图 · 支持 --ar / --stylize / --hd / --thinking',
                                    }
                                op = cap.get('operation')
                                if isinstance(op, str) and op and op not in merged_by_model[mid]['operations']:
                                    merged_by_model[mid]['operations'].append(op)
                            if merged_by_model:
                                engine['model_catalog'] = [merged_by_model[m] for m in seen_models]
                                engine['supported_models'] = seen_models
                    except Exception:
                        pass
                if self.channel_directory is not None:
                    engine['enabled'] = self.channel_directory.resolve(name, 'image.generate') == channel.endpoint
        engines.append(dict(engine="google-flow", channel="google-flow", channel_name="Google Flow",
                            model=google_flow.DEFAULT_FLOW_MODEL, supported_models=list(google_flow.MODELS),
                            model_catalog=[dict(model_id=google_flow.DEFAULT_FLOW_MODEL, display_name="Nano Banana 3")],
                            modes=["generate"], aspect_ratios=["16:9", "9:16", "1:1"],
                            max_reference_images=1, accepts_reference_artifacts=True, adapter_version=google_flow.RUNTIME,
                            enabled=bool(self.flow_channel and (self.channel_directory is None or
                                self.channel_directory.resolve("google-flow", "image") == self.flow_channel.endpoint)),
                            budget_currency="credits", project_write_authorization_required=True))
        mj_catalog = []
        if self.midjourney_channel is not None:
            checked = False
            if probe_remote:
                try:
                    self.midjourney_channel.capabilities()
                    checked = True
                except Exception:
                    pass
            remote = self.midjourney_channel.catalog or {}
            # Older Midjourney catalogs only provide IDs. Fall back to APIMart titles.
            for label in APIMART_MODEL_CATALOG:
                mid = label["model_id"]
                caps = [c for c in remote.get("capabilities", []) if c.get("model_id") == mid]
                enabled = [c for c in caps if c.get("execution_state") == "enabled" and
                           (self.channel_directory is None or self.channel_directory.resolve("midjourney", c["capability_id"]) == self.midjourney_channel.endpoint)]
                generate_id = midjourney.CAPABILITY_PREFIX_BY_MODEL[mid] + "generate"
                generate = [c for c in enabled if c["capability_id"] == generate_id]
                title = next((name.strip() for cap in caps
                              for name in (cap.get("display_name"), cap.get("card_title"))
                              if isinstance(name, str) and name.strip() and name.strip() != mid),
                             label["display_name"])
                entry = dict(model_id=mid, display_name=title,
                    card_title=title, card_group=mid,
                    operations=[c.get("operation") or c["capability_id"].rsplit(".", 1)[-1] for c in enabled],
                    execution_state="enabled" if enabled else "adapter_connected_unverified",
                    readiness="not_checked" if not checked else "unavailable")
                if checked and mid == "midjourney-v8.2":
                    select_id = "mj.v8_2.inpaint"
                    cfg, digest = midjourney.validation_config()
                    if any(c["capability_id"] == select_id and c.get("operation") == "image.inpaint" for c in enabled):
                        entry["reference_selection"] = "enabled"
                    elif (digest and self.midjourney_channel.first_validation_status == "matched"
                          and select_id in cfg["capabilities"]
                          and (self.channel_directory is None or self.channel_directory.resolve(
                              "midjourney", select_id, allow_unverified=True) == self.midjourney_channel.endpoint)
                          and any(c.get("capability_id") == select_id and c.get("operation") == "image.inpaint"
                                  and c.get("execution_state") == "adapter_connected_unverified" for c in caps)):
                        entry["reference_selection"] = "validation_only"
                if checked and len(generate) == 1:
                    if mid == "midjourney-v9":
                        entry["iw"] = midjourney.image_weight_schema(generate[0]) or {"supported": False}
                    # Only native MJ, not the similarly named APIMart route.
                    entry.update(modes=["generate"], readiness="ready", native_candidates=4,
                                 speeds=["relax"],
                                 aspect_ratios=list(APIMART_ASPECT_RATIOS))
                mj_catalog.append(entry)
        engines.append(dict(engine="midjourney", channel="midjourney", channel_name="Midjourney",
                            model=midjourney.DEFAULT_MIDJOURNEY_MODEL, supported_models=list(SUPPORTED_APIMART_MODELS),
                            model_catalog=mj_catalog, adapter_version=midjourney.RUNTIME,
                            enabled=any(c["execution_state"] == "enabled" for c in mj_catalog),
                            configured=self.midjourney_channel is not None,
                            project_write_authorization_required=True))
        moss_cap = dict(self.moss_provider.capability())
        sr_cap = dict(self.sr_provider.capability())
        upscale_cap = dict(self.sr_provider.upscale_capability(probe_remote=probe_remote))

        operators_summary = self._build_operators_projection(probe_remote=probe_remote)
        by_app = {item["app_id"]: item for item in operators_summary}
        if by_app.get("image-moss", {}).get("configured"):
            moss_cap.update(
                operator_app_id="image-moss",
                canonical_tool="imagemoss.generate",
                forwarding_mode="operator_mcp",
                enabled=bool(by_app["image-moss"]["enabled"]),
                readiness=by_app["image-moss"]["readiness"],
            )
        if by_app.get("image-sr", {}).get("configured"):
            sr_cap.update(
                operator_app_id="image-sr",
                canonical_tool="imagesr.upscale",
                forwarding_mode="operator_mcp",
                enabled=bool(by_app["image-sr"]["enabled"]),
            )
            upscale_cap.update(
                operator_app_id="image-sr",
                canonical_tool="imagesr.upscale",
                deprecated_alias="image.upscale",
                enabled=bool(by_app["image-sr"]["enabled"]),
            )

        engines.append(moss_cap)
        engines.append(sr_cap)
        engines.append(comfyui_cap)
        for item in engines:
            item["order_capabilities"] = self._order_capabilities(item)
        return {
            "default_engine": "codex",
            "engines": engines,
            "upscale": upscale_cap,
            "faceswap": {
                "operator_app_id": "image-face-fusion",
                "canonical_tool": "facefusion.swap",
                "deprecated_alias": "image.faceswap",
                "configured": bool(by_app.get("image-face-fusion", {}).get("configured")),
                "enabled": bool(by_app.get("image-face-fusion", {}).get("enabled", True)),
            },
            "operators": operators_summary,
            "content_rating": {
                "supported": True,
                "tool": "image.rate_content",
                "rubric_version": "rubric v1.0",
                "add_only": True,
            },
        }

    def _build_operators_projection(self, *, probe_remote: bool = False) -> list[dict[str, Any]]:
        specs = [
            {
                "app_id": "image-sr",
                "display_name": "Kandinsky ImageSR 2.0",
                "canonical_tool": "imagesr.upscale",
                "deprecated_aliases": ["image.upscale"],
                "mcp_url": os.environ.get("IMAGESR_OPERATOR_MCP_URL", "").strip(),
            },
            {
                "app_id": "image-moss",
                "display_name": "MOSS Image",
                "canonical_tool": "imagemoss.generate",
                "deprecated_aliases": ["image.create(model=moss-image)", "image.generate(engine=moss-image)"],
                "mcp_url": os.environ.get("IMAGEMOSS_OPERATOR_MCP_URL", "").strip(),
            },
            {
                "app_id": "image-face-fusion",
                "display_name": "FaceFusion 3.9.0",
                "canonical_tool": "facefusion.swap",
                "deprecated_aliases": ["image.faceswap"],
                "mcp_url": os.environ.get("FACEFUSION_OPERATOR_MCP_URL", "").strip(),
            },
        ]
        raw_override = os.environ.get("IMAGE_OPERATORS_JSON", "").strip()
        overrides: dict[str, dict[str, Any]] = {}
        if raw_override:
            try:
                parsed = json.loads(raw_override)
                if isinstance(parsed, list):
                    for entry in parsed:
                        if isinstance(entry, dict) and isinstance(entry.get("app_id"), str):
                            overrides[entry["app_id"]] = entry
            except Exception:
                pass
        out: list[dict[str, Any]] = []
        for item in specs:
            app_id = item["app_id"]
            ov = overrides.get(app_id, {})
            mcp_url = str(ov.get("mcp_url") or item["mcp_url"] or "").strip()
            configured = bool(mcp_url) or bool(ov.get("configured"))
            enabled = bool(ov["enabled"]) if "enabled" in ov else configured
            readiness = "not_checked"
            if probe_remote and mcp_url and ("enabled" not in ov or (app_id == "image-moss" and enabled)):
                health_url = mcp_url[:-4] + "/healthz" if mcp_url.endswith("/mcp") else mcp_url.rstrip("/") + "/healthz"
                try:
                    with httpx.Client(timeout=1.5) as client:
                        r = client.get(health_url)
                        enabled = r.status_code == 200
                        readiness = "ready" if enabled else "unavailable"
                except Exception:
                    enabled = configured
                    readiness = "unavailable"
            out.append({
                "app_id": app_id,
                "display_name": ov.get("display_name") or item["display_name"],
                "canonical_tool": ov.get("canonical_tool") or item["canonical_tool"],
                "deprecated_aliases": list(item["deprecated_aliases"]),
                "configured": configured,
                "enabled": enabled,
                "readiness": readiness,
            })
        return out

    def _refresh_capabilities_bg(self, scope) -> None:
        try:
            fresh = self._build_capabilities(probe_remote=True)
            with self._caps_lock:
                self._caps_cache = fresh
                self._caps_scope = scope
                self._caps_until = time.monotonic() + 30.0
        except Exception:
            with self._caps_lock:
                if self._caps_scope == scope:
                    self._caps_until = time.monotonic() + 10.0
        finally:
            with self._caps_lock:
                self._caps_refreshing = False

    def capabilities(self, *, allow_stale: bool = False):
        from .channel_authority import CALLER
        caller = CALLER.get() or {}
        scope = (caller.get("organization_id"), caller.get("user_id"), os.getenv("STATION_ORGANIZATION_ID"))
        if allow_stale:
            now = time.monotonic()
            should_refresh = False
            with self._caps_lock:
                cached = self._caps_cache if self._caps_scope == scope else None
                if cached is not None and now < self._caps_until:
                    return cached
                if not self._caps_refreshing:
                    self._caps_refreshing = True
                    should_refresh = True
            if should_refresh:
                threading.Thread(
                    target=copy_context().run, args=(self._refresh_capabilities_bg, scope),
                    name="image-capabilities-refresh",
                    daemon=True,
                ).start()
            if cached is not None:
                return cached
            return self._build_capabilities(probe_remote=False)

        fresh = self._build_capabilities(probe_remote=True)
        with self._caps_lock:
            self._caps_cache = fresh
            self._caps_scope = scope
            self._caps_until = time.monotonic() + 30.0
        return fresh

    def _get_semaphore(self, engine: str) -> asyncio.Semaphore:
        eng = engine.lower()
        if eng == "midjourney":
            return self.midjourney_sem
        if eng == "google-flow":
            return self.flow_sem
        if eng == "grok":
            return self.grok_sem
        if eng == "apimart":
            return self.apimart_sem
        if eng == "moss-image":
            return self.moss_sem
        if eng == "comfyui":
            return self.comfyui_sem
        if eng == "image-sr":
            return self.sr_sem
        if eng not in {"codex", "gemini"}:
            raise ValueError("unsupported_engine")
        return self.gemini_sem if eng == "gemini" else self.codex_sem

    def _async_inflight_limit(self, engine: str) -> int | None:
        eng = engine.lower()
        if eng == "midjourney":
            return self._midjourney_limit
        if eng == "apimart":
            return self.apimart_gate.limit
        return None

    def _wake_inflight_waiters(self) -> None:
        ev = self._inflight_wake_event
        lp = self._inflight_wake_loop
        if ev is not None and lp is not None:
            try:
                lp.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    async def _worker_loop(
        self,
        worker_id: int,
        *,
        engine: str | None = None,
        queue: asyncio.Queue[TaskJob] | None = None,
    ) -> None:
        active_queue = queue if queue is not None else self._queue
        while self._running:
            try:
                job = await active_queue.get()
            except asyncio.CancelledError:
                break

            loop = asyncio.get_running_loop()
            inflight_engine = job.engine.lower()
            preclaimed_activity: str | None = None
            if self._async_inflight_limit(inflight_engine) is not None and hasattr(self.tasks, "try_claim_task"):
                skip_job = False
                while self._running:
                    max_inflight = self._async_inflight_limit(inflight_engine)
                    wake = self._inflight_wake_event
                    if wake is not None:
                        wake.clear()
                    candidate_activity = uuid.uuid4().hex
                    outcome = await loop.run_in_executor(
                        self._exec_pool,
                        lambda act=candidate_activity, lim=max_inflight: self.tasks.try_claim_task(
                            job.task_id, activity_id=act, engine=inflight_engine, max_inflight=lim
                        ),
                    )
                    if outcome == "claimed":
                        preclaimed_activity = candidate_activity
                        break
                    if outcome == "skipped":
                        skip_job = True
                        break
                    # capacity_full: keep task queued until an inflight job finishes or 1s fallback elapses
                    if wake is not None:
                        try:
                            await asyncio.wait_for(wake.wait(), timeout=1.0)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(0.5)
                if skip_job or preclaimed_activity is None:
                    active_queue.task_done()
                    if not self._running:
                        break
                    continue

            sem = self._get_semaphore(job.engine)
            is_chatgpt_channel = job.params.get("channel_runtime") == "chatgpt-channel-v1"
            slot_ctx = self.chatgpt_gate.hold_async() if is_chatgpt_channel else sem
            # 在事件循环侧异步等待目标渠道并发槽位，绝不在执行线程内阻塞
            async with slot_ctx:
                start_time = time.time()
                if preclaimed_activity is not None:
                    activity = preclaimed_activity
                else:
                    activity = uuid.uuid4().hex
                    if not await loop.run_in_executor(
                        self._exec_pool, lambda: self.tasks.claim_task(job.task_id, activity_id=activity)
                    ):
                        active_queue.task_done()
                        continue

                try:
                    if job.params.get('channel_runtime') in {'google-channel-v1', 'grok-channel-v1', 'chatgpt-channel-v1', 'apimart-channel-v1', google_flow.RUNTIME, midjourney.RUNTIME}:
                        await loop.run_in_executor(self._exec_pool, self._execute_channel, job)
                        continue
                    await loop.run_in_executor(self._exec_pool, self._check_archive_authority,
                                               job.project_id, job.params)
                    if job.engine == "grok":
                        await loop.run_in_executor(self._exec_pool, self._execute_grok, job)
                    elif job.engine == "moss-image":
                        await loop.run_in_executor(self._exec_pool, self._execute_moss, job)
                        # The GPU has settled. Only the original archive may be retried.
                        await loop.run_in_executor(self._exec_pool, self._finish_moss_archive, job.task_id)
                        continue
                    elif job.engine == "comfyui":
                        await loop.run_in_executor(self._exec_pool, self._execute_comfyui, job)
                    elif job.engine == "image-sr":
                        await loop.run_in_executor(self._exec_pool, self._execute_sr, job)
                    elif job.action == "generate":
                        await loop.run_in_executor(self._exec_pool, self._execute_generate, job)
                    elif job.action in ("edit", "inpaint"):
                        await loop.run_in_executor(self._exec_pool, self._execute_edit, job)
                    else:
                        raise ValueError(f"未知的任务动作: {job.action}")

                    duration = round(time.time() - start_time, 2)
                    await loop.run_in_executor(self._exec_pool, self._finish_local_archive, job.task_id, duration)
                except asyncio.CancelledError:
                    # Canceling the asyncio waiter does not stop its executor.
                    # Preserve the durable activity until settlement is known.
                    activity = None
                    raise
                except Exception as exc:
                    duration = round(time.time() - start_time, 2)
                    if job.params.get('channel_runtime') in {'google-channel-v1', 'grok-channel-v1', 'chatgpt-channel-v1', 'apimart-channel-v1', google_flow.RUNTIME, midjourney.RUNTIME}:
                        record = await loop.run_in_executor(self._exec_pool, self.tasks.get, job.task_id)
                        # This worker owns the claimed task. The submit fence is
                        # persisted before any POST, so a missing phase proves
                        # this attempt failed before sending. Never apply this
                        # inference to recovered tasks after a process restart.
                        if record.phase is None:
                            await loop.run_in_executor(
                                self._exec_pool,
                                lambda: self.tasks.update_status(
                                    job.task_id, 'failed',
                                    error='channel_preparation_failed', phase='failed',
                                    duration_seconds=duration,
                                ),
                            )
                        elif record.status == 'running':
                            await loop.run_in_executor(
                                self._exec_pool,
                                lambda: self.tasks.update_status(
                                    job.task_id, 'running',
                                    error='channel_recovery_pending',
                                    phase='collecting' if record.phase == 'collecting' else 'submission_unknown',
                                ),
                            )
                        continue
                    if job.engine == "grok":
                        code = exc.code if isinstance(exc, GrokError) else "collection_unavailable"
                        uncertain = not isinstance(exc, GrokError) or exc.uncertain
                        journal = self._grok_journal(job.task_id)
                        phase = "collect_retry" if journal.with_suffix(".json").exists() else "submission_unknown"
                        await loop.run_in_executor(
                            self._exec_pool,
                            lambda: self.tasks.update_status(
                                job.task_id, "running" if uncertain else "failed",
                                error=code, phase=phase if uncertain else "failed",
                            ),
                        )
                        continue
                    if job.engine == "comfyui":
                        code = exc.code if isinstance(exc, ComfyUIProviderError) else "comfyui_execution_failed"
                        uncertain = isinstance(exc, ComfyUIProviderError) and exc.uncertain
                        journal = self._comfyui_journal(job.task_id)
                        cancel_marker = journal.with_suffix(".cancel")
                        cur_rec = await loop.run_in_executor(self._exec_pool, self.tasks.get, job.task_id)
                        cancel_requested = cancel_marker.exists() or cur_rec.error == "cancel_requested" or cur_rec.phase == "canceling"
                        if not uncertain and cancel_requested and code in {"canceled_by_caller", "comfyui_execution_cancelled"}:
                            await loop.run_in_executor(
                                self._exec_pool,
                                lambda: self.tasks.update_status(
                                    job.task_id,
                                    "canceled",
                                    error="canceled_by_caller",
                                    phase="canceled",
                                    duration_seconds=duration,
                                ),
                            )
                            continue
                        if uncertain and cancel_requested:
                            await loop.run_in_executor(
                                self._exec_pool,
                                lambda: self.tasks.update_status(
                                    job.task_id,
                                    "running",
                                    error="cancel_requested",
                                    phase="canceling",
                                    duration_seconds=None,
                                ),
                            )
                            continue
                        phase = "collect_retry" if journal.exists() else "submission_unknown"
                        await loop.run_in_executor(
                            self._exec_pool,
                            lambda: self.tasks.update_status(
                                job.task_id,
                                "running" if uncertain else "failed",
                                error=code,
                                phase=phase if uncertain else "failed",
                                duration_seconds=None if uncertain else duration,
                            ),
                        )
                        continue
                    err_msg = (
                        f"waiting_gpu_lease: {exc.holder}"
                        if isinstance(exc, LeaseBusy) and exc.holder and exc.holder != "waiting_gpu_lease"
                        else str(exc)
                    )
                    print(f"[TaskQueue] 任务失败: {job.task_id} (action: {job.action}, engine: {job.engine}, model: {job.params.get('model')}) 耗时: {duration}s, 错误详情: {err_msg}", flush=True)
                    await loop.run_in_executor(
                        self._exec_pool,
                        lambda: self.tasks.update_status(
                            job.task_id,
                            status="failed",
                            error=err_msg,
                            phase="failed",
                            duration_seconds=duration,
                        ),
                    )
                finally:
                    try:
                        if activity is not None:
                            await loop.run_in_executor(self._exec_pool, self.tasks.finish_task_recovery, activity, job.task_id)
                    finally:
                        active_queue.task_done()

    _CHANNEL_TERMINAL_UNKNOWN_REASONS = frozenset({
        "upstream_timeout",
        "upstream_transport_error",
        "upstream_http_error",
        "invalid_image_response",
        "request_preparation_failed",
        "proxy_unavailable",
    })

    @classmethod
    def _is_channel_terminal_diagnostic(cls, result: dict[str, Any]) -> bool:
        if not isinstance(result, dict):
            return False
        if result.get("state") != "acceptance_unknown" or result.get("accepted") is not None:
            return False
        reason = str(result.get("reason_code") or "").strip()
        return reason in cls._CHANNEL_TERMINAL_UNKNOWN_REASONS

    @staticmethod
    def _format_channel_failure(result: dict[str, Any]) -> str:
        reason = str(result.get('reason_code') or '').strip()
        raw_err = result.get('error')
        detail = ''
        if isinstance(raw_err, dict):
            detail = str(raw_err.get('message') or raw_err.get('detail') or raw_err.get('code') or '').strip()
        elif isinstance(raw_err, str):
            detail = raw_err.strip()
        if reason and detail and detail != reason:
            return f"channel_call_failed: {reason}: {detail}"
        if reason:
            return f"channel_call_failed: {reason}"
        if detail:
            return f"channel_call_failed: {detail}"
        return 'channel_call_failed'

    def _execute_google(self, job, recovery=False):
        return self._execute_channel(job, recovery)

    def _task_lock(self, task_id: str) -> threading.Lock:
        with self._task_locks_guard:
            lock = self._task_locks.get(task_id)
            if lock is None:
                lock = threading.Lock()
                self._task_locks[task_id] = lock
            return lock

    def _execute_channel(self, job, recovery=False):
        record = self.tasks.get(job.task_id)
        self._check_binding(record)
        if record.request_params.get("tryon_key"):
            if record.request_params != job.params or job.engine != job.params["tryon_engine"]:
                raise ValueError("source_integrity_failed")
        elif not recovery and not record.phase and record.request_params.get("order_inputs"):
            from .order_media import pin_inputs
            if pin_inputs(self.artifacts, job.project_id, job.params) != record.request_params["order_inputs"]:
                raise ValueError("source_integrity_failed")
        if job.engine in {"midjourney", "google-flow"}:
            adapter = self.midjourney_channel if job.engine == "midjourney" else self.flow_channel
            try:
                return adapter.execute(self, job, recovery)
            except Exception:
                current = self.tasks.get(job.task_id)
                if current.order_id and current.status == "running" and current.phase == "collecting":
                    self.tasks.update_status(job.task_id, "failed", error="result_collection_failed",
                                             phase="collection_failed", expected_status="running")
                raise
        # Channel concurrency is governed asynchronously on the event loop;
        # execution threads only hold per-task locks to serialize submit/recover.
        runtime = job.params.get('channel_runtime')
        is_chatgpt = runtime == 'chatgpt-channel-v1'
        with self._task_lock(job.task_id):
            record = self.tasks.get(job.task_id)
            if record.status != 'running':
                return
            is_grok = runtime == 'grok-channel-v1'
            channel_name, channel = {
                'google-channel-v1': ('google', self.google_channel),
                'grok-channel-v1': ('grok', self.grok_channel),
                'chatgpt-channel-v1': ('chatgpt', self.chatgpt_channel),
                'apimart-channel-v1': ('apimart', self.apimart_channel),
            }.get(runtime, ('unknown', None))
            if channel is None or self.google_authorize is None:
                raise ChannelUnavailable('channel_not_configured')
            actor = self.google_authorize(job.project_id, job.params.get('channel_authority'))
            if actor.get('organization_id') != job.params.get('channel_authority', {}).get('organization_id'):
                raise ChannelUnavailable('channel_authority_mismatch')
            organization = actor['organization_id']
            if recovery or record.phase is not None:
                result = channel.recover(organization, job.task_id, job.task_id)
            else:
                if runtime == 'google-channel-v1' and (
                    job.action == 'inpaint' or job.params.get('mask_artifact_id') or job.params.get('mask')
                ):
                    raise ValueError('unsupported_parameter')
                if job.params.get("tryon_key"):
                    from . import tryon_inputs
                    if actor != job.params["channel_authority"]:
                        raise ValueError("project_access_denied")
                    originals = tryon_inputs.transfer(job.project_id, job.params, "read")
                    images = [{"mime_type": pin["mime"], "data": base64.b64encode(data).decode()}
                              for pin, data in zip(job.params["order_inputs"], originals, strict=True)]
                else:
                    images = []
                    ids = [job.params.get('source_artifact_id')]
                    ids.extend(job.params.get('reference_artifact_ids') or [])
                    ids.extend(job.params.get('reference_images') or [])
                    for artifact_id in dict.fromkeys(item for item in ids if item):
                        artifact = self.artifacts.get(artifact_id, job.project_id)
                        data = self.artifacts.content_path(artifact).read_bytes()
                        if hashlib.sha256(data).hexdigest() != artifact.sha256:
                            raise ValueError('source_integrity_failed')
                        if is_grok and job.params.get('source_sha256') != artifact.sha256:
                            raise ValueError('source_integrity_failed')
                        images.append({'mime_type': artifact.media_type,
                                       'data': base64.b64encode(data).decode()})
                payload = {'prompt': job.params['prompt'], 'images': images}
                effective_action = 'edit' if (job.action in ('edit', 'inpaint') or images) else job.action
                if runtime == 'google-channel-v1' and job.params.get('aspect_ratio'):
                    payload['aspect_ratio'] = job.params['aspect_ratio']
                if runtime == 'google-channel-v1':
                    payload['resolution'] = (job.params.get('resolution') or '2k').lower()
                if is_grok:
                    effective_action = job.action
                    payload = {key: job.params[key] for key in ('prompt', 'action', 'resolution')}
                    if job.action == 'edit':
                        payload['image'] = images[0]
                    else:
                        payload['aspect_ratio'] = job.params['aspect_ratio']
                if runtime == 'apimart-channel-v1':
                    effective_action = job.action
                    payload = {
                        'prompt': job.params['prompt'],
                        'action': effective_action,
                        'aspect_ratio': job.params.get('aspect_ratio') or '1:1',
                        'speed': job.params.get('speed') or 'fast',
                        'images': images,
                    }
                    for ref in job.params.get('style_references', []):
                        artifact = self.artifacts.get(ref['artifact_id'], job.project_id)
                        data = self.artifacts.content_path(artifact).read_bytes()
                        if hashlib.sha256(data).hexdigest() != artifact.sha256:
                            raise ValueError('source_integrity_failed')
                        payload.setdefault('style_images', []).append({
                            'weight': ref['weight'], 'mime_type': artifact.media_type,
                            'data': base64.b64encode(data).decode()})
                    for key in (
                        'stylize', 'chaos', 'weird', 'seed', 'negative_prompt',
                        'sref', 'sw', 'iw', 'cref', 'cw', 'personalize', 'hd', 'raw', 'thinking',
                        'upscale', 'upscale_index',
                    ):
                        if job.params.get(key) is not None:
                            payload[key] = job.params[key]
                if is_chatgpt:
                    p = job.params
                    res_lower = (p.get('resolution') or '2k').lower()
                    sq_size = '1024x1024' if res_lower == '1k' else '2048x2048'
                    size = {'16:9': '2048x1152', '9:16': '1152x2048', '1:1': sq_size,
                            '4:3': '1792x1344', '3:4': '1344x1792',
                            '3:2': '1536x1024', '2:3': '1024x1536'}.get(p.get('aspect_ratio'), p.get('size') or '2048x1152')
                    effective_action = 'edit' if (job.action in ('edit', 'inpaint') or images or p.get('mask_artifact_id')) else job.action
                    payload = {'prompt': p['prompt'], 'action': effective_action, 'images': images,
                        'size': size, 'prefer_4k': (p.get('resolution') or '2k').lower() == '4k',
                        'quality': p.get('quality') or ('high' if effective_action == 'generate' else 'auto'),
                        'background': p.get('background') or 'auto'}
                    if p.get('instructions') is not None:
                        payload['instructions'] = p['instructions']
                    if p.get('session_id'):
                        payload['session_id'] = p['session_id']
                    if p.get('previous_call_id'):
                        payload['previous_call_id'] = p['previous_call_id']
                    elif p.get('continue_from_task_id'):
                        prev_task = self.tasks.get(p['continue_from_task_id'])
                        if prev_task.project_id != job.project_id:
                            raise ValueError('continue_from_task_project_mismatch')
                        prev_meta = {}
                        if prev_task.artifact_id:
                            prev_art = self.artifacts.get(prev_task.artifact_id, job.project_id)
                            prev_meta = prev_art.metadata or {}
                        prev_call_id = prev_meta.get('channel_call_id')
                        prev_session_id = prev_meta.get('session_id') or (prev_task.request_params or {}).get('session_id')
                        if prev_call_id:
                            payload['previous_call_id'] = prev_call_id
                        if prev_session_id and 'session_id' not in payload:
                            payload['session_id'] = prev_session_id
                    if p.get('session_mode'):
                        payload['session_mode'] = p['session_mode']
                    if p.get('allow_multi_image'):
                        payload['allow_multi_image'] = True
                    if p.get('mask_artifact_id'):
                        mask = self.artifacts.get(p['mask_artifact_id'], job.project_id)
                        data = self.artifacts.content_path(mask).read_bytes()
                        if hashlib.sha256(data).hexdigest() != mask.sha256:
                            raise ValueError('source_integrity_failed')
                        payload['mask'] = {'mime_type': mask.media_type, 'data': base64.b64encode(data).decode()}
                self._check_channel_discovery(job.engine, effective_action, channel)
                if {"budget_limit", "budget_unit", "price_ceiling"} & job.params.keys():
                    raise ValueError("unsupported_parameter")
                if job.params.get("tryon_key"):
                    tryon_inputs.transfer(job.project_id, job.params, "dispatch")
                if not self.tasks.channel_intent(job.task_id):
                    return
                result = channel.submit(organization, job.task_id, job.task_id,
                    job.params.get('model') or (DEFAULT_IMAGE_MODEL if is_chatgpt else DEFAULT_APIMART_MODEL if runtime == 'apimart-channel-v1' else DEFAULT_GEMINI_MODEL),
                    payload,
                    job.params.get('channel_account_id'))
            if result.get("call_id"):
                self.tasks.record_channel_call_meta(job.task_id, self._extract_channel_meta(result["call_id"], result))
            if is_chatgpt and isinstance(result, dict) and 'concurrent_limit' in result:
                self.chatgpt_gate.update_limit(result.get('concurrent_limit'))
            if runtime == 'apimart-channel-v1' and isinstance(result, dict) and 'concurrent_limit' in result:
                self.apimart_gate.update_limit(result.get('concurrent_limit'))
                self._wake_inflight_waiters()
            if (
                result['accepted'] is False
                or result.get('state') in ('failed', 'rejected')
                or self._is_channel_terminal_diagnostic(result)
            ):
                err = self._format_channel_failure(result)
                existing_outputs = self.tasks.list_task_outputs(job.task_id)
                if existing_outputs:
                    self.tasks.fail_partial_persistence(
                        task_id=job.task_id,
                        channel_meta=self._extract_channel_meta(result.get('call_id'), result),
                        detail=err,
                    )
                else:
                    self.tasks.update_status(job.task_id, 'failed',
                        error=err, phase='failed')
            elif result.get('state') == 'completed' and result['accepted'] is True:
                self.tasks.update_status(job.task_id, 'running', phase='collecting')
                self._collect_and_publish_channel_outputs(
                    channel=channel,
                    channel_name=channel_name,
                    organization=organization,
                    project_id=job.project_id,
                    task_id=job.task_id,
                    engine=job.engine,
                    call_id=result['call_id'],
                    submit_result=result,
                )
            else:
                self.tasks.update_status(job.task_id, 'running',
                    error='submission_unknown' if result['accepted'] is None else '',
                    phase='submission_unknown' if result['accepted'] is None else 'channel_running')

    def _is_low_freq_reconcile_task(self, rec: TaskRecord, now_epoch: float) -> bool:
        if rec.phase in {"submission_unknown", "collect_retry", "canceling"}:
            return True
        ts = getattr(rec, "execution_started_at", None) or rec.created_at
        if ts:
            try:
                started = datetime.fromisoformat(ts)
                if started.tzinfo is None:
                    started = started.replace(tzinfo=timezone.utc)
                if (now_epoch - started.timestamp()) > self._stale_reconcile_seconds:
                    return True
            except (TypeError, ValueError):
                pass
        return False

    async def _collect_channels_once(self, *, now_mono: float | None = None, now_epoch: float | None = None) -> tuple[int, int]:
        loop = asyncio.get_running_loop()
        mono = time.monotonic() if now_mono is None else now_mono
        epoch = time.time() if now_epoch is None else now_epoch
        records, _ = await loop.run_in_executor(
            self._exec_pool,
            lambda: self.tasks.list_tasks(status='running', limit=10000, include_nsfw=True),
        )
        run_low_freq = (mono - self._last_low_freq_reconcile_at) >= self._low_freq_reconcile_seconds
        high_freq_targets: list[TaskRecord] = []
        low_freq_targets: list[TaskRecord] = []
        for record in records:
            if record.phase == "archive_pending":
                if run_low_freq:
                    low_freq_targets.append(record)
                continue
            runtime = record.request_params.get('channel_runtime')
            if runtime not in {'google-channel-v1', 'grok-channel-v1', 'chatgpt-channel-v1', 'apimart-channel-v1', google_flow.RUNTIME, midjourney.RUNTIME}:
                continue
            if not record.phase or (record.order_id and record.phase == "collecting"):
                continue
            if self._is_low_freq_reconcile_task(record, epoch):
                if run_low_freq:
                    low_freq_targets.append(record)
            elif record.phase in ('channel_queued', 'channel_running', 'collecting'):
                high_freq_targets.append(record)
        if run_low_freq:
            self._last_low_freq_reconcile_at = mono

        async def _probe_one(rec: TaskRecord) -> None:
            try:
                await loop.run_in_executor(self._exec_pool, self._recover_channel_unknown, rec)
            except Exception:
                pass

        all_targets = high_freq_targets + low_freq_targets
        if all_targets:
            await asyncio.gather(*(_probe_one(r) for r in all_targets))
        return len(high_freq_targets), len(low_freq_targets)

    async def _collect_flow(self):
        last_err_log = 0.0
        while self._running:
            await asyncio.sleep(3)
            try:
                loop = asyncio.get_running_loop()
                records, _ = await loop.run_in_executor(
                    self._exec_pool,
                    lambda: self.tasks.list_tasks(engine="google-flow", status="running", limit=10000, include_nsfw=True),
                )
                now_epoch = time.time()
                targets = [
                    rec for rec in records
                    if rec.phase == "channel_running" and not self._is_low_freq_reconcile_task(rec, now_epoch)
                ]
                if targets:
                    await asyncio.gather(*(loop.run_in_executor(self._exec_pool, self._recover_channel_unknown, rec) for rec in targets), return_exceptions=True)
            except Exception as exc:
                now_mono = time.monotonic()
                if now_mono - last_err_log >= 60.0:
                    last_err_log = now_mono
                    print(f"[TaskQueue] _collect_flow 巡检异常: {exc!r}", flush=True)

    async def _collect_channels(self):
        last_err_log = 0.0
        while self._running:
            await asyncio.sleep(3)
            try:
                await self._collect_channels_once()
            except Exception as exc:
                now_mono = time.monotonic()
                if now_mono - last_err_log >= 60.0:
                    last_err_log = now_mono
                    print(f"[TaskQueue] _collect_channels 巡检异常: {exc!r}", flush=True)

    def _recover_channel_unknown(self, rec: TaskRecord) -> None:
        if rec.phase == "archive_pending":
            finish = self._finish_moss_archive if rec.engine == "moss-image" else self._finish_local_archive
            self._track_recovery(rec.task_id, lambda: finish(rec.task_id))
            return
        self._track_recovery(rec.task_id, lambda: self._recover_channel_task(rec))

    def _track_recovery(self, task_id: str, recover: Callable[[], None]) -> None:
        activity = self.tasks.begin_task_recovery(task_id)
        if activity is None:
            return
        try:
            recover()
        finally:
            self.tasks.finish_task_recovery(activity, task_id)

    def _recover_channel_task(self, rec: TaskRecord) -> None:
        self._check_binding(rec)
        runtime = rec.request_params.get("channel_runtime")
        if runtime in (google_flow.RUNTIME, midjourney.RUNTIME):
            return self._execute_channel(TaskJob(rec.task_id, rec.project_id, rec.engine,
                                                 rec.request_params["action"], rec.request_params), True)
        with self._task_lock(rec.task_id):
            current = self.tasks.get(rec.task_id)
            if current.phase == "collection_failed" or (current.order_id and current.phase == "collecting"):
                return
            self._reconcile_original(current, runtime)

    def _reconcile_original(self, rec, runtime):
        channel_name, channel = {
            "google-channel-v1": ("google", self.google_channel),
            "grok-channel-v1": ("grok", self.grok_channel),
            "chatgpt-channel-v1": ("chatgpt", self.chatgpt_channel),
            "apimart-channel-v1": ("apimart", self.apimart_channel),
        }.get(runtime, ("unknown", None))
        if channel is None:
            return
        org = (rec.request_params.get("channel_authority") or {}).get("organization_id")
        if not org and self.google_authorize is not None:
            actor = self.google_authorize(rec.project_id, rec.request_params.get("channel_authority"))
            org = actor.get("organization_id")
        if not org:
            return
        if rec.status in ("completed", "failed", "canceled"):
            self.tasks.record_late_diagnostic(
                rec.task_id,
                {"event": "late_recovery_skipped", "status": rec.status, "phase": rec.phase},
            )
            return
        result = channel.recover(org, rec.task_id, rec.task_id)
        if result.get("call_id"):
            self.tasks.record_channel_call_meta(rec.task_id, self._extract_channel_meta(result["call_id"], result))
        if (
            result.get("accepted") is False
            or result.get("state") in ("failed", "rejected")
            or self._is_channel_terminal_diagnostic(result)
        ):
            err = self._format_channel_failure(result)
            existing_outputs = self.tasks.list_task_outputs(rec.task_id)
            if existing_outputs:
                self.tasks.fail_partial_persistence(
                    task_id=rec.task_id,
                    channel_meta=self._extract_channel_meta(result.get("call_id"), result),
                    detail=err,
                )
            else:
                self.tasks.update_status(rec.task_id, "failed", error=err, phase="failed")
            return
        if result.get("state") == "completed" and result.get("accepted") is True:
            self.tasks.update_status(rec.task_id, "running", phase="collecting")
            self._collect_and_publish_channel_outputs(
                channel=channel,
                channel_name=channel_name,
                organization=org,
                project_id=rec.project_id,
                task_id=rec.task_id,
                engine=rec.engine,
                call_id=result["call_id"],
                submit_result=result,
            )
        elif result.get("accepted") is True:
            self.tasks.update_status(rec.task_id, "running", phase="channel_running",
                                     error="", expected_status="running")

    @staticmethod
    def _extract_channel_meta(call_id: str | None, *sources: dict[str, Any] | None) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if call_id:
            meta["channel_call_id"] = call_id
        for src in sources:
            if not isinstance(src, dict):
                continue
            for key in ("session_id", "provider_response_id", "provider_request_id"):
                val = src.get(key)
                if isinstance(val, str) and val and key not in meta:
                    meta[key] = val
            raw_count = src.get("upstream_request_count")
            if raw_count is None:
                raw_count = src.get("generation_request_count")
            if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0:
                meta["upstream_request_count"] = raw_count
        return meta

    def recover_original(self, task_id, actor, operation_id):
        """User-only recovery reads a fixed call. There is no submission branch."""
        from .tasks import TaskConflict
        with self._task_lock("recover:" + task_id):
            rec = self.tasks.get(task_id)
            params = rec.request_params
            saved = params.get("channel_authority") or {}
            if not rec.order_id or not all(actor.get(k) and actor[k] == saved.get(k)
                                           for k in ("user_id", "organization_id")):
                raise PermissionError("order_scope_mismatch")
            try:
                self._check_binding(rec)
            except ChannelUnavailable as exc:
                raise TaskConflict("channel_binding_changed") from exc
            channel_name, channel = {
                "google-channel-v1": ("google", self.google_channel),
                "grok-channel-v1": ("grok", self.grok_channel),
                "chatgpt-channel-v1": ("chatgpt", self.chatgpt_channel),
                "apimart-channel-v1": ("apimart", self.apimart_channel),
            }.get(params.get("channel_runtime"), ("unknown", None))
            call_id = (params.get("channel_result_meta") or {}).get("channel_call_id")
            if not self.google_authorize or self.google_authorize(rec.project_id, actor) != actor:
                raise PermissionError("order_scope_mismatch")
            if rec.engine in {"midjourney", "google-flow"}:
                if not self.tasks.start_collection_recovery(task_id, operation_id):
                    return rec
                job = TaskJob(rec.task_id, rec.project_id, rec.engine, params["action"], params)
                try:
                    self._execute_channel(job, recovery=True)
                except Exception:
                    if self.tasks.get(task_id).phase != "collection_failed":
                        raise
                return self.tasks.get(task_id)
            if not channel or not call_id:
                raise TaskConflict("recovery_unavailable")
            if not self.tasks.start_collection_recovery(task_id, operation_id):
                return rec
            try:
                self._collect_and_publish_channel_outputs(channel=channel, channel_name=channel_name,
                    organization=actor["organization_id"], project_id=rec.project_id,
                    task_id=task_id, engine=rec.engine, call_id=call_id)
            except Exception:
                if self.tasks.get(task_id).phase != "collection_failed":
                    raise
            return self.tasks.get(task_id)

    def _collect_and_publish_channel_outputs(
        self,
        *,
        channel,
        channel_name: str,
        organization: str,
        project_id: str,
        task_id: str,
        engine: str,
        call_id: str,
        submit_result: dict[str, Any] | None = None,
    ) -> None:
        try:
            primary_art, extra_ids, channel_meta, outcome = self._store_channel_outputs(
                channel=channel,
                channel_name=channel_name,
                organization=organization,
                project_id=project_id,
                task_id=task_id,
                engine=engine,
                call_id=call_id,
                submit_result=submit_result,
            )
        except Exception as exc:
            if self.tasks.get(task_id).order_id:
                code = "missing_final_image" if isinstance(exc, ChannelEmptyResult) else "result_collection_failed"
                committed = self.tasks.list_task_outputs(task_id)
                if committed:
                    code = "partial_persistence"
                self.tasks.update_status(task_id, "failed", phase="collection_failed", error=code,
                                         artifact_id=committed[0]["artifact_id"] if committed else None,
                                         expected_status="running")
                return
            if not isinstance(exc, ChannelEmptyResult):
                raise
            existing_outputs = self.tasks.list_task_outputs(task_id)
            if existing_outputs:
                self.tasks.fail_partial_persistence(
                    task_id=task_id,
                    channel_meta=self._extract_channel_meta(call_id, submit_result),
                    detail="missing_final_image",
                )
            else:
                self.tasks.update_status(
                    task_id, "failed", error="missing_final_image", phase="failed"
                )
            return
        if outcome != "ready" or primary_art is None:
            return
        self.tasks.complete_channel_task(
            task_id=task_id,
            primary_artifact_id=primary_art.artifact_id,
            extra_artifact_ids=extra_ids,
            channel_meta=channel_meta,
        )

    def _store_channel_outputs(
        self,
        *,
        channel,
        channel_name: str,
        organization: str,
        project_id: str,
        task_id: str,
        engine: str,
        call_id: str,
        submit_result: dict[str, Any] | None = None,
    ):
        ext_map = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
        fetched_meta: dict[str, Any] = {}
        from .order_media import cached, preserve
        task = self.tasks.get(task_id)
        images_out = cached(self.tasks, task_id, call_id) if task.order_id else []
        if images_out:
            fetched_meta = task.request_params.get("channel_result_meta") or {}
        else:
            if isinstance(channel, ImageChannel) or getattr(channel, "supports_multi_results", False) is True:
                images_out, fetched_meta = channel.results(organization, task_id, call_id)
            else:
                data, media_type = channel.result(organization, task_id, call_id)
                images_out = [(data, media_type)]
            if task.order_id:
                for index, (data, mime) in enumerate(images_out):
                    preserve(self.tasks, task_id, call_id, index, len(images_out), data, mime)
        if not images_out:
            raise ChannelEmptyResult("missing_final_image")

        channel_meta = self._extract_channel_meta(call_id, fetched_meta, submit_result)
        channel_meta["expected_output_count"] = len(images_out)

        # Persist call correlation metadata before writing artifacts.
        if not self.tasks.record_channel_call_meta(task_id, channel_meta):
            # Task was concurrently deleted or already terminal-frozen.
            self.tasks.record_late_diagnostic(
                task_id,
                {
                    "event": "late_output_collection_ignored",
                    "channel_call_id": call_id,
                    "image_count": len(images_out),
                },
            )
            return None, [], channel_meta, "aborted"

        existing_rows = {
            row["output_index"]: row
            for row in self.tasks.list_task_outputs(task_id)
            if row.get("state") == "committed"
        }

        persisted_records = []
        primary_aid = "art-" + hashlib.sha256(task_id.encode()).hexdigest()[:16]
        extra_artifact_ids = [
            "art-" + hashlib.sha256(f"{task_id}:{idx + 1}".encode()).hexdigest()[:16]
            for idx in range(1, len(images_out))
        ]

        try:
            for idx, (img_data, img_mime) in enumerate(images_out):
                img_ext = ext_map[img_mime]
                art_id = primary_aid if idx == 0 else extra_artifact_ids[idx - 1]
                filename = (task_id + img_ext) if idx == 0 else f"{task_id}_{idx + 1}{img_ext}"
                img_sha = hashlib.sha256(img_data).hexdigest()

                reused = None
                prev_row = existing_rows.get(idx)
                if prev_row and (prev_row.get("artifact_id") != art_id or prev_row.get("sha256") != img_sha):
                    raise ValueError("original_conflict")
                if prev_row:
                    try:
                        candidate_art = self.artifacts.get(art_id, project_id)
                        if (candidate_art.sha256 == img_sha and self.artifacts.content_path(candidate_art).is_file()
                                and hashlib.sha256(self.artifacts.content_path(candidate_art).read_bytes()).hexdigest() == img_sha):
                            reused = candidate_art
                    except Exception:
                        reused = None

                from .order_media import derivative, publish_original
                record = self.tasks.get(task_id)
                if reused is not None:
                    ref = publish_original(self.tasks, record, idx, img_data, img_mime, img_sha)
                    if ref and reused.metadata.get("content_ref") not in (None, ref):
                        raise ValueError("original_conflict")
                    art_rec = reused
                else:
                    art_meta = {
                        "engine": engine,
                        "channel": channel_name,
                        "task_id": task_id,
                        **channel_meta,
                    }
                    from PIL import Image
                    import io
                    with Image.open(io.BytesIO(img_data)) as image:
                        image.load()
                        art_meta.update(width=image.width, height=image.height)
                        art_meta.update(derivative(record.request_params, image.width, image.height))
                    ref = publish_original(self.tasks, record, idx, img_data, img_mime, img_sha)
                    if ref:
                        art_meta["content_ref"] = ref
                    if idx == 0:
                        if extra_artifact_ids:
                            art_meta["extra_artifact_ids"] = list(extra_artifact_ids)
                    else:
                        art_meta["image_index"] = idx + 1
                    art_rec = self.artifacts.create_from_bytes(
                        project_id=project_id,
                        artifact_id=art_id,
                        filename=filename,
                        data=img_data,
                        media_type=img_mime,
                        metadata=art_meta,
                    )

                art_w = art_rec.metadata.get("width") if isinstance(art_rec.metadata, dict) else None
                art_h = art_rec.metadata.get("height") if isinstance(art_rec.metadata, dict) else None
                recorded = self.tasks.record_task_output(
                    task_id=task_id,
                    project_id=project_id,
                    output_index=idx,
                    artifact_id=art_rec.artifact_id,
                    channel_call_id=call_id,
                    sha256=art_rec.sha256,
                    media_type=art_rec.media_type,
                    width=art_w if isinstance(art_w, int) else None,
                    height=art_h if isinstance(art_h, int) else None,
                    size_bytes=art_rec.size_bytes,
                    state="committed",
                )
                if not recorded:
                    self.tasks.record_late_diagnostic(
                        task_id,
                        {
                            "event": "late_output_write_ignored",
                            "channel_call_id": call_id,
                            "output_index": idx,
                        },
                    )
                    return None, [], channel_meta, "aborted"
                persisted_records.append(art_rec)
        except Exception:
            if self.tasks.get(task_id).order_id:
                raise
            # Partial persistence: keep committed outputs & channel_call_id, move to collect_retry
            # so recovery retries on the original call without creating a new upstream generation.
            try:
                current = self.tasks.get(task_id)
                if current.status == "running":
                    keep_art = persisted_records[0].artifact_id if persisted_records else current.artifact_id
                    self.tasks.update_status(
                        task_id,
                        "running",
                        artifact_id=keep_art,
                        error="partial_persistence",
                        phase="collect_retry",
                        expected_status="running",
                    )
            except Exception:
                pass
            raise

        return persisted_records[0], extra_artifact_ids, channel_meta, "ready"

    def cleanup_single_flow_unknown(self, rec: TaskRecord) -> bool:
        if rec.engine != "google-flow" or self.flow_channel is None or not hasattr(self.flow_channel, "cleanup_unknown"):
            return False
        saved = rec.request_params.get("channel_authority")
        if not isinstance(saved, dict):
            return False
        actor = saved
        if self.google_authorize is not None:
            actor = self.google_authorize(rec.project_id, saved)
            if actor != saved:
                return False
        res = self.flow_channel.cleanup_unknown(rec.project_id, actor, [rec.task_id])
        rejected = res.get("rejected_operations") if isinstance(res, dict) else None
        return isinstance(rejected, list) and rec.task_id in rejected

    def cleanup_tasks(
        self,
        *,
        clean_unknown: bool = True,
        clean_failed: bool = False,
        engine: str | None = None,
        task_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        recovered_ids: list[str] = []
        cleaned_unknown_ids: list[str] = []
        cleaned_failed_ids: list[str] = []
        retained_unknown_ids: list[str] = []
        retained_order_ids: list[str] = []

        def records_for(status, *, include_orders: bool = False):
            records, _ = self.tasks.list_tasks(status=status, engine=engine,
                                              limit=-1 if task_ids is not None else 10000, include_nsfw=True)
            if not include_orders:
                # Never send an active/unknown order to destructive legacy cleanup endpoints.
                records = [rec for rec in records if not rec.order_id]
            if task_ids is None:
                return records
            return [rec for rec in records if rec.task_id in task_ids]

        if clean_unknown:
            confirmed_terminal: set[str] = set()
            channel_runtimes = {
                "google-channel-v1",
                "grok-channel-v1",
                "chatgpt-channel-v1",
                "apimart-channel-v1",
                google_flow.RUNTIME,
                midjourney.RUNTIME,
            }
            now_epoch = time.time()
            running_records = records_for("running")
            # 先同步已超时滞留但尚未切换为 submission_unknown 的渠道任务，避免清理漏扫
            stale_running = [
                rec for rec in running_records
                if rec.phase
                and rec.phase not in ("submission_unknown", "collect_retry", "canceling")
                and rec.error not in ("submission_unknown", "cancel_requested")
                and rec.request_params.get("channel_runtime") in channel_runtimes
                and self._is_low_freq_reconcile_task(rec, now_epoch)
            ]
            for rec in stale_running:
                try:
                    self._recover_channel_unknown(rec)
                except Exception:
                    pass
                refreshed_stale = self.tasks.get(rec.task_id)
                if refreshed_stale.status == "completed":
                    recovered_ids.append(rec.task_id)

            if stale_running:
                running_records = records_for("running")

            unknown_records = [
                rec for rec in running_records
                if rec.phase in ("submission_unknown", "collect_retry", "canceling")
                or rec.error in ("submission_unknown", "cancel_requested")
            ]
            still_unknown: list[TaskRecord] = []
            still_unknown_flow: list[TaskRecord] = []
            for rec in unknown_records:
                runtime = rec.request_params.get("channel_runtime")
                if runtime in channel_runtimes:
                    try:
                        self._recover_channel_unknown(rec)
                    except Exception:
                        pass
                elif rec.engine == "grok" and self._grok_journal(rec.task_id).with_suffix(".json").exists():
                    try:
                        self._recover_grok_result(rec)
                    except Exception:
                        pass
                elif rec.engine == "comfyui":
                    cj = self._comfyui_journal(rec.task_id)
                    if rec.phase != "canceling" and rec.error != "cancel_requested" and not cj.with_suffix(".cancel").exists():
                        try:
                            self.poll_comfyui_task(rec.task_id)
                        except Exception:
                            pass

                refreshed = self.tasks.get(rec.task_id)
                if refreshed.status == "completed":
                    recovered_ids.append(rec.task_id)
                elif refreshed.status == "running":
                    if rec.engine == "google-flow":
                        if refreshed.phase == "submission_unknown":
                            still_unknown_flow.append(refreshed)
                    else:
                        still_unknown.append(refreshed)

            if still_unknown_flow and self.flow_channel is not None and hasattr(self.flow_channel, "cleanup_unknown"):
                by_flow_owner: dict[tuple[str, str, str], tuple[dict[str, Any], list[TaskRecord]]] = {}
                for rec in still_unknown_flow:
                    saved = rec.request_params.get("channel_authority")
                    if not isinstance(saved, dict):
                        continue
                    actor = saved
                    if self.google_authorize is not None:
                        try:
                            actor = self.google_authorize(rec.project_id, saved)
                        except Exception:
                            continue
                        if actor != saved:
                            continue
                    owner_key = (rec.project_id, str(actor.get("organization_id", "")), str(actor.get("user_id", "")))
                    by_flow_owner.setdefault(owner_key, (actor, []))[1].append(rec)
                for (project_id, _org, _uid), (actor, recs) in by_flow_owner.items():
                    try:
                        res = self.flow_channel.cleanup_unknown(project_id, actor, [r.task_id for r in recs])
                        rejected = set(res.get("rejected_operations") or []) if isinstance(res, dict) else set()
                    except Exception:
                        rejected = set()
                    for rec in recs:
                        if rec.task_id in rejected:
                            still_unknown.append(rec)
                            confirmed_terminal.add(rec.task_id)

            by_channel_org: dict[tuple[str, str], list[str]] = {}
            for rec in still_unknown:
                runtime = rec.request_params.get("channel_runtime")
                if runtime in {"google-channel-v1", "grok-channel-v1", "chatgpt-channel-v1", "apimart-channel-v1"}:
                    org = (rec.request_params.get("channel_authority") or {}).get("organization_id")
                    if org:
                        by_channel_org.setdefault((runtime, org), []).append(rec.task_id)

            for (runtime, org), op_ids in by_channel_org.items():
                channel = {
                    "google-channel-v1": self.google_channel,
                    "grok-channel-v1": self.grok_channel,
                    "chatgpt-channel-v1": self.chatgpt_channel,
                    "apimart-channel-v1": self.apimart_channel,
                }.get(runtime)
                if channel is not None and hasattr(channel, "cleanup_unknown"):
                    try:
                        receipt = channel.cleanup_unknown(org, op_ids)
                        if isinstance(receipt, dict):
                            confirmed_terminal.update(set(receipt.get("rejected_operations") or []) & set(op_ids))
                    except Exception:
                        pass

            # 渠道侧从未落库的调用（按幂等键查询为结构化 call_not_found）不会再被执行，
            # cleanup-unknown 也无从确认；超过提交安全窗口后视为未受理的终态。
            for rec in still_unknown:
                if rec.task_id not in confirmed_terminal and self._channel_call_absent(rec, now_epoch):
                    confirmed_terminal.add(rec.task_id)

            for rec in still_unknown:
                if rec.engine == "comfyui":
                    outcome = ComfyUICancelResult(confirmed_terminal=False, reason="cancel_failed")
                    try:
                        outcome = self.cancel_comfyui_task(rec)
                    except Exception:
                        outcome = ComfyUICancelResult(confirmed_terminal=False, reason="cancel_failed")
                    if not outcome.confirmed_terminal:
                        try:
                            self.tasks.update_status(
                                rec.task_id,
                                "running",
                                error="cancel_requested",
                                phase="canceling",
                                expected_status="running",
                            )
                        except Exception:
                            pass
                        continue
                    confirmed_terminal.add(rec.task_id)
                try:
                    self.tasks.delete_task(rec.task_id, confirmed_terminal=rec.task_id in confirmed_terminal)
                except Exception:
                    retained_unknown_ids.append(rec.task_id)
                    continue
                cleaned_unknown_ids.append(rec.task_id)
                if rec.engine == "comfyui":
                    try:
                        cj = self._comfyui_journal(rec.task_id)
                        for p in (cj, cj.with_suffix(".tmp"), cj.with_suffix(".cancel")):
                            if p.exists():
                                p.unlink(missing_ok=True)
                    except Exception:
                        pass
                try:
                    journal = self._grok_journal(rec.task_id)
                    for p in (journal, journal.with_suffix(".json"), journal.with_suffix(".part"), journal.with_suffix(".tmp")):
                        if p.exists():
                            p.unlink(missing_ok=True)
                except Exception:
                    pass

        if clean_failed:
            from .tasks import TaskConflict
            failed_records = records_for("failed", include_orders=True)
            for rec in failed_records:
                try:
                    self.tasks.delete_task(rec.task_id)
                    cleaned_failed_ids.append(rec.task_id)
                except TaskConflict as exc:
                    if str(exc) == "generation_order_retained":
                        retained_order_ids.append(rec.task_id)
                except Exception:
                    pass

        return {
            "ok": True,
            "recovered_count": len(recovered_ids),
            "cleaned_unknown_count": len(cleaned_unknown_ids),
            "cleaned_failed_count": len(cleaned_failed_ids),
            "recovered_task_ids": recovered_ids,
            "cleaned_unknown_task_ids": cleaned_unknown_ids,
            "cleaned_failed_task_ids": cleaned_failed_ids,
            "retained_unknown_count": len(retained_unknown_ids),
            "retained_unknown_task_ids": retained_unknown_ids,
            "retained_order_count": len(retained_order_ids),
            "retained_order_task_ids": retained_order_ids,
        }

    CLEANUP_ABSENT_GRACE_SECONDS = 900

    def _channel_call_absent(self, rec: TaskRecord, now_epoch: float) -> bool:
        """Only for explicit user cleanup: the channel has no record of the call
        and the submit window (320s transport timeout) has long passed."""
        channel = {
            "google-channel-v1": self.google_channel,
            "grok-channel-v1": self.grok_channel,
            "chatgpt-channel-v1": self.chatgpt_channel,
            "apimart-channel-v1": self.apimart_channel,
            midjourney.RUNTIME: self.midjourney_channel,
        }.get(rec.request_params.get("channel_runtime"))
        if channel is None or not hasattr(channel, "call_absent"):
            return False
        org = (rec.request_params.get("channel_authority") or {}).get("organization_id")
        if not org:
            return False
        try:
            created = datetime.fromisoformat(str(rec.created_at).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
        except ValueError:
            return False
        if now_epoch - created.timestamp() < self.CLEANUP_ABSENT_GRACE_SECONDS:
            return False
        try:
            return channel.call_absent(org, rec.task_id) is True
        except Exception:
            return False

    def _grok_journal(self, task_id):
        root = self.tasks.db_path.parent / ".grok-results"
        root.mkdir(parents=True, exist_ok=True)
        return root / task_id

    def _execute_grok(self, job, *, recover_only=False):
        with self.grok_lock:
            if recover_only and self.tasks.get(job.task_id).status != "running":
                return
            journal = self._grok_journal(job.task_id)
            manifest = journal.with_suffix(".json")
            if manifest.exists():
                info = json.loads(manifest.read_text(encoding="utf-8"))
                data = journal.read_bytes()
                if hashlib.sha256(data).hexdigest() != info["sha256"]:
                    raise GrokError("result_integrity_failed")
            elif recover_only:
                return
            else:
                data, info = self.grok_provider.generate(job.params, job.project_id, self.artifacts)
                info.update(sha256=hashlib.sha256(data).hexdigest(), task_id=job.task_id)
                temporary = journal.with_suffix(".part")
                temporary.write_bytes(data)
                os.replace(temporary, journal)
                temporary = manifest.with_suffix(".tmp")
                temporary.write_text(json.dumps(info), encoding="utf-8")
                os.replace(temporary, manifest)
            self.tasks.update_status(job.task_id, "running", phase="collecting")
            rec = self.artifacts.create_from_bytes(project_id=job.project_id,
                artifact_id="art-" + hashlib.sha256(job.task_id.encode()).hexdigest()[:16],
                filename="grok." + info["extension"], data=data,
                media_type=info["media_type"], metadata=info)
            self.tasks.update_status(job.task_id, "running", artifact_id=rec.artifact_id, error="",
                                     phase="archive_pending", expected_status="running")
        if recover_only:
            self._finish_local_archive(job.task_id)

    def _recover_grok_result(self, rec: TaskRecord) -> None:
        job = TaskJob(rec.task_id, rec.project_id, rec.engine, rec.request_params["action"], rec.request_params)
        self._track_recovery(rec.task_id, lambda: self._execute_grok(job, recover_only=True))

    def recover_grok(self):
        records, _ = self.tasks.list_tasks(engine="grok", status="running", limit=10000, include_nsfw=True)
        for rec in records:
            if rec.request_params.get('channel_runtime') == 'grok-channel-v1':
                continue
            if rec.phase == "archive_pending":
                self._recover_channel_unknown(rec)
                continue
            if self._grok_journal(rec.task_id).with_suffix(".json").exists():
                try:
                    self._recover_grok_result(rec)
                except Exception:
                    self.tasks.update_status(rec.task_id, "running", error="collection_unavailable", phase="collect_retry")
            else:
                self.tasks.update_status(rec.task_id, "running", error=rec.error or "submission_unknown", phase="submission_unknown")

    def _comfyui_journal(self, task_id: str):
        root = self.tasks.db_path.parent / ".comfyui-tasks"
        root.mkdir(parents=True, exist_ok=True)
        return root / f"{task_id}.json"

    def _execute_comfyui(self, job: TaskJob) -> None:
        with self._task_lock(job.task_id):
            journal = self._comfyui_journal(job.task_id)
            raw_bytes, mime_type, remote_filename, meta = self.comfyui_provider.execute_or_recover(
                task_id=job.task_id,
                project_id=job.project_id,
                params=job.params,
                artifacts=self.artifacts,
                journal_path=journal,
                on_phase=lambda ph: self.tasks.update_status(job.task_id, "running", phase=ph),
            )
            extension, detected_media_type = _image_storage_type(raw_bytes)
            final_media_type = mime_type if mime_type in {"image/png", "image/jpeg", "image/webp"} else detected_media_type
            filename = f"comfyui-{job.task_id}{extension}"
            artifact_id = "art-" + hashlib.sha256(job.task_id.encode("utf-8")).hexdigest()[:16]
            record = self.artifacts.create_from_bytes(
                project_id=job.project_id,
                artifact_id=artifact_id,
                filename=filename,
                data=raw_bytes,
                media_type=final_media_type,
                metadata=meta,
            )
            self.tasks.update_status(
                job.task_id,
                "running",
                artifact_id=record.artifact_id,
                error="",
                phase="archive_pending", expected_status="running",
            )

    def authorize_task_caller(self, rec: TaskRecord, *, require_write: bool) -> dict[str, str]:
        if rec.engine == "comfyui":
            return self.comfyui_provider.authorize_task_caller(
                project_id=rec.project_id,
                params=rec.request_params,
                authorize_fn=self.google_authorize,
                require_write=require_write,
            )
        return {}

    def recover_comfyui(self) -> None:
        records, _ = self.tasks.list_tasks(engine="comfyui", status="running", limit=10000, include_nsfw=True)
        for rec in records:
            self.poll_comfyui_task(rec.task_id)

    def poll_comfyui_task(self, task_id: str) -> None:
        self._track_recovery(task_id, lambda: self._poll_comfyui_running_task(task_id))

    def _poll_comfyui_running_task(self, task_id: str) -> None:
        rec = self.tasks.get(task_id)
        if rec.engine != "comfyui" or rec.status != "running":
            return
        if rec.phase == "archive_pending":
            self._finish_local_archive(rec.task_id)
            return
        journal = self._comfyui_journal(rec.task_id)
        cancel_marker = journal.with_suffix(".cancel")
        cancel_requested = cancel_marker.exists() or rec.phase == "canceling" or rec.error == "cancel_requested"
        if cancel_requested:
            outcome = self.cancel_comfyui_task(rec)
            if outcome.confirmed_terminal:
                if outcome.terminal_status == "completed" and not rec.artifact_id:
                    pass
                elif outcome.terminal_status == "failed":
                    self.tasks.update_status(rec.task_id, "failed", error="comfyui_execution_failed", phase="failed",
                                             expected_status="running")
                    return
                else:
                    self.tasks.update_status(rec.task_id, "canceled", error="canceled_by_caller", phase="canceled",
                                             expected_status="running")
                    return
            else:
                self.tasks.update_status(rec.task_id, "running", error="cancel_requested", phase="canceling",
                                         expected_status="running")
                return

        lock = self._task_lock(rec.task_id)
        if not lock.acquire(blocking=False):
            return
        try:
            rec = self.tasks.get(task_id)
            if rec.status != "running":
                return
            if journal.exists():
                try:
                    raw_bytes, mime_type, _remote_filename, meta = self.comfyui_provider.execute_or_recover(
                        task_id=rec.task_id,
                        project_id=rec.project_id,
                        params=rec.request_params,
                        artifacts=self.artifacts,
                        journal_path=journal,
                        on_phase=lambda ph: self.tasks.update_status(rec.task_id, "running", phase=ph),
                    )
                    extension, detected_media_type = _image_storage_type(raw_bytes)
                    final_media_type = mime_type if mime_type in {"image/png", "image/jpeg", "image/webp"} else detected_media_type
                    filename = f"comfyui-{rec.task_id}{extension}"
                    artifact_id = "art-" + hashlib.sha256(rec.task_id.encode("utf-8")).hexdigest()[:16]
                    art_rec = self.artifacts.create_from_bytes(
                        project_id=rec.project_id,
                        artifact_id=artifact_id,
                        filename=filename,
                        data=raw_bytes,
                        media_type=final_media_type,
                        metadata=meta,
                    )
                    self.tasks.update_status(
                        rec.task_id,
                        "running",
                        artifact_id=art_rec.artifact_id,
                        error="",
                        phase="archive_pending", expected_status="running",
                    )
                except ComfyUIProviderError as exc:
                    if exc.uncertain:
                        self.tasks.update_status(rec.task_id, "running", error=exc.code, phase="collect_retry")
                    elif cancel_marker.exists() and exc.code in {"canceled_by_caller", "comfyui_execution_cancelled"}:
                        self.tasks.update_status(rec.task_id, "canceled", error="canceled_by_caller", phase="canceled")
                    else:
                        self.tasks.update_status(rec.task_id, "failed", error=exc.code, phase="failed")
                except Exception:
                    self.tasks.update_status(rec.task_id, "running", error="comfyui_recovery_pending", phase="collect_retry")
            else:
                self.tasks.update_status(
                    rec.task_id,
                    "running",
                    error=rec.error or "submission_unknown",
                    phase="submission_unknown",
                )
        finally:
            lock.release()
        if self.tasks.get(task_id).phase == "archive_pending":
            self._finish_local_archive(task_id)

    def cancel_comfyui_task(self, rec: TaskRecord) -> ComfyUICancelResult:
        if rec.engine != "comfyui":
            return ComfyUICancelResult(confirmed_terminal=False, reason="unsupported_engine")
        journal = self._comfyui_journal(rec.task_id)
        lock = self._task_lock(rec.task_id)
        acquired = lock.acquire(blocking=False)
        if not acquired:
            return self.comfyui_provider.cancel_remote_task(
                task_id=rec.task_id,
                project_id=rec.project_id,
                params=rec.request_params,
                journal_path=journal,
                artifacts=self.artifacts,
                worker_active=True,
            )
        try:
            fresh = self.tasks.get(rec.task_id)
            if fresh.status in {"completed", "failed", "canceled"}:
                return ComfyUICancelResult(
                    confirmed_terminal=True,
                    terminal_status=fresh.status,
                    reason="already_terminal",
                )
            return self.comfyui_provider.cancel_remote_task(
                task_id=fresh.task_id,
                project_id=fresh.project_id,
                params=fresh.request_params,
                journal_path=journal,
                artifacts=self.artifacts,
                worker_active=False,
            )
        finally:
            lock.release()

    async def _collect_grok(self):
        while self._running:
            await asyncio.sleep(15)
            # Only persisted results are retried; never repeat a POST.
            records, _ = self.tasks.list_tasks(engine="grok", status="running", limit=10000, include_nsfw=True)
            for rec in records:
                if rec.request_params.get('channel_runtime') == 'grok-channel-v1':
                    continue
                if rec.phase == "collect_retry" and self._grok_journal(rec.task_id).with_suffix(".json").exists():
                    try:
                        await asyncio.to_thread(self._recover_grok_result, rec)
                    except Exception:
                        pass

    async def _idle_moss(self) -> None:
        while self._running:
            await asyncio.sleep(15)
            try:
                await asyncio.to_thread(self.moss_gpu.maybe_scale_down)
            except Exception:
                pass

    def _check_archive_authority(self, project, params):
        actor = params.get("channel_authority")
        if (not actor or not self.google_authorize or not os.getenv("IMAGE_ARTIFACT_SERVICE_URL")
                or not os.getenv("IMAGE_ARTIFACT_SERVICE_TOKEN")
                or self.google_authorize(project, actor) != actor):
            raise ValueError("image_archive_unavailable")

    def _finish_local_archive(self, task_id, duration=None):
        from .order_media import publish_original, verify_original
        from .imports import validate_image

        with self._task_lock(task_id):
            task = self.tasks.get(task_id)
            if (task.status != "running" or task.phase != "archive_pending" or task.order_id
                    or task.engine == "moss-image" or not task.artifact_id):
                return
            actor = task.request_params.get("channel_authority")

            def recheck():
                current = self.tasks.get(task_id)
                if (current.status != "running" or current.phase != "archive_pending"
                        or current.artifact_id != task.artifact_id or current.project_id != task.project_id
                        or current.request_params.get("channel_authority") != actor):
                    raise ValueError("image_archive_mismatch")
                self._check_archive_authority(task.project_id, current.request_params)

            try:
                recheck()
                pinned = self.tasks.station_output(task, actor, 0)
                if pinned:
                    rows = self.tasks.list_task_outputs(task_id)
                    if (len(rows) != 1 or rows[0]["artifact_id"] != task.artifact_id
                            or rows[0]["sha256"] != pinned["sha256"] or rows[0]["output_index"] != 0):
                        raise ValueError("image_archive_mismatch")
                    verify_original(self.tasks, task, actor, 0, pinned)
                else:
                    asset = self.artifacts.get(task.artifact_id, task.project_id)
                    path = self.artifacts.content_path(asset)
                    if (asset.project_id != task.project_id or asset.artifact_id != task.artifact_id
                            or path.is_symlink() or path.stat().st_size != asset.size_bytes):
                        raise ValueError("image_archive_mismatch")
                    data = path.read_bytes()
                    media = validate_image(data, asset.filename)
                    if media["media_type"] != asset.media_type or hashlib.sha256(data).hexdigest() != asset.sha256:
                        raise ValueError("image_archive_mismatch")
                    if not self.tasks.record_task_output(task_id=task_id, project_id=task.project_id,
                            artifact_id=asset.artifact_id, output_index=0, sha256=asset.sha256,
                            size_bytes=asset.size_bytes, **media):
                        return
                    if task.engine == "comfyui":
                        from .order_media import adopt_comfyui
                        adopt_comfyui(self.tasks, task, actor, asset, recheck)
                    else:
                        publish_original(self.tasks, task, 0, data, asset.media_type, asset.sha256, recheck=recheck)
                recheck()
            except (ValueError, OSError, sqlite3.Error, httpx.HTTPError, ArtifactError, ArtifactNotFound):
                # Keep the original task and upload key. Recovery never dispatches the generator.
                return
            self.tasks.update_status(task_id, "completed", expected_status="running", error="",
                                     duration_seconds=duration, phase="completed")

    def _finish_moss_archive(self, task_id):
        from .channel_authority import create_client
        from .video_archive import publish

        task = self.tasks.get(task_id)
        if task.status != "running" or task.phase != "archive_pending" or task.engine != "moss-image":
            return
        actor = task.request_params.get("channel_authority")
        if not actor or not self.google_authorize:
            return

        def recheck():
            current = self.tasks.get(task_id)
            if (current.status != "running" or current.phase != "archive_pending"
                    or current.artifact_id != task.artifact_id or current.project_id != task.project_id
                    or self.google_authorize(task.project_id, actor) != actor):
                raise ValueError("project_access_denied")

        try:
            recheck()
            pinned = self.tasks.station_output(task, actor, 0)
            digest = pinned["sha256"] if pinned else self.artifacts.get(task.artifact_id, task.project_id).sha256
            with create_client(45) as client:
                publish(client, self.tasks, self.artifacts, task, digest, actor, recheck)
            recheck()
        except (ValueError, OSError, sqlite3.Error, httpx.HTTPError, ArtifactError, ArtifactNotFound):
            # Preserve the native result and write ID. The collector never
            # calls the provider for this phase, even after a restart.
            return
        self.tasks.update_status(task_id, "completed", expected_status="running", error="", phase="completed")

    def _execute_moss_operator(self, job: TaskJob, url: str) -> None:
        authority = job.params.get("channel_authority")
        if not isinstance(authority, dict) or self.google_authorize is None:
            raise ValueError("verified_studio_identity_required")
        actor = self.google_authorize(job.project_id, authority)
        if any(not actor.get(k) or actor[k] != authority.get(k) for k in ("user_id", "organization_id")):
            raise ValueError("channel_authority_mismatch")
        keys = ("prompt", "negative_prompt", "width", "height", "steps", "cfg_scale",
                "sampler", "scheduler", "shift", "skip_single_layers", "seed", "layout",
                "source_artifact_id", "reference_artifact_ids", "face_reference_artifact_id",
                "reference_images", "source_identity_artifact_id", "moss_mode")
        args = {k: job.params[k] for k in keys if job.params.get(k) is not None}
        args.update(project_id=job.project_id, request_id=job.task_id)
        self.tasks.update_status(job.task_id, "running", phase="generating")
        # Only the new operator handoff directory belongs to the non-root control process.
        from .project_paths import project_path
        handoff = self.artifacts.root_dir / ".moss-output"
        if not handoff.exists():
            handoff.mkdir(mode=0o700)
            if hasattr(os, "getuid") and os.getuid() == 0:
                os.chown(handoff, 65532, 65532, follow_symlinks=False)
        if handoff.is_symlink() or not handoff.is_dir():
            raise RuntimeError("MOSS_OUTPUT_DIRECTORY_INVALID")
        response = httpx.post(url, timeout=1800, headers={
            "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
            "X-Project-Id": job.project_id, "X-Request-Id": job.task_id,
        }, json={"jsonrpc": "2.0", "id": job.task_id, "method": "tools/call",
                 "params": {"name": "imagemoss.generate", "arguments": args}})
        rpc = response.json()
        result = rpc.get("result") or {}
        data = result.get("structuredContent") or {}
        if response.is_error or result.get("isError") or data.get("status") != "succeeded":
            raise RuntimeError(data.get("error_code") or "MOSS_OPERATOR_FAILED")
        if (rpc.get("id") != job.task_id or data.get("request_id") != job.task_id
                or data.get("project_id") != job.project_id):
            raise RuntimeError("MOSS_RECEIPT_MISMATCH")
        import re
        artifact_id, filename = data["artifact_id"], data["filename"]
        if not re.fullmatch(r"art-[0-9a-f]{16}", artifact_id) or not re.fullmatch(r"moss-[a-zA-Z0-9_-]+[.]png", filename):
            raise RuntimeError("MOSS_OUTPUT_MISMATCH")
        folder = project_path(handoff, job.project_id).parent
        path = folder / f"{artifact_id}-{filename}"
        if path.is_symlink() or not path.resolve().is_relative_to(handoff.resolve()):
            raise RuntimeError("MOSS_OUTPUT_MISMATCH")
        image = path.read_bytes()
        if hashlib.sha256(image).hexdigest() != data.get("sha256"):
            raise RuntimeError("MOSS_OUTPUT_MISMATCH")
        record = self.artifacts.create_from_bytes(
            project_id=job.project_id, artifact_id=artifact_id, filename=filename,
            data=image, metadata={**data["metadata"], "engine": "moss-image", "task_id": job.task_id},
        )
        self.tasks.update_status(job.task_id, "running", artifact_id=record.artifact_id, phase="archive_pending", expected_status="running")

    def _execute_moss(self, job: TaskJob) -> None:
        url = os.getenv("IMAGEMOSS_OPERATOR_MCP_URL", "").strip()
        if url:
            return self._execute_moss_operator(job, url)

        from contextlib import nullcontext

        scene_edit = job.params.get("moss_mode") == "edit"
        if scene_edit:
            if self.google_authorize is None:
                raise ValueError("project_authorization_not_configured")
            authority = job.params.get("channel_authority")
            if not isinstance(authority, dict):
                raise ValueError("verified_studio_identity_required")
            self.google_authorize(job.project_id, authority)

        self.tasks.update_status(job.task_id, "running", phase="acquiring_gpu")
        reps = None
        if hasattr(self.moss_gpu, "replicas") and callable(self.moss_gpu.replicas):
            try:
                raw_reps = self.moss_gpu.replicas()
                if isinstance(raw_reps, int) and not isinstance(raw_reps, bool):
                    reps = raw_reps
            except Exception:
                reps = None
        k8s_slots = 1 if reps == 0 else 0
        pre_ident: dict[str, Any] = {}
        if self.scheduler.enabled and reps != 0 and hasattr(self.moss_provider, "health_details"):
            hd = self.moss_provider.health_details()
            if isinstance(hd.get("runtime_identity"), dict):
                pre_ident = dict(hd["runtime_identity"])

        deadline = self.scheduler._monotonic() + self.scheduler.queue_seconds
        delay = 0.2
        attempt_idx = 0
        grant = None
        hold_ctx = nullcontext()
        while True:
            attempt_idx += 1
            pre_vis = pre_ident.get("visible_gpu_uuids")
            grant = self.scheduler.acquire_for_queue(
                consumer_kind="moss-image",
                task_id=job.task_id,
                stage_id="generate",
                attempt_id=f"att-{job.task_id[:8]}-{attempt_idx}",
                k8s_slots_required=k8s_slots,
                pod_uid=str(pre_ident.get("pod_uid") or ""),
                container_id=str(pre_ident.get("container_id") or ""),
                boot_id=str(pre_ident.get("boot_id") or ""),
                visible_gpu_uuids=pre_vis if isinstance(pre_vis, (list, tuple)) else None,
            )
            if self.moss_gpu.enabled:
                try:
                    hold_ctx = self.moss_gpu.try_hold().__enter__()
                except LeaseBusy:
                    if grant is not None and not grant.is_target_bound:
                        try:
                            self.scheduler.release(
                                grant,
                                worker_settled=False,
                                reclaim_mode="abort_unstarted",
                            )
                        except Exception:
                            pass
                        grant = None
                    elif grant is not None:
                        try:
                            self.scheduler.release(
                                grant,
                                worker_settled=False,
                                runtime_identity=pre_ident,
                            )
                        except Exception:
                            pass
                        grant = None
                    if self.scheduler._monotonic() >= deadline:
                        raise
                    self.scheduler._sleep(min(5.0, delay))
                    delay = min(5.0, delay * 1.5)
                    continue
            break

        settled = False
        target_bound = bool(grant is not None and grant.is_target_bound)
        post_ident: dict[str, Any] = dict(pre_ident)
        reclaim_proof: dict[str, Any] | None = None
        try:
            try:
                self.moss_gpu.ensure_worker_ready(self.moss_provider.health)
                if grant is not None and hasattr(self.moss_provider, "health_details"):
                    hd = self.moss_provider.health_details()
                    if isinstance(hd.get("runtime_identity"), dict):
                        post_ident = dict(hd["runtime_identity"])
                    post_vis = tuple(str(u) for u in (post_ident.get("visible_gpu_uuids") or ()) if u)
                    # Pod visibility is a candidate set, not the worker's execution target.
                    assigned = grant.assigned_gpu_uuids
                    if len(assigned) != 1 or assigned[0] not in post_vis:
                        raise SchedulerError(
                            "TOPOLOGY_UNSATISFIABLE", "MOSS requires one visible leased GPU", 422
                        )
                    need_bind = (
                        k8s_slots > 0
                        or not grant.is_target_bound
                        or (post_ident.get("pod_uid") and post_ident.get("pod_uid") != grant.pod_uid)
                        or post_ident.get("container_id") != grant.container_id
                        or post_ident.get("boot_id") != grant.boot_id
                    )
                    if need_bind:
                        self.scheduler.bind_target(
                            grant, runtime_identity={**post_ident, "visible_gpu_uuids": assigned}
                        )
                        target_bound = True
                self.tasks.update_status(job.task_id, "running", phase="generating")
                primary_ref_id = (
                    job.params.get("face_reference_artifact_id")
                    or job.params.get("source_identity_artifact_id")
                    or job.params.get("source_artifact_id")
                )
                raw_ref_ids = [
                    primary_ref_id,
                    *(job.params.get("reference_artifact_ids") or []),
                    *(job.params.get("reference_images") or []),
                ]
                ref_ids = list(
                    dict.fromkeys(
                        str(rid).strip()
                        for rid in raw_ref_ids
                        if rid and str(rid).strip()
                    )
                )
                gen_params = dict(job.params)
                if ref_ids:
                    ref_b64_list: list[str] = []
                    for rid in ref_ids:
                        ref_record = self.artifacts.get(rid, job.project_id)
                        ref_bytes = self.artifacts.content_path(ref_record).read_bytes()
                        ref_b64_list.append(base64.b64encode(ref_bytes).decode("ascii"))
                    gen_params["reference_images_base64"] = ref_b64_list

                if grant is not None:
                    img_bytes, meta = self.moss_provider.generate(gen_params, extra_headers=grant.headers())
                else:
                    img_bytes, meta = self.moss_provider.generate(gen_params)
                reclaim_proof = getattr(self.moss_provider, "last_reclaim_proof", None)
                if grant is not None and reclaim_proof is None and hasattr(self.moss_provider, "reclaim_guard"):
                    reclaim_proof = self.moss_provider.reclaim_guard(
                        lease_id=grant.lease_id,
                        fencing_token=grant.fencing_token,
                        runtime_token=self.scheduler.token,
                    )
                settled = bool(
                    grant is None
                    or (
                        isinstance(reclaim_proof, dict)
                        and reclaim_proof.get("reclaimed") is True
                        and reclaim_proof.get("proof_source") == "receiver_guard"
                        and reclaim_proof.get("token_sealed") is True
                    )
                )
                meta.update(task_id=job.task_id, engine="moss-image")
                if ref_ids and scene_edit:
                    meta.update(
                        {
                            "source_artifact_id": ref_ids[0],
                            "reference_artifact_ids": ref_ids[1:],
                            "conditioning_mode": "moss_edit_reference_latents",
                            "moss_mode": "edit",
                        }
                    )
                elif ref_ids:
                    first_ref = ref_ids[0]
                    meta.update(
                        {
                            "source_identity_artifact_id": first_ref,
                            "face_reference_artifact_id": first_ref,
                            "reference_artifact_ids": ref_ids,
                            "conditioning_mode": "qwen3.5_9b_vision",
                        }
                    )
                extension, media_type = _image_storage_type(img_bytes)
                filename = f"moss-{job.task_id}{extension}"
                artifact_id = "art-" + hashlib.sha256(job.task_id.encode()).hexdigest()[:16]
                record = self.artifacts.create_from_bytes(
                    project_id=job.project_id,
                    artifact_id=artifact_id,
                    filename=filename,
                    data=img_bytes,
                    media_type=media_type,
                    metadata=meta,
                )
                self.tasks.update_status(
                    job.task_id,
                    "running",
                    artifact_id=record.artifact_id,
                    phase="archive_pending",
                    expected_status="running",
                )
            finally:
                if self.moss_gpu.enabled:
                    hold_ctx.__exit__(None, None, None)
        finally:
            if grant is not None:
                if not target_bound:
                    rel_mode = "abort_unstarted"
                    rel_settled = False
                elif settled and reclaim_proof:
                    rel_mode = "warm_idle_settled"
                    rel_settled = True
                else:
                    rel_mode = ""
                    rel_settled = False
                try:
                    self.scheduler.release(
                        grant,
                        worker_settled=rel_settled,
                        runtime_identity=post_ident if target_bound else None,
                        reclaim_mode=rel_mode,
                        reclaim_proof=reclaim_proof if rel_settled else None,
                    )
                except Exception:
                    pass

    def _execute_generate(self, job: TaskJob) -> None:
        p = job.params
        prompt = p.get("prompt", "")
        engine = job.engine.lower()
        model = p.get("model", "")
        aspect_ratio = p.get("aspect_ratio", "16:9")
        resolution = p.get("resolution", "2k")
        quality = p.get("quality", "high")
        background = p.get("background", "auto")
        instructions = p.get("instructions")

        prefer_4k = resolution.lower() == "4k"
        size_map = {
            "16:9": "2048x1152",
            "9:16": "1152x2048",
            "1:1": "1024x1024",
            "4:3": "1792x1344",
            "3:4": "1344x1792",
            "3:2": "1536x1024",
            "2:3": "1024x1536",
        }
        size = size_map.get(aspect_ratio, "2048x1152")

        source_id = p.get("source_artifact_id")
        ref_ids = list(p.get("reference_artifact_ids") or p.get("reference_images") or [])
        all_ref_ids = [rid for rid in dict.fromkeys([source_id, *ref_ids]) if rid]

        source_bytes_list: list[bytes] = []
        for rid in all_ref_ids:
            rec = self.artifacts.get(rid, job.project_id)
            source_bytes_list.append(self.artifacts.content_path(rec).read_bytes())

        if engine == "gemini":
            img_bytes = self.gemini_provider.generate(
                prompt=prompt,
                model=model or DEFAULT_GEMINI_MODEL,
                source_images=source_bytes_list or None,
                aspect_ratio=aspect_ratio,
            )
        elif source_bytes_list:
            img_bytes = self.codex_provider.edit(
                prompt=prompt,
                source_bytes=source_bytes_list if len(source_bytes_list) > 1 else source_bytes_list[0],
                size=size,
                prefer_4k=prefer_4k,
                quality=quality,
                background=background,
                model=model or DEFAULT_IMAGE_MODEL,
                instructions=instructions,
            )
        else:
            img_bytes = self.codex_provider.generate(
                prompt=prompt,
                size=size,
                prefer_4k=prefer_4k,
                quality=quality,
                background=background,
                model=model or DEFAULT_IMAGE_MODEL,
                instructions=instructions,
            )

        extension, media_type = _image_storage_type(img_bytes)
        filename = f"gen-{job.task_id}{extension}"
        meta: dict[str, Any] = {
            "engine": engine,
            "model": model or (DEFAULT_GEMINI_MODEL if engine == "gemini" else DEFAULT_IMAGE_MODEL),
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "quality": quality,
            "background": background,
            "instructions": instructions or "verbatim",
        }
        if engine != "gemini":
            meta["resolution"] = resolution
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(img_bytes)) as pil_img:
                meta["width"], meta["height"] = pil_img.size
        except Exception:
            pass
        if source_id:
            meta["source_artifact_id"] = source_id
        if ref_ids:
            meta["reference_artifact_ids"] = ref_ids
        record = self.artifacts.create_from_bytes(
            project_id=job.project_id,
            filename=filename,
            data=img_bytes,
            media_type=media_type,
            metadata=meta,
        )
        self.tasks.update_status(job.task_id, "running", artifact_id=record.artifact_id,
                                 phase="archive_pending", expected_status="running")

    def _execute_edit(self, job: TaskJob) -> None:
        p = job.params
        prompt = p.get("prompt", "")
        engine = job.engine.lower()
        source_id = p.get("source_artifact_id", "")
        ref_ids = p.get("reference_artifact_ids", [])
        mask_id = p.get("mask_artifact_id")
        model = p.get("model", "")
        aspect_ratio = p.get("aspect_ratio")
        resolution = p.get("resolution", "2k")
        prefer_4k = (resolution or "2k").lower() == "4k"
        if aspect_ratio:
            size_map = {
                "16:9": "2048x1152",
                "9:16": "1152x2048",
                "1:1": "1024x1024",
                "4:3": "1792x1344",
                "3:4": "1344x1792",
                "3:2": "1536x1024",
                "2:3": "1024x1536",
            }
            size = size_map.get(aspect_ratio, "2048x1152")
            if prefer_4k and hasattr(self.codex_provider, "_resolve_target_size"):
                size = self.codex_provider._resolve_target_size(size, prefer_4k=True)
        else:
            size = p.get("size", "2048x1152")
            if prefer_4k and hasattr(self.codex_provider, "_resolve_target_size"):
                size = self.codex_provider._resolve_target_size(size, prefer_4k=True)
        quality = p.get("quality", "auto")
        background = p.get("background", "auto")

        if p.get("tryon_key"):
            from . import tryon_inputs
            if (engine != p["tryon_engine"] or p != self.tasks.get(job.task_id).request_params
                    or self.google_authorize(job.project_id, p["channel_authority"]) != p["channel_authority"]):
                raise ValueError("project_access_denied")
            source_bytes_list = tryon_inputs.transfer(job.project_id, p, "read")
            source_bytes = source_bytes_list[0]
            tryon_inputs.transfer(job.project_id, p, "dispatch")
        else:
            source_rec = self.artifacts.get(source_id, job.project_id)
            source_bytes = self.artifacts.content_path(source_rec).read_bytes()

            source_bytes_list: list[bytes] = [source_bytes]
            if ref_ids and isinstance(ref_ids, list):
                for rid in ref_ids:
                    if rid and rid != source_id:
                        rec = self.artifacts.get(rid, job.project_id)
                        source_bytes_list.append(self.artifacts.content_path(rec).read_bytes())

        mask_bytes = None
        if mask_id:
            mask_rec = self.artifacts.get(mask_id, job.project_id)
            mask_bytes = self.artifacts.content_path(mask_rec).read_bytes()

        if engine == "gemini":
            if mask_bytes is not None:
                raise ValueError("unsupported_parameter")
            img_bytes = self.gemini_provider.generate(
                prompt=prompt,
                model=model or DEFAULT_GEMINI_MODEL,
                source_images=source_bytes_list,
                aspect_ratio=aspect_ratio,
            )
        else:
            img_bytes = self.codex_provider.edit(
                prompt=prompt,
                source_bytes=source_bytes_list if len(source_bytes_list) > 1 else source_bytes,
                mask_bytes=mask_bytes,
                size=size or "2048x1152",
                prefer_4k=prefer_4k,
                quality=quality,
                background=background,
                model=model or DEFAULT_IMAGE_MODEL,
            )

        extension, media_type = _image_storage_type(img_bytes)
        filename = f"edit-{job.task_id}{extension}"
        record = self.artifacts.create_from_bytes(
            project_id=job.project_id,
            filename=filename,
            data=img_bytes,
            media_type=media_type,
            metadata={
                "engine": engine,
                "model": model or (DEFAULT_GEMINI_MODEL if engine == "gemini" else DEFAULT_IMAGE_MODEL),
                "source_artifact_id": source_id,
                "reference_artifact_ids": ref_ids,
                "mask_artifact_id": mask_id,
                "prompt": prompt,
                "size": size,
                "quality": quality,
                "background": background,
            },
        )
        self.tasks.update_status(job.task_id, "running", artifact_id=record.artifact_id,
                                 phase="archive_pending", expected_status="running")

    def _execute_sr(self, job: QueuedJob) -> None:
        source_id = str(job.params.get("source_artifact_id") or "").strip()
        if not source_id:
            raise ValueError("source_artifact_id is required for image-sr")
        source_record = self.artifacts.get(source_id, job.project_id)
        source_path = self.artifacts.content_path(source_record)
        from .order_media import pin_inputs, derivative
        if job.params.get("order_inputs") and pin_inputs(self.artifacts, job.project_id, job.params) != job.params["order_inputs"]:
            raise ValueError("source_integrity_failed")
        scale = int(job.params.get("scale", 2))
        creativity = int(job.params.get("creativity", 2))
        seed = int(job.params.get("seed", 0))
        model_id = str(job.params.get("model") or self.sr_provider.default_model)
        request_id = str(job.params.get("request_id") or uuid.uuid4().hex)
        receipt_key = project_receipt_key(job.project_id, request_id)
        params_digest = internal_params_digest(
            source_artifact_id=source_id,
            scale=scale,
            creativity=creativity,
            engine=model_id,
            seed=seed,
        )

        grant = None
        target_bound = False
        post_ident: dict[str, Any] = {}
        reclaim_proof: dict[str, Any] | None = None
        settled = False
        sr_k8s: K8sApi | None = None
        sr_deployment = os.environ.get("IMAGE_SR_DEPLOYMENT_NAME", "image-sr").strip() or "image-sr"
        sr_namespace = os.environ.get("MOSS_GPU_NAMESPACE", "verdantflare-app").strip() or "verdantflare-app"
        if os.path.isfile("/var/run/secrets/kubernetes.io/serviceaccount/token"):
            sr_k8s = K8sApi(namespace=sr_namespace)

        if self.scheduler.enabled:
            hd = self.sr_provider.health_details()
            pre_ident = hd.get("runtime_identity") if isinstance(hd.get("runtime_identity"), dict) else {}
            pre_vis = pre_ident.get("visible_gpu_uuids")
            k8s_slots = 0 if hd.get("ok") else 1
            grant = self.scheduler.acquire_for_queue(
                consumer_kind="image-sr",
                task_id=job.task_id,
                stage_id="upscale",
                attempt_id=f"att-{job.task_id[:8]}-1",
                k8s_slots_required=k8s_slots,
                pod_uid=str(pre_ident.get("pod_uid") or ""),
                container_id=str(pre_ident.get("container_id") or ""),
                boot_id=str(pre_ident.get("boot_id") or ""),
                visible_gpu_uuids=pre_vis if isinstance(pre_vis, (list, tuple)) else None,
            )
            post_ident = dict(pre_ident)
            target_bound = bool(grant is not None and grant.is_target_bound)

        try:
            self.tasks.update_status(job.task_id, "running", phase="starting_gpu")
            hd = self.sr_provider.health_details()
            if not hd.get("ok") and sr_k8s is not None:
                sr_k8s.patch_scale(sr_deployment, 1)
                wait_deadline = time.monotonic() + float(os.environ.get("IMAGE_SR_STARTUP_TIMEOUT", "180") or "180")
                last_hb = time.monotonic()
                while time.monotonic() < wait_deadline:
                    hd = self.sr_provider.health_details()
                    if hd.get("ok"):
                        break
                    if grant is not None and (time.monotonic() - last_hb) >= 25.0:
                        try:
                            self.scheduler.heartbeat(grant, ttl_seconds=180)
                        except Exception:
                            pass
                        last_hb = time.monotonic()
                    time.sleep(2.0)
                if not hd.get("ok"):
                    raise RuntimeError("image-sr failed to become ready within startup timeout")

            if grant is not None:
                if isinstance(hd.get("runtime_identity"), dict):
                    post_ident = dict(hd["runtime_identity"])
                if not grant.is_target_bound or (post_ident.get("pod_uid") and post_ident.get("pod_uid") != grant.pod_uid):
                    self.scheduler.bind_target(grant, runtime_identity=post_ident)
                    target_bound = True

            self.tasks.update_status(job.task_id, "running", phase="upscaling")
            self.sr_provider.record_runtime_state("running")
            store_id = str(hd.get("receipt_store_id") or "") or None
            artifact_id = "art-" + hashlib.sha256(f"sr:{job.task_id}".encode()).hexdigest()[:16]
            filename = f"sr-{job.task_id}.png"
            out_dir = source_path.parent / "sr_outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / filename

            sr_resp = self.sr_provider.upscale(
                source_image_path=source_path,
                output_path=out_path,
                scale=scale,
                creativity=creativity,
                seed=seed,
                receipt_key=receipt_key,
                params_digest=params_digest,
                receipt_store_id=store_id,
                lease_headers=grant.headers() if grant is not None else None,
            )
            img_bytes = out_path.read_bytes()
            actual_sha = hashlib.sha256(img_bytes).hexdigest()
            expected_sha = str(sr_resp.get("output_sha256") or "")
            if expected_sha and actual_sha != expected_sha:
                raise RuntimeError("image-sr output sha256 mismatch")

            from PIL import Image
            import io
            with Image.open(io.BytesIO(img_bytes)) as scaled:
                scaled.load()
                dimensions = derivative(job.params, scaled.width, scaled.height)
            meta = {
                **dimensions,
                "engine": "image-sr",
                "model": model_id,
                "action": "upscale",
                "source_artifact_id": source_id,
                "scale": scale,
                "creativity": creativity,
                "seed": seed,
                "request_id": request_id,
                "receipt_key": receipt_key,
                "receipt_store_id": sr_resp.get("receipt_store_id") or store_id,
                "execution": sr_resp.get("execution") or {},
                "task_id": job.task_id,
            }
            record = self.artifacts.create_from_bytes(
                project_id=job.project_id,
                artifact_id=artifact_id,
                filename=filename,
                data=img_bytes,
                media_type="image/png",
                metadata=meta,
            )
            self.tasks.update_status(
                job.task_id,
                "running",
                artifact_id=record.artifact_id,
                phase="archive_pending", expected_status="running",
            )
        finally:
            if grant is not None:
                if target_bound:
                    reclaim_proof = self.sr_provider.reclaim_guard(
                        lease_id=grant.lease_id,
                        fencing_token=grant.fencing_token,
                        runtime_token=self.scheduler.token,
                    )
                    settled = bool(
                        isinstance(reclaim_proof, dict)
                        and reclaim_proof.get("reclaimed") is True
                        and reclaim_proof.get("worker_settled") is True
                    )
                    if sr_k8s is not None:
                        try:
                            sr_k8s.patch_scale(sr_deployment, 0)
                            self.sr_provider.record_runtime_state("idle", vram_mib=0)
                        except Exception:
                            pass
                try:
                    self.scheduler.release(
                        grant,
                        worker_settled=settled if target_bound else False,
                        runtime_identity=post_ident,
                        reclaim_mode=("warm_idle_settled" if (target_bound and settled) else "abort_unstarted"),
                        reclaim_proof=reclaim_proof,
                    )
                except Exception:
                    pass
