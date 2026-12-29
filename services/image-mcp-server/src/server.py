from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import hmac
import importlib.metadata
import json
import logging
import os
import re
import sqlite3
import time
import tomllib
import uuid
import httpx
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route

from .artifacts import ArtifactError, ArtifactNotFound, ArtifactStore, etag_matches
from .content_rating import ContentRatingError, ContentRatingStore, include_nsfw_from_headers
from .dashboard import (
    api_artifact_chunk_json,
    api_artifact_content,
    api_artifact_thumbnail,
    api_artifact_thumbnail_json,
    api_cleanup_tasks,
    api_create_task,
    api_delete_task,
    api_order_delivery,
    api_recover_order,
    api_get_task,
    api_list_tasks,
    api_query_tasks,
    api_task_content_rating,
    api_task_stats,
    api_update_task_title,
    api_upload_artifact,
    dashboard_page,
    expected_dashboard_tokens,
    internal_dashboard_asset,
    internal_dashboard_declaration,
    internal_dashboard_index,
)
from .sr_dashboard import (
    api_sr_create_task,
    api_sr_get_task,
    api_sr_list_tasks,
    api_sr_status,
    api_sr_upload,
    sr_page,
    sr_static_asset,
)
from .faceswap import archive_face_result, handle_faceswap, recover_face_request
from .media_input import public_schema
from .imports import LIMITS as IMPORT_LIMITS, ImportStore, UUID7
from .outputs import (
    OutputResolutionError,
    build_task_outputs,
    collect_ordered_output_specs,
    find_owning_task_for_artifact,
)
from .result_read import read_result
from .providers.codex import CodexProvider, CodexProviderError, DEFAULT_IMAGE_MODEL
from .providers.gemini import DEFAULT_GEMINI_MODEL, GeminiProvider, GeminiProviderError
from .providers.moss import DEFAULT_MOSS_MODEL
from .queue import TaskQueueManager
from .registry import EtcdRegistry
from .tasks import TaskAdmissionClosed, TaskConflict, TaskNotFound, TaskStore
from .upgrade_admission import internal_upgrade_drain
from .style_api import ImageServer, StyleAPI
from .channel_authority import CALLER, authorize, create_client as create_authority_client
from .providers.google_channel import GoogleChannel
from .providers.google_flow import DEFAULT_FLOW_MODEL, FlowChannel
from . import budget, photocraft_spec
from .providers.midjourney import ImageWeightError, MidjourneyChannel
from .providers.channel import ImageChannel
from .channel_discovery_client import ChannelDiscoveryClient

artifacts = ArtifactStore.from_environment()
tasks = TaskStore.from_environment()
ratings = ContentRatingStore(tasks.db_path, domain="image")
codex_provider = CodexProvider()
gemini_provider = GeminiProvider()
channel_client = httpx.Client(trust_env=False)
authority_client = create_authority_client()
google_url = os.environ.get('IMAGE_GOOGLE_CHANNEL_URL', '')
google_channel = GoogleChannel(google_url, os.environ.get('IMAGE_GOOGLE_CHANNEL_TOKEN', ''),
                               channel_client) if google_url else None
grok_url = os.environ.get('IMAGE_GROK_CHANNEL_URL', '')
grok_channel = ImageChannel(grok_url, os.environ.get('IMAGE_GROK_CHANNEL_TOKEN', ''),
                            channel_client) if grok_url else None
chatgpt_url = os.environ.get('IMAGE_CHATGPT_CHANNEL_URL', '')
chatgpt_channel = ImageChannel(chatgpt_url, os.environ.get('IMAGE_CHATGPT_CHANNEL_TOKEN', ''),
                               channel_client) if chatgpt_url else None
apimart_url = os.environ.get('IMAGE_APIMART_CHANNEL_URL', '')
apimart_channel = ImageChannel(apimart_url, os.environ.get('IMAGE_APIMART_CHANNEL_TOKEN', ''),
                               channel_client) if apimart_url else None
midjourney_url = os.environ.get("IMAGE_MIDJOURNEY_CHANNEL_URL", "")
midjourney_channel = MidjourneyChannel(midjourney_url, os.environ.get("IMAGE_MIDJOURNEY_CHANNEL_TOKEN", ""),
                                       create_authority_client(timeout=120.0)) if midjourney_url else None
flow_url = os.environ.get("IMAGE_GOOGLE_FLOW_CHANNEL_URL", "")
flow_channel = FlowChannel(flow_url, os.environ.get("IMAGE_GOOGLE_FLOW_CHANNEL_TOKEN", ""),
                           create_authority_client(timeout=120.0)) if flow_url else None
channel_discovery = ChannelDiscoveryClient.from_environment()
queue_manager = TaskQueueManager(
    tasks=tasks,
    artifacts=artifacts,
    codex_provider=codex_provider,
    gemini_provider=gemini_provider,
    google_channel=google_channel,
    flow_channel=flow_channel,
    midjourney_channel=midjourney_channel,
    grok_channel=grok_channel,
    chatgpt_channel=chatgpt_channel,
    apimart_channel=apimart_channel,
    channel_directory=channel_discovery.directory if channel_discovery else None,
    google_authorize=lambda project_id, authority=None, *, require_write=True: authorize(
        authority_client, project_id, authority, require_write=require_write
    ),
)

mcp = ImageServer("VerdantFlare Image")

IMAGE_TOOLS_SCHEMA = [
    budget.SCHEMA,
    {
        "name": "image.create",
        "description": "Create an asynchronous image generation task using Codex (GPT Image 2.6), Gemini, Grok, MOSS-Image, or published ComfyUI local workflow APIs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Target scene, materials, focal detail and constraints. For natural photographic rendering, describe detail at the intended scale; preserve required texture and style. Avoid unrelated grain, repeated microtexture or sharpening halos only where unwanted. No automatic quality suffix is added."},
                "engine": {"type": "string", "enum": ["codex", "gemini", "google-flow", "grok", "apimart", "midjourney", "moss-image", "comfyui"], "default": "codex"},
                "model": {
                    "type": "string",
                    "description": "Model identifier, e.g. gpt-image-2.6-sunburst, gpt-image-2.6-flare, gemini-nano-banana-3, nano3 (google-flow), midjourney-v9, midjourney-v8.2, midjourney-niji-8",
                },
                "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "2:3", "3:2"], "default": "16:9"},
                "resolution": {"type": "string", "enum": ["1k", "2k", "4k"], "description": "Omit for Google Flow"},
                "quality": {"type": "string", "description": "Engine-specific; omit for Grok"},
                "background": {"type": "string", "enum": ["auto", "transparent", "opaque"], "default": "auto"},
                "instructions": {"type": "string", "description": "Optional instructions for prompt interpreter; not a visual quality or negative-prompt control. Put visual targets and preservation constraints in prompt."},
                "source_artifact_id": {"type": "string", "description": "Optional primary reference image artifact ID"},
                "reference_artifact_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional reference image artifact IDs (up to 6 for Gemini multimodal reference, 1 for MOSS-Image Qwen3.5-9B vision reference)",
                },
                "face_reference_artifact_id": {
                    "type": "string",
                    "description": "Optional identity/visual reference artifact ID for MOSS-Image Qwen3.5-9B vision conditioning",
                },
                "source_identity_artifact_id": {
                    "type": "string",
                    "description": "Alias for face_reference_artifact_id",
                },
                "identity_strength": {"type": "number", "default": 0.95, "description": "Face identity fusion strength [0.5, 1.0] (moss-image)"},
                "restore_face": {"type": "boolean", "default": True, "description": "Preserve face restoration metadata flag (moss-image)"},
                "restoration_fidelity": {"type": "number", "default": 0.85, "description": "Face restoration fidelity [0.0, 1.0] (moss-image)"},
                "target_face_index": {"type": "integer", "default": 0, "description": "Target face index sorted by largest area (moss-image)"},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt for moss-image only; not a shared channel control. Preserve intentional material texture, grain and wear."},
                "width": {"type": "integer", "description": "Pixel width, multiple of 16 (moss-image)"},
                "height": {"type": "integer", "description": "Pixel height, multiple of 16 (moss-image)"},
                "steps": {"type": "integer", "description": "Sampling steps (default 50 for moss-image)"},
                "cfg_scale": {"type": "number", "description": "Guidance scale (default 3.0 for moss-image)"},
                "sampler": {"type": "string", "description": "Sampler name (default euler for moss-image)"},
                "scheduler": {"type": "string", "description": "Scheduler name (default simple for moss-image)"},
                "shift": {"type": "number", "description": "ModelSamplingFlux/AuraFlow shift (default 5.0 for moss-image)"},
                "skip_single_layers": {"type": "string", "description": "SkipLayerGuidanceDiTSimple single_layers (default '22' for moss-image)"},
                "seed": {"type": "integer", "description": "Random seed (moss-image / comfyui / apimart)"},
                "speed": {"type": "string", "enum": ["fast", "relax", "turbo"], "description": "Optional Midjourney speed override (fast | relax | turbo); omit to let the server/channel decide"},
                "stylize": {"type": "integer", "description": "Midjourney --stylize [0, 1000] (apimart)"},
                "chaos": {"type": "integer", "description": "Midjourney --chaos [0, 100] (apimart)"},
                "weird": {"type": "integer", "description": "Midjourney --weird [0, 3000] (apimart)"},
                "style_references": {"type":"array","minItems":1,"maxItems":4,"items":{"type":"object","additionalProperties":False,"required":["artifact_id","weight"],"properties":{"artifact_id":{"type":"string","pattern":"^art-[0-9a-f]{16}$"},"weight":{"type":"integer","minimum":1,"maximum":100}}}},
            "sref": {"type": "string", "description": "Midjourney --sref HTTPS URL, numeric style code, or 'random' (apimart)"},
                "iw": {"type": "number", "minimum": 0, "maximum": 3, "description": "Image weight for midjourney V9 generation with image prompts (default 1), or APIMart (Niji 8 maximum 2)"},
                "sw": {"type": "integer", "description": "Midjourney --sw [0, 1000] style weight (apimart)"},
                "cref": {"type": "string", "description": "Midjourney --cref HTTPS character reference URL (apimart, non-Niji 8)"},
                "cw": {"type": "integer", "description": "Midjourney --cw [0, 100] character weight (apimart, non-Niji 8)"},
                "personalize": {"type": "string", "description": "Midjourney moodboard/personalization code(s) (apimart)"},
                "hd": {"type": "boolean", "description": "Midjourney native HD output for v9 / v8.2 / Niji 8 (apimart / midjourney)"},
                "raw": {"type": "boolean", "description": "Midjourney --raw mode for v9 / v8.2 / Niji 8 (apimart / midjourney)"},
                "thinking": {"type": "boolean", "description": "Midjourney V9 --thinking reasoning mode (apimart / midjourney, midjourney-v9 only)"},
                "upscale": {"type": "string", "description": "Optional upscale mode (2k/4k for google-flow; true/2k for apimart)"},
                "upscale_index": {"type": "integer", "description": "Midjourney upscale quadrant 1-4 (apimart, default 1)"},
                "denoise": {"type": "number", "description": "Denoise strength (comfyui)"},
                "workflow_params": {"type": "object", "description": "Optional exposed_inputs parameter map for published ComfyUI workflow APIs"},
                "layout": {"type": "object", "description": "Experimental JSON layout (abs_centralized yxyx, <=32 items, moss-image)"},
                "project_id": {"type": "string", "description": "Project ID"},
                "idempotency_key": {"type": "string", "description": "Unique idempotency key"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 180, "default": 0},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "image.edit",
        "description": "Edit an existing reference image with multimodal prompt directives.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "moss_mode": {"type": "string", "enum": ["semantic", "edit"], "description": "MOSS only: explicit latent scene edit; absent keeps legacy behavior"},
                "source_artifact_id": {"type": "string", "description": "Base image artifact ID"},
                "prompt": {"type": "string", "description": "Editing target, affected region and preservation constraints. For texture cleanup, retain identity, real material detail, scene state, lighting and intentional grain. Ordinary image editing does not guarantee unchanged pixels outside the target."},
                "reference_artifact_ids": {"type": "array", "items": {"type": "string"}},
                "mask_artifact_id": {"type": "string"},
                "edit_add": {"type": "boolean", "description": "MJ membership V8.2: attach one reference as an Edit image"},
                "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "2:3", "3:2"]},
                "resolution": {"type": "string", "enum": ["1k", "2k", "4k"], "description": "Target resolution (1k/2k for Grok and MOSS-Image; 2k/4k for Codex)"},
                "engine": {"type": "string", "enum": ["codex", "gemini", "google-flow", "grok", "apimart", "midjourney", "moss-image", "comfyui"], "default": "codex"},
                "model": {"type": "string"},
                "denoise": {"type": "number"},
                "workflow_params": {"type": "object"},
                "quality": {"type": "string", "description": "Engine-specific; omit for Grok"},
                "background": {"type": "string", "default": "auto"},
                "negative_prompt": {"type": "string", "description": "Negative prompt (apimart --no)"},
                "seed": {"type": "integer", "description": "Random seed (apimart)"},
                "speed": {"type": "string", "enum": ["fast", "relax", "turbo"], "description": "Optional Midjourney speed override (fast | relax | turbo); omit to let the server/channel decide"},
                "stylize": {"type": "integer", "description": "Midjourney --stylize [0, 1000] (apimart)"},
                "chaos": {"type": "integer", "description": "Midjourney --chaos [0, 100] (apimart)"},
                "weird": {"type": "integer", "description": "Midjourney --weird [0, 3000] (apimart)"},
                "style_references": {"type":"array","minItems":1,"maxItems":4,"items":{"type":"object","additionalProperties":False,"required":["artifact_id","weight"],"properties":{"artifact_id":{"type":"string","pattern":"^art-[0-9a-f]{16}$"},"weight":{"type":"integer","minimum":1,"maximum":100}}}},
            "sref": {"type": "string", "description": "Midjourney --sref URL, numeric code, or 'random' (apimart)"},
                "iw": {"type": "number", "minimum": 0, "maximum": 3, "description": "APIMart image weight, Niji 8 maximum 2"},
                "sw": {"type": "integer", "description": "Midjourney --sw [0, 1000] style weight (apimart)"},
                "cref": {"type": "string", "description": "Midjourney --cref HTTPS URL (apimart, non-Niji 8)"},
                "cw": {"type": "integer", "description": "Midjourney --cw [0, 100] (apimart, non-Niji 8)"},
                "personalize": {"type": "string", "description": "Midjourney moodboard/personalization code(s) (apimart)"},
                "hd": {"type": "boolean", "description": "Midjourney native HD edit for v8.2 / Niji 8 (apimart)"},
                "raw": {"type": "boolean", "description": "Midjourney --raw mode for v8.2 / Niji 8 (apimart)"},
                "upscale": {"type": "string", "description": "Optional upscale mode (2k/4k for google-flow; true/2k for apimart)"},
                "upscale_index": {"type": "integer", "description": "Midjourney upscale quadrant 1-4 (apimart, default 1)"},
                "project_id": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["source_artifact_id", "prompt"],
        },
    },
    {
        "name": "image.inpaint",
        "description": "Inpaint a specified area using a mask artifact.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_artifact_id": {"type": "string", "description": "Base image artifact ID"},
                "mask_artifact_id": {"type": "string", "description": "Mask image artifact ID"},
                "prompt": {"type": "string", "description": "Describe the masked change and material scale; preserve required texture, lighting and scene state. Inspect mask boundaries and surrounding detail after generation."},
                "reference_artifact_ids": {"type": "array", "items": {"type": "string"}},
                "engine": {"type": "string", "enum": ["codex", "gemini", "grok", "comfyui", "midjourney"], "default": "codex"},
                "model": {"type": "string"},
                "denoise": {"type": "number"},
                "workflow_params": {"type": "object"},
                "background": {"type": "string", "default": "auto"},
                "project_id": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["source_artifact_id", "mask_artifact_id", "prompt"],
        },
    },
    {
        "name": "image.faceswap_status",
        "description": "Query and recover the original face-fusion request without submitting it again.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "string"}, "request_id": {"type": "string"}},
            "required": ["project_id", "request_id"],
        },
    },
    {
        "name": "image.faceswap",
        "description": "Swap face identity onto a target image with optional enhancement.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_artifact_id": {"type": "string", "description": "Target image artifact ID"},
                "source_identity_artifact_id": {"type": "string", "description": "Source identity artifact ID"},
                "identity_strength": {"type": "number", "default": 0.95},
                "restore_face": {"type": "boolean", "default": True},
                "restoration_fidelity": {"type": "number", "default": 0.85},
                "project_id": {"type": "string"},
                "target_face_index": {"type": "integer", "default": 0},
                "request_id": {"type": "string", "pattern": "^[0-9a-f]{32}$", "description": "Optional stable original request ID; requires project_id."},
            },
            "required": ["target_artifact_id", "source_identity_artifact_id"],
        },
    },
    {
        "name": "image.upscale",
        "description": "Upscale (2x/4x) or native-resolution enhance (1x) an image artifact using self-hosted Kandinsky-ImageSR-2.0.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "Project ID"},
                "source_artifact_id": {"type": "string", "description": "Source image artifact ID"},
                "scale": {"type": "integer", "enum": [1, 2, 4], "default": 2, "description": "Upscale factor: 1 (native enhance), 2, or 4"},
                "creativity": {"type": "integer", "minimum": 0, "maximum": 8, "default": 2, "description": "Texture generation creativity (0-8, default 2 for faithful identity)"},
                "engine": {"type": "string", "default": "kandinsky-imagesr-2.0", "description": "Super-resolution engine"},
                "seed": {"type": "integer", "minimum": 0, "description": "Optional deterministic seed"},
                "request_id": {"type": "string", "pattern": "^[0-9a-f]{32}$", "description": "Optional 32-hex idempotency request ID"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 180, "default": 0, "description": "Optional seconds (0-180) to wait for completion"},
            },
            "required": ["project_id", "source_artifact_id"],
        },
    },
    {
        "name": "image.status",
        "description": "Read a task by ID, or recover your submission by project_id and idempotency_key without submitting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Task ID"},
                "project_id": {"type": "string", "minLength": 1},
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 128},
            },
            "oneOf": [
                {"required": ["task_id"], "not": {"anyOf": [{"required": ["project_id"]}, {"required": ["idempotency_key"]}]}},
                {"required": ["project_id", "idempotency_key"], "not": {"required": ["task_id"]}},
            ],
        },
    },
    {
        "name": "image.wait",
        "description": "Long-poll until an image task reaches a terminal state (or needs_attention) and return merged status and result.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Task ID"},
                "timeout_seconds": {
                    "type": "number",
                    "description": "Maximum seconds to wait before returning current status (0-120, default 90).",
                    "default": 90,
                },
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "image.archive_for_video",
        "description": "Archive one selected MOSS result for same-project video use. Requires write access.",
        "inputSchema": {
            "type": "object", "additionalProperties": False,
            "properties": {"project_id": {"type": "string"}, "task_id": {"type": "string"},
                           "expected_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
            "required": ["project_id", "task_id", "expected_sha256"],
        },
    },
    {
        "name": "image.result",
        "description": "Retrieve final generated image artifact and download path for a completed task.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Task ID"},
            },
            "required": ["task_id"],
        },
    },
]

for tool in IMAGE_TOOLS_SCHEMA:
    if tool['name'] == 'image.result':
        tool["inputSchema"]["properties"].update({
            "execution_proof_only": {"type": "boolean", "default": False},
            "original": {"type": "boolean", "default": False},
            "output_index": {"type": "integer", "minimum": 0},
            "turn": {"type": "integer", "minimum": 1},
        })
    if tool['name'] in {'image.create', 'image.generate', 'image.edit', 'image.inpaint'}:
        tool['inputSchema']['properties'].update({
            'channel_account_id': {'type': 'string', 'description': 'Channel account for the selected engine; omitted uses explicit default'},
            'wait_seconds': {'type': 'number', 'description': 'Optional seconds (0-120) to wait for task completion before returning; 0 returns immediately.'},
        })
    if tool['name'] in {'image.create', 'image.generate', 'image.edit'}:
        tool['inputSchema']['properties'].update({
            'session_id': {'type': 'string', 'description': 'Optional ChatGPT session ID to lock account and chain context across turns.'},
            'continue_from_task_id': {'type': 'string', 'description': 'Optional previous task ID whose session_id should be reused.'},
            'session_mode': {'type': 'string', 'enum': ['auto', 'ws_native', 'history_replay'], 'description': 'ChatGPT session chaining mode (default auto).'},
            'allow_multi_image': {'type': 'boolean', 'description': 'Allow unpacking multiple images returned in a single ChatGPT turn.'},
        })

IMAGE_TOOLS_SCHEMA.append(
    {
        "name": "image.create_set",
        "description": "Sequentially generate a coherent set of 1-12 images within a shared ChatGPT session context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "Project ID"},
                "prompts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 12,
                    "description": "Ordered list of 1-12 prompts generated sequentially in the same session.",
                },
                "idempotency_key": {"type": "string", "description": "Base idempotency key; per-turn keys append -01, -02, ..."},
                "session_id": {"type": "string", "description": "Optional explicit ChatGPT session ID to start or resume."},
                "session_mode": {"type": "string", "enum": ["auto", "ws_native", "history_replay"], "default": "auto"},
                "engine": {"type": "string", "enum": ["codex"], "default": "codex"},
                "model": {"type": "string", "description": "Optional Codex model ID (e.g. gpt-image-2.6-sunburst)."},
                "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "2:3", "3:2"], "default": "16:9"},
                "resolution": {"type": "string", "enum": ["1k", "2k", "4k"]},
                "quality": {"type": "string"},
                "background": {"type": "string", "enum": ["auto", "transparent", "opaque"], "default": "auto"},
                "instructions": {"type": "string"},
                "reference_artifact_ids": {"type": "array", "items": {"type": "string"}},
                "channel_account_id": {"type": "string"},
                "per_image_timeout_seconds": {"type": "number", "default": 240.0},
            },
            "required": ["project_id", "prompts"],
        },
    }
)

IMAGE_TOOLS_SCHEMA.append(
    {
        "name": "image.rate_content",
        "description": "Record content rating (general or nsfw) for an image artifact or task version. Add-only; cannot clear an existing nsfw rating.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "version_id": {"type": "string", "description": "Target artifact_id or task_id"},
                "rating": {"type": "string", "enum": ["general", "nsfw"], "description": "Content rating"},
                "reason": {"type": "string", "description": "Reason for rating"},
                "rubric_version": {"type": "string", "default": "v1.0", "description": "Rubric version"},
                "project_id": {"type": "string", "description": "Optional project_id for cross-project isolation check"},
            },
            "required": ["version_id", "rating", "reason"],
        },
    }
)
IMAGE_TOOLS_SCHEMA.append({"name": "image.capabilities", "description": "Read image engines and configured adapter limits without generating media.",
                           "inputSchema": {"type": "object", "properties": {}}})
IMAGE_TOOLS_SCHEMA.append(
    {
        "name": "image.cancel",
        "description": "Cancel a queued or running image generation task.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Task ID"},
                "project_id": {"type": "string", "description": "Optional Project ID"},
            },
            "required": ["task_id"],
        },
    }
)
IMAGE_TOOLS_SCHEMA.append({
    "name": "image.list",
    "description": "List authorized tasks or grouped orders. Filter on the complete order before pagination.",
    "inputSchema": {"type": "object", "properties": {
        "project_id": {"type": "string"}, "engine": {"type": "string"}, "status": {"type": "string"},
        "view": {"type": "string", "enum": ["tasks", "orders"], "default": "tasks"},
        "order_filter": {"type": "string", "enum": ["partial", "collection_failed", "mismatch"]},
        "limit": {"type": "integer", "minimum": 1}, "offset": {"type": "integer", "minimum": 0},
    }},
})
IMAGE_TOOLS_SCHEMA.append({
    "name": "image.import", "description": "Bind an authorized Station image by fixed ID.",
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {"project_id": {"type": "string"},
                                   "artifact_id": {"type": "string", "pattern": "^vfa1_" + UUID7.pattern + "$"},
                                   "purpose": {"type": "string", "enum": ["reference", "source", "mask", "style"]}},
                    "required": ["project_id", "artifact_id", "purpose"]},
})

IMAGE_TOOLS_SCHEMA.append({
    "name": "image.import_delete", "description": "Revoke a legacy TryOn import in the authorized project.",
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {k: {"type": "string"} for k in
                                   ("project_id", "import_id", "idempotency_key", "sha256", "source_version_id")},
                    "required": ["project_id"],
                    "oneOf": [{"required": ["import_id"]},
                              {"required": ["idempotency_key", "sha256", "source_version_id"]}]},
})

_SERVICE_SEMVER_RE = re.compile(
    r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_DEFAULT_PYPROJECT_PATH = Path(__file__).resolve().parents[1] / "pyproject.toml"
_PACKAGE_DIST_NAME = "verdantflare-image-mcp-server"


def _normalize_service_version(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned or not _SERVICE_SEMVER_RE.fullmatch(cleaned):
        raise ValueError("invalid_service_version")
    return cleaned if cleaned.startswith("v") else f"v{cleaned}"


def resolve_service_version(
    env: Mapping[str, str] | None = None,
    *,
    pyproject_path: Path | None = None,
) -> str:
    effective_env = os.environ if env is None else env
    injected = str(effective_env.get("IMAGE_MCP_SERVICE_VERSION") or "").strip()
    if injected:
        return _normalize_service_version(injected)

    target_pyproject = _DEFAULT_PYPROJECT_PATH if pyproject_path is None else pyproject_path
    if target_pyproject.is_file():
        parsed = tomllib.loads(target_pyproject.read_text(encoding="utf-8"))
        project_ver = str((parsed.get("project") or {}).get("version") or "").strip()
        if project_ver:
            return _normalize_service_version(project_ver)

    dist_ver = importlib.metadata.version(_PACKAGE_DIST_NAME)
    return _normalize_service_version(dist_ver)


SERVICE_VERSION = resolve_service_version()
style_api = StyleAPI(tasks, artifacts, authority_client)
style_api.register(mcp, IMAGE_TOOLS_SCHEMA)
for tool in IMAGE_TOOLS_SCHEMA:
    tool["inputSchema"] = public_schema(tool["name"], tool["inputSchema"])
registry = EtcdRegistry(domain="image", tools=IMAGE_TOOLS_SCHEMA, version=SERVICE_VERSION)


def _channel_for_engine(engine: str):
    return {"google-flow": queue_manager.flow_channel, "gemini": queue_manager.google_channel,
            "grok": queue_manager.grok_channel,
            "codex": queue_manager.chatgpt_channel,
            "midjourney": queue_manager.midjourney_channel,
            "apimart": queue_manager.apimart_channel}.get(engine.lower())


def _result(value: dict[str, Any], *, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(value, ensure_ascii=False))],
        structuredContent=value,
        isError=is_error,
    )


def _default_model(engine: str, action: str) -> str:
    if engine.lower() == "grok":
        return queue_manager.grok_provider.model
    return {
        "google-flow": DEFAULT_FLOW_MODEL, "codex": DEFAULT_IMAGE_MODEL, "gemini": DEFAULT_GEMINI_MODEL,
        "apimart": "midjourney-v9" if action == "inpaint" else "midjourney-v8.2",
        "midjourney": "midjourney-v9" if action == "generate" else "midjourney-v8.2",
        "moss-image": "" if action == "inpaint" else DEFAULT_MOSS_MODEL,
    }.get(engine.lower(), "")


def _infer_engine_from_model(engine: str, model: str | None) -> str:
    raw_engine = (engine or "codex").strip()
    if raw_engine != "codex" or not model:
        return raw_engine
    m = str(model).strip()
    ml = m.lower()
    if m in ("midjourney-v9", "midjourney-v8.2", "midjourney-niji-8"):
        return "apimart"
    if m.startswith("comfyui:"):
        return "comfyui"
    if ml in ("moss-image", "moss-image-sft", DEFAULT_MOSS_MODEL.lower()):
        return "moss-image"
    if ml.startswith("grok"):
        return "grok"
    if ml == DEFAULT_FLOW_MODEL:
        return "google-flow"
    if ml.startswith("gemini") or ml in ("nano2", "nano2.1", "nano21", "nano-pro"):
        return "gemini"
    return raw_engine


_STOPPED_CHANNEL_CODES = frozenset({
    "channel_discovery_unavailable",
    "channel_unavailable",
    "channel_disabled",
    "channel_not_configured",
})


def _channel_stopped_result(engine: str, reason_code: str) -> types.CallToolResult:
    return _result(
        {
            "status": "failed",
            "code": "channel_unavailable",
            "error_code": "APP_STOPPED",
            "channel": engine,
            "error": {
                "code": "channel_unavailable",
                "error_code": "APP_STOPPED",
                "reason_code": reason_code,
                "message": f"Channel '{engine}' is stopped or unavailable for new submissions (APP_STOPPED).",
                "retryable": False,
            },
        },
        is_error=True,
    )


def _verify_operator_result(result, project, request_id, actor, tool):
    from .imports import SHA256, UUID7
    from .providers.comfyui import new_uuid7

    app_id = {"imagesr.upscale": "image-sr", "facefusion.swap": "image-face-fusion"}[tool]
    receipt = result.get("station_receipt")
    fixed = result.get("artifact_id")
    digest = result.get("sha256")
    size = result.get("size_bytes")
    if (not project or result.get("project_id") != project or result.get("request_id") != request_id
            or result.get("tool") != tool or result.get("operator_app_id") != app_id
            or not isinstance(result.get("task_id"), str) or not result["task_id"].startswith(app_id + "-")
            or result.get("status") not in {"succeeded", "completed"} or not isinstance(receipt, dict)
            or not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])
            or not isinstance(digest, str) or not SHA256.fullmatch(digest)
            or type(size) is not int or size <= 0 or result.get("media_type") != "image/png"
            or receipt != {"artifact_id": fixed, "sha256": digest, "size": size}):
        raise ValueError("invalid_operator_receipt")
    base = os.environ.get("IMAGE_ARTIFACT_SERVICE_URL", "").rstrip("/")
    token = os.environ.get("IMAGE_ARTIFACT_SERVICE_TOKEN")
    if not base or not token or not actor:
        raise ValueError("station_unavailable")
    user = authorize(authority_client, project, actor)
    response = authority_client.post(
        base + "/v2/artifacts/media/resolve", follow_redirects=False, timeout=45,
        headers={"Authorization": "Bearer " + token, "X-User-Id": user["user_id"],
                 "X-Organization-Id": user["organization_id"], "X-Project-Id": project,
                 "X-Request-Id": new_uuid7()}, json={"project_id": project, "artifact_id": fixed})
    version = response.raise_for_status().json()
    source = version.get("source") if isinstance(version, dict) else None
    if (not isinstance(source, dict) or source.get("project_id") != project
            or source.get("kind") != "task_output" or source.get("service_id") != "image"
            or source.get("run_id") != result["task_id"] or not UUID7.fullmatch(str(source.get("task_id")))
            or version.get("version_id") != fixed[5:] or version.get("sha256") != digest
            or version.get("size") != size or version.get("mime") != "image/png"
            or version.get("created_by") != user["user_id"] or version.get("organization_id") != user["organization_id"]
            or not all(UUID7.fullmatch(str(version.get(k))) for k in ("store_id", "artifact_id"))):
        raise ValueError("invalid_operator_receipt")


async def _forward_to_operator_mcp(
    operator_mcp_url: str,
    canonical_tool: str,
    arguments: dict[str, Any],
    *,
    project_id: str | None = None,
    request_id: str | None = None,
) -> types.CallToolResult:
    """D4 controlled forwarding alias helper: forwards to independent operator MCP without local queue or GPU lease."""
    import urllib.error
    import urllib.request
    from .channel_authority import CALLER

    effective_request_id = (request_id or "").strip() or uuid.uuid4().hex
    rpc_payload = json.dumps({
        "jsonrpc": "2.0",
        "id": effective_request_id,
        "method": "tools/call",
        "params": {
            "name": canonical_tool,
            "arguments": arguments,
        },
    }).encode("utf-8")

    headers: dict[str, str] = {"Content-Type": "application/json", "X-Request-Id": effective_request_id}
    if project_id:
        headers["X-Project-Id"] = project_id
    caller = CALLER.get()
    if isinstance(caller, dict):
        if caller.get("user_id"):
            headers["X-User-Id"] = str(caller["user_id"])
        if caller.get("organization_id"):
            headers["X-Organization-Id"] = str(caller["organization_id"])

    def _post_rpc() -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            operator_mcp_url,
            data=rpc_payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw_err)
            except Exception:
                return exc.code, {"error": {"code": "APP_STOPPED" if exc.code in (409, 503) else "OPERATOR_ERROR", "message": raw_err or "APP_STOPPED"}}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return 409, {
                "error": {
                    "code": "APP_STOPPED",
                    "message": f"APP_STOPPED: operator endpoint unavailable ({exc})",
                }
            }

    status_code, body = await asyncio.to_thread(_post_rpc)
    raw_result = body.get("result")
    call_is_error = False
    structured: dict[str, Any] = {}
    if isinstance(raw_result, dict):
        call_is_error = bool(raw_result.get("isError") is True)
        if isinstance(raw_result.get("structuredContent"), dict):
            structured = dict(raw_result["structuredContent"])
        elif "content" not in raw_result:
            structured = dict(raw_result)

    if status_code >= 400 or "error" in body or call_is_error or structured.get("status") == "failed":
        err_obj = body.get("error") or structured.get("error")
        err_msg = ""
        err_code = ""
        if isinstance(err_obj, dict):
            err_msg = str(err_obj.get("message") or "")
            raw_c = err_obj.get("code")
            if isinstance(raw_c, str) and raw_c:
                err_code = raw_c
        elif err_obj:
            err_msg = str(err_obj)
        if not err_code:
            err_code = str(structured.get("error_code") or structured.get("code") or "")
        if not err_msg:
            err_msg = err_code or f"operator error ({status_code})"
        if "APP_STOPPED" in err_msg or "APP_STOPPED" in err_code:
            err_code = "APP_STOPPED"
        elif not err_code:
            err_code = "OPERATOR_ERROR"
        return _result(
            {
                "status": "failed",
                "code": err_code,
                "error": err_msg,
                "error_code": err_code,
                "deprecated_alias": True,
                "canonical_tool": canonical_tool,
            },
            is_error=True,
        )
    if canonical_tool == "facefusion.swap" and structured.get("status") in {"queued", "running", "pending"}:
        if (body.get("id") != effective_request_id or structured.get("request_id") != effective_request_id
                or structured.get("project_id", project_id) != project_id):
            return _result({"status": "failed", "code": "ARCHIVE_UNAVAILABLE",
                            "request_id": effective_request_id}, is_error=True)
        structured = {k: structured[k] for k in ("status", "request_id", "task_id") if k in structured}
    else:
        try:
            if body.get("id") != effective_request_id or body.get("jsonrpc") != "2.0":
                raise ValueError("invalid_operator_response")
            await asyncio.to_thread(_verify_operator_result, structured, project_id,
                                    effective_request_id, caller, canonical_tool)
        except (ValueError, httpx.HTTPError):
            return _result({"status": "failed", "code": "ARCHIVE_UNAVAILABLE", "retryable": True,
                            "request_id": effective_request_id}, is_error=True)
    structured["deprecated_alias"] = True
    structured["canonical_tool"] = canonical_tool
    return _result(structured)


def _maintenance_response(tool):
    @functools.wraps(tool)
    async def call(*args, **kwargs):
        try:
            return await tool(*args, **kwargs)
        except TaskAdmissionClosed as exc:
            return _result({"error": {"code": str(exc), "retryable": True}}, is_error=True)

    return call


_order_turn = contextvars.ContextVar("image_order_turn", default=None)
_admitted_batch = contextvars.ContextVar("image_admitted_batch", default=None)
_sync_executions: set[asyncio.Task] = set()


async def _submit_task(project_id, idempotency_key, engine, model, action, params, *, batch_id=None):
    async def persist_and_enqueue():
        task = await asyncio.to_thread(
            tasks.create, project_id, idempotency_key, engine, params, model, batch_id=batch_id,
        )
        if task.status == "queued" and not budget.obsolete(task.request_params):
            await queue_manager.enqueue(task.task_id, project_id, engine, action, params)
        return task

    # Once the durable insert starts, a disconnected client cannot leave the
    # queued task without its worker notification.
    return await _finish_after_disconnect(persist_and_enqueue())


async def _finish_after_disconnect(work):
    execution = asyncio.create_task(work)
    _sync_executions.add(execution)
    execution.add_done_callback(_sync_executions.discard)
    try:
        return await asyncio.shield(execution)
    except asyncio.CancelledError:
        execution.add_done_callback(lambda task: None if task.cancelled() else task.exception())
        raise


def _track_batch(tool):
    @functools.wraps(tool)
    async def call(*args, **kwargs):
        store = tasks
        activity = store.begin_activity("batch")
        token = _admitted_batch.set(activity)
        try:
            return await tool(*args, **kwargs)
        finally:
            _admitted_batch.reset(token)
            store.finish_activity(activity)

    return call


@mcp.tool(name="image.budget")
async def image_budget(tool: str, arguments: dict[str, Any]) -> types.CallToolResult:
    """Estimate native costs without creating a job or reserving funds.

    For TryOn edit pricing only, image.edit accepts project_id, engine, model
    and reference_count (1-4, excluding the source) instead of media and text.
    """
    if tool in photocraft_spec.OUTPUTS:
        result = await asyncio.to_thread(photocraft_spec.quote, authority_client, CALLER.get(), tool, arguments)
        return _result(result, is_error="error" in result)
    schema = next((entry["inputSchema"] for entry in IMAGE_TOOLS_SCHEMA if entry["name"] == tool), None)
    if schema is None:
        schema = next((t.input_schema for t in await mcp.list_tools() if t.name == tool), None)
    def quote_access(project, authority=None, *, require_write=True):
        return authorize(authority_client, project, authority, require_write=require_write, quote=True)

    write = tool in budget.TOOLS or tool in {
        "image.import", "image.import_delete", "image.cancel", "image.rate_content", "image.archive_for_video"}
    result = await asyncio.to_thread(
        budget.estimate, tool, arguments, schema,
        lambda project: quote_access(project, require_write=write),
        _infer_engine_from_model, _default_model, _channel_for_engine,
        lambda params, project: queue_manager.comfyui_provider.quote(
            params, project, queue_manager.artifacts, quote_access),
        artifact_root=artifacts.root_dir, queue=queue_manager)
    return _result(result, is_error="error" in result)


@mcp.tool(name="image.capabilities")
def image_capabilities() -> types.CallToolResult:
    caps = queue_manager.capabilities(allow_stale=True)
    from .tryon_inputs import configured
    from .muse import catalog_notices
    return _result({**caps, "catalog_notices": catalog_notices(caps), "import": IMPORT_LIMITS, "service_version": SERVICE_VERSION,
                    "tryon_private_photo": configured()})


imports = ImportStore(artifacts)


def _resolve_inputs(project, ids):
    actor = authorize(authority_client, project)

    def recheck():
        if authorize(authority_client, project) != actor:
            raise ValueError("project_access_denied")

    bindings = {}
    for fixed in ids:
        bound = imports.bind_station(authority_client, actor, recheck, project, None, None, fixed)
        bindings[fixed] = bound["artifact"]["artifact_id"]
    return bindings



mcp.resolve_inputs = _resolve_inputs
# Stable error codes only; validator text never carries storage paths.
_IMPORT_ERRORS = {
    "project_access_denied": ("PERMISSION_DENIED", False),
    "verified_studio_identity_required": ("PERMISSION_DENIED", False),
    "project_authorization_unavailable": ("project_authorization_unavailable", True),
    "project_authorization_not_configured": ("project_authorization_unavailable", False),
    "import_incomplete": ("import_incomplete", True),
    "import_cleanup_unavailable": ("import_cleanup_unavailable", True),
}


def _import_call(project_id: str, operation) -> types.CallToolResult:
    try:
        authorize(authority_client, project_id)
        return _result(operation())
    except (ValueError, ArtifactError) as exc:
        raw = str(exc)
        code, retryable = _IMPORT_ERRORS.get(raw, (raw if raw.isidentifier() and raw.islower() else "import_validation_failed", False))
        result = _result({"error": {"code": code, "retryable": retryable}})
        result.is_error = True
        return result


@mcp.tool(name="image.import_delete")
def image_import_delete(project_id: str, import_id: str | None = None, idempotency_key: str | None = None,
                        sha256: str | None = None, source_version_id: str | None = None) -> types.CallToolResult:
    """Revoke only an existing TryOn import by ID or exact original journal evidence."""
    return _import_call(project_id, lambda: imports.delete_tryon(
        project_id, import_id, idempotency_key, sha256, source_version_id))


@mcp.tool(name="image.import")
def image_import(project_id: str, artifact_id: str, purpose: str) -> types.CallToolResult:
    """Bind an authorized Station image by fixed ID for reference, source, mask or style."""
    def bind():
        if purpose not in ("reference", "source", "mask", "style"):
            raise ValueError("invalid_import_purpose")
        actor = authorize(authority_client, project_id)

        def recheck():
            if authorize(authority_client, project_id) != actor:
                raise ValueError("project_access_denied")

        try:
            imports.bind_station(authority_client, actor, recheck, project_id, None, None, artifact_id)
        except (httpx.HTTPError, OSError) as exc:
            raise ValueError("station_reference_unavailable") from exc
        return dict(status="completed", artifact_id=artifact_id, purpose=purpose)

    return _import_call(project_id, bind)


async def api_capabilities(request: Request) -> JSONResponse:
    from .dashboard import check_auth
    if not check_auth(request):
        return JSONResponse({"code": "UNAUTHORIZED", "error": "unauthorized"}, status_code=401)
    caps = await asyncio.to_thread(queue_manager.capabilities, allow_stale=True)
    from .muse import catalog_notices
    return JSONResponse({**caps, "catalog_notices": catalog_notices(caps),
                         "import": IMPORT_LIMITS, "service_version": SERVICE_VERSION})


@mcp.tool(name="image.generate")
@_maintenance_response
async def image_generate(
    project_id: str,
    idempotency_key: str,
    prompt: str = "",
    engine: str = "codex",
    model: str = "",
    aspect_ratio: str = "16:9",
    resolution: str | None = None,
    quality: str | None = None,
    background: str = "auto",
    instructions: str | None = None,
    channel_account_id: str | None = None,
    negative_prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    guidance: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    shift: float | None = None,
    skip_single_layers: str | None = None,
    seed: int | None = None,
    denoise: float | None = None,
    workflow_params: dict[str, Any] | None = None,
    layout: dict[str, Any] | None = None,
    source_artifact_id: str | None = None,
    reference_artifact_ids: list[str] | None = None,
    face_reference_artifact_id: str | None = None,
    source_identity_artifact_id: str | None = None,
    identity_strength: float | None = None,
    restore_face: bool | None = None,
    restoration_fidelity: float | None = None,
    target_face_index: int | None = None,
    reference_images: list[str] | None = None,
    mask: str | None = None,
    prefer_4k: bool | None = None,
    upscale: str | bool | None = None,
    speed: str | None = None,
    stylize: int | None = None,
    chaos: int | None = None,
    weird: int | None = None,
    style_references: list[dict] | None = None,
    sref: str | None = None,
    sw: int | None = None,
    iw: float | None = None,
    cref: str | None = None,
    cw: int | None = None,
    personalize: str | None = None,
    hd: bool | None = None,
    raw: bool | None = None,
    thinking: bool | None = None,
    upscale_index: int | None = None,
    session_id: str | None = None,
    continue_from_task_id: str | None = None,
    session_mode: str | None = None,
    allow_multi_image: bool | None = None,
    wait_seconds: float | None = None,
) -> types.CallToolResult:
    """根据文本提示词生成图像。

    按目标画面、材质、焦点和保留项组织 prompt，不要求固定模板。
    写实质感可按需要约束随机微纹理和锐化光晕，保留真实纹理与既定风格；不自动追加画质后缀。
    独立 negative_prompt 仅用于 moss-image；instructions 是中介指令而非画质控制。
    - engine: 默认 "codex" (OpenAI Responses API 驱动)，亦可选 "gemini", "grok", "moss-image"
    - model:
        codex 引擎推荐: "gpt-image-2.6-sunburst" 或 "gpt-image-2.6-flare"；细节密度按目标景别与材质描述
        gemini 引擎 (Google 渠道 Nano Banana 系列): 默认 "gemini-nano-banana-3" (Nano Banana 3，支持自动分层/可编辑 SVG/对象级无漂移精修)；google-flow 仅支持 "nano3" (Nano Banana 3)
        moss-image 引擎: "moss-image-sft-int8-convrot" (自托管 INT8-ConvRot 文字排版与版式生成)
    - aspect_ratio: "16:9", "9:16", "1:1", "4:3", "3:4"
    - resolution: "2k" (默认), "4k" (对齐 3840x2160 / 2160x3840 官方尺寸约束)
    - quality: "auto", "low", "medium", "high", "xhigh", "max" (历史 "hd" 兼容映射为 "high")
    - background: "auto", "transparent" (纯净透明通道，输出 PNG), "opaque"
    - instructions: 传递给上游主控中介模型的系统指令 (默认注入逐字直传规范)
    """
    engine = _infer_engine_from_model(engine, model)
    resolved_model = model or _default_model(engine, "generate")
    params: dict[str, Any] = {
        "action": "generate",
        "prompt": prompt,
        "model": resolved_model,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution if engine in ("google-flow", "midjourney") else (resolution or "2k"),
        "quality": quality,
        "background": background,
    }
    if instructions:
        params["instructions"] = str(instructions).strip()
    if upscale is not None:
        if engine.lower() not in ("google-flow", "apimart"):
            raise ValueError("unsupported_upscale")
        params["upscale"] = upscale
    for key, val in (
        ("speed", speed), ("stylize", stylize), ("chaos", chaos), ("weird", weird),
        ("style_references", style_references), ("sref", sref), ("sw", sw), ("iw", iw), ("cref", cref), ("cw", cw),
        ("personalize", personalize), ("hd", hd), ("raw", raw), ("thinking", thinking), ("upscale_index", upscale_index),
    ):
        if val is not None:
            params[key] = val
    if channel_account_id is not None:
        params["channel_account_id"] = channel_account_id
    if negative_prompt:
        params["negative_prompt"] = negative_prompt
    if width is not None:
        params["width"] = width
    if height is not None:
        params["height"] = height
    if steps is not None:
        params["steps"] = steps
    if cfg_scale is not None:
        params["cfg_scale"] = cfg_scale
    if guidance is not None:
        params["guidance"] = guidance
    if sampler is not None:
        params["sampler"] = sampler
    if scheduler is not None:
        params["scheduler"] = scheduler
    if shift is not None:
        params["shift"] = shift
    if skip_single_layers is not None:
        params["skip_single_layers"] = skip_single_layers
    if seed is not None:
        params["seed"] = seed
    if denoise is not None:
        params["denoise"] = denoise
    if workflow_params is not None:
        params["workflow_params"] = workflow_params
    if layout is not None:
        params["layout"] = layout
    if source_artifact_id:
        params["source_artifact_id"] = source_artifact_id
    if face_reference_artifact_id:
        params["face_reference_artifact_id"] = face_reference_artifact_id
    if source_identity_artifact_id:
        params["source_identity_artifact_id"] = source_identity_artifact_id
    if identity_strength is not None:
        params["identity_strength"] = identity_strength
    if restore_face is not None:
        params["restore_face"] = restore_face
    if restoration_fidelity is not None:
        params["restoration_fidelity"] = restoration_fidelity
    if target_face_index is not None:
        params["target_face_index"] = target_face_index
    if reference_artifact_ids is not None:
        params["reference_artifact_ids"] = list(reference_artifact_ids)
    if reference_images is not None:
        params["reference_images"] = reference_images
        if reference_images and engine != "google-flow":
            merged_refs = list(params.get("reference_artifact_ids") or [])
            for item in reference_images:
                if item and item not in merged_refs:
                    merged_refs.append(item)
            params["reference_artifact_ids"] = merged_refs
    if mask is not None:
        params["mask"] = mask
    if prefer_4k is not None:
        params["prefer_4k"] = prefer_4k
    if session_id:
        params["session_id"] = str(session_id).strip()
    if continue_from_task_id:
        params["continue_from_task_id"] = str(continue_from_task_id).strip()
    if session_mode:
        params["session_mode"] = str(session_mode).strip()
    if allow_multi_image is not None:
        params["allow_multi_image"] = bool(allow_multi_image)
    try:
        params = await asyncio.to_thread(queue_manager.prepare, engine, project_id, params)
    except ValueError as exc:
        if str(exc) in _STOPPED_CHANNEL_CODES:
            return _channel_stopped_result(engine, str(exc))
        if isinstance(exc, ImageWeightError):
            return _result({"status": "failed", "channel": "midjourney", "code": "invalid_parameter",
                            "error": {"field": "iw", "message": str(exc), "retryable": False}}, is_error=True)
        raise
    turn = _order_turn.get()
    if turn:
        if (not params.get("channel_runtime") or params.get("channel_authority") != turn["actor"]
                or params.get("order_endpoint") != turn["endpoint"]):
            raise ValueError("channel_binding_changed")
        params["order_set"] = {k: turn[k] for k in ("order_id", "index", "total")}
    task = await _submit_task(
        project_id, idempotency_key, engine, params.get("model") or resolved_model, "generate", params,
        batch_id=_admitted_batch.get(),
    )

    if wait_seconds is not None and float(wait_seconds) > 0:
        return _result(await _wait_for_task(task.task_id, timeout_seconds=float(wait_seconds)))

    return _result(
        {
            **_order_identity(task),
            "task_id": task.task_id,
            "status": task.status,
            "created_at": task.created_at,
        }
    )


@mcp.tool(name="image.create")
async def image_create(
    prompt: str = "",
    project_id: str = "",
    idempotency_key: str = "",
    engine: str = "codex",
    model: str = "",
    aspect_ratio: str = "16:9",
    resolution: str | None = None,
    quality: str | None = None,
    background: str = "auto",
    instructions: str | None = None,
    channel_account_id: str | None = None,
    negative_prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    guidance: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    shift: float | None = None,
    skip_single_layers: str | None = None,
    seed: int | None = None,
    denoise: float | None = None,
    workflow_params: dict[str, Any] | None = None,
    layout: dict[str, Any] | None = None,
    source_artifact_id: str | None = None,
    reference_artifact_ids: list[str] | None = None,
    face_reference_artifact_id: str | None = None,
    source_identity_artifact_id: str | None = None,
    identity_strength: float | None = None,
    restore_face: bool | None = None,
    restoration_fidelity: float | None = None,
    target_face_index: int | None = None,
    reference_images: list[str] | None = None,
    mask: str | None = None,
    prefer_4k: bool | None = None,
    upscale: str | bool | None = None,
    speed: str | None = None,
    stylize: int | None = None,
    chaos: int | None = None,
    weird: int | None = None,
    style_references: list[dict] | None = None,
    sref: str | None = None,
    sw: int | None = None,
    iw: float | None = None,
    cref: str | None = None,
    cw: int | None = None,
    personalize: str | None = None,
    hd: bool | None = None,
    raw: bool | None = None,
    thinking: bool | None = None,
    upscale_index: int | None = None,
    session_id: str | None = None,
    continue_from_task_id: str | None = None,
    session_mode: str | None = None,
    allow_multi_image: bool | None = None,
    wait_seconds: float | None = None,
) -> types.CallToolResult:
    """根据 prompt 创建异步图像任务。描述目标材质、焦点和保留项；质感约束按需选用，不自动追加。

    保留真实纹理与既定颗粒／光影风格。独立 negative_prompt 仅用于 moss-image；
    instructions 是中介指令，不是通用画质或负向通道。
    支持传入 session_id / continue_from_task_id / session_mode（auto/ws_native/history_replay）在 ChatGPT 渠道内续接同一会话上下文。
    """
    import uuid
    inferred_engine = _infer_engine_from_model(engine, model)
    if engine in ("grok", "google-flow") and not idempotency_key:
        raise ValueError("idempotency_key_required")
    actual_idem = idempotency_key or f"idem_{uuid.uuid4().hex[:12]}"
    return await image_generate(
        project_id=project_id,
        idempotency_key=actual_idem,
        prompt=prompt,
        engine=inferred_engine,
        model=model,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        quality=quality,
        background=background,
        instructions=instructions,
        channel_account_id=channel_account_id,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        guidance=guidance,
        sampler=sampler,
        scheduler=scheduler,
        shift=shift,
        skip_single_layers=skip_single_layers,
        seed=seed,
        denoise=denoise,
        workflow_params=workflow_params,
        layout=layout,
        source_artifact_id=source_artifact_id,
        reference_artifact_ids=reference_artifact_ids,
        face_reference_artifact_id=face_reference_artifact_id,
        source_identity_artifact_id=source_identity_artifact_id,
        identity_strength=identity_strength,
        restore_face=restore_face,
        restoration_fidelity=restoration_fidelity,
        target_face_index=target_face_index,
        reference_images=reference_images,
        mask=mask,
        prefer_4k=prefer_4k,
        upscale=upscale,
        speed=speed,
        stylize=stylize,
        chaos=chaos,
        weird=weird,
        style_references=style_references,
        sref=sref,
        sw=sw,
        iw=iw,
        cref=cref,
        cw=cw,
        personalize=personalize,
        hd=hd,
        raw=raw,
        thinking=thinking,
        upscale_index=upscale_index,
        session_id=session_id,
        continue_from_task_id=continue_from_task_id,
        session_mode=session_mode,
        allow_multi_image=allow_multi_image,
        wait_seconds=wait_seconds,
    )


@mcp.tool(name="image.create_set")
@_maintenance_response
@_track_batch
async def image_create_set(
    project_id: str,
    prompts: list[str],
    idempotency_key: str = "",
    session_id: str | None = None,
    session_mode: str = "auto",
    engine: str = "codex",
    model: str = "",
    aspect_ratio: str = "16:9",
    resolution: str | None = None,
    quality: str | None = None,
    background: str = "auto",
    instructions: str | None = None,
    reference_artifact_ids: list[str] | None = None,
    channel_account_id: str | None = None,
    per_image_timeout_seconds: float = 240.0,
) -> types.CallToolResult:
    """在同一 ChatGPT 会话上下文中顺序生成一组风格与身份连贯的图片（1–12 张）。

    每张图拥有独立幂等键（{idempotency_key}-01, -02 ...）并共享同一 session_id；
    已生成但取件失败时保留序号并继续组内下一张。受理不明时暂停，使用原幂等键查询。
    """
    import uuid
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 12:
        raise ValueError("INVALID_ARGUMENT: prompts must be a list of 1 to 12 non-empty strings")
    cleaned_prompts = []
    for item in prompts:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("INVALID_ARGUMENT: each prompt must be a non-empty string")
        cleaned_prompts.append(item.strip())
    if engine.lower() != "codex":
        raise ValueError("INVALID_ARGUMENT: image.create_set currently requires engine='codex'")
    base_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else f"set_{uuid.uuid4().hex[:12]}"
    resolved_session = session_id.strip() if isinstance(session_id, str) and session_id.strip() else f"set-{uuid.uuid4().hex[:12]}"
    group = None
    if queue_manager.chatgpt_channel is not None:
        actor = await asyncio.to_thread(queue_manager.google_authorize, project_id, None)
        endpoint = queue_manager._endpoint_digest("codex")
        intent = dict(prompts=cleaned_prompts, session_id=(session_id or "").strip(), session_mode=session_mode,
                      model=model, aspect_ratio=aspect_ratio, resolution=resolution, quality=quality,
                      background=background, instructions=instructions, references=reference_artifact_ids or [],
                      account=channel_account_id, actor=actor, endpoint=endpoint)
        group = await asyncio.to_thread(tasks.open_set, project_id, base_idem, intent, _admitted_batch.get())
        resolved_session = group["session_id"]
    items_out: list[dict[str, Any]] = []
    artifact_ids: list[str] = []
    completed_count = 0
    failed_count = 0
    for idx, item_prompt in enumerate(cleaned_prompts, start=1):
        if group and await asyncio.to_thread(tasks.set_canceled, group["order_id"]):
            break
        turn_idem = f"{base_idem}-{idx:02d}"
        if group and group.get("historical") and not await asyncio.to_thread(
                tasks.has_order_turn, project_id, group["order_id"], turn_idem):
            break
        turn_refs = list(reference_artifact_ids) if (idx == 1 and reference_artifact_ids) else None
        token = _order_turn.set(dict(order_id=group["order_id"], index=idx, total=len(cleaned_prompts),
                                     actor=actor, endpoint=endpoint) if group else None)
        try:
            raw_res = await image_generate(
                project_id=project_id,
                idempotency_key=turn_idem,
                prompt=item_prompt,
                engine=engine,
                model=model,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                quality=quality,
                background=background,
                instructions=instructions,
                channel_account_id=channel_account_id,
                reference_artifact_ids=turn_refs,
                session_id=resolved_session,
                session_mode=session_mode,
                wait_seconds=per_image_timeout_seconds,
            )
        finally:
            _order_turn.reset(token)
        turn_data = json.loads(raw_res.content[0].text) if raw_res.content else {}
        status = turn_data.get("status")
        res_block = turn_data.get("result") or {}
        art_id = res_block.get("artifact_id") or turn_data.get("artifact_id")
        meta = res_block.get("metadata") or {}
        extra_ids = meta.get("extra_artifact_ids") or []
        entry = {
            "index": idx,
            "phase": turn_data.get("phase"),
            "idempotency_key": turn_idem,
            "task_id": turn_data.get("task_id"),
            "status": status,
            "artifact_id": art_id,
            "extra_artifact_ids": extra_ids,
            "download_path": res_block.get("download_path"),
            "error": turn_data.get("error"),
        }
        items_out.append(entry)
        if status == "completed" and art_id:
            completed_count += 1
            artifact_ids.append(art_id)
            artifact_ids.extend(extra_ids)
        else:
            failed_count += 1
            if not group or turn_data.get("phase") != "collection_failed":
                break
    return _result(
        {
            **({"order_id": group["order_id"]} if group else {}),
            "session_id": resolved_session,
            "session_mode": session_mode,
            "idempotency_key": base_idem,
            "total": len(cleaned_prompts),
            "completed": completed_count,
            "failed": failed_count,
            "artifact_ids": artifact_ids,
            "items": items_out,
        }
    )


@mcp.tool(name="image.edit")
@_maintenance_response
async def image_edit(
    project_id: str,
    idempotency_key: str,
    source_artifact_id: str,
    prompt: str,
    reference_artifact_ids: list[str] | None = None,
    mask_artifact_id: str | None = None,
    edit_add: bool = False,
    engine: str = "codex",
    model: str = "",
    moss_mode: str | None = None,
    size: str = "",
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    quality: str | None = None,
    background: str = "auto",
    channel_account_id: str | None = None,
    denoise: float | None = None,
    workflow_params: dict[str, Any] | None = None,
    upscale: str | bool | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    speed: str | None = None,
    stylize: int | None = None,
    chaos: int | None = None,
    weird: int | None = None,
    style_references: list[dict] | None = None,
    sref: str | None = None,
    sw: int | None = None,
    iw: float | None = None,
    cref: str | None = None,
    cw: int | None = None,
    personalize: str | None = None,
    hd: bool | None = None,
    raw: bool | None = None,
    thinking: bool | None = None,
    upscale_index: int | None = None,
    session_id: str | None = None,
    continue_from_task_id: str | None = None,
    session_mode: str | None = None,
    allow_multi_image: bool | None = None,
    wait_seconds: float | None = None,
) -> types.CallToolResult:
    """基于既有参考底图执行多模态指令编辑、骨相锁定换装或多图融合合成。

    明确指定变更区域与保留项，为多参考图分配职责；普通编辑不保证其他像素完全不变。
    质感清理保留身份、真实材质、场次状态、光线与既定颗粒风格；生成后检查实际保留情况。
    - source_artifact_id: 主参考底图 ID (如主体肖像底图)
    - reference_artifact_ids: 可选附加参考图 ID 列表 (如单品服装图、环境参考图)
    - mask_artifact_id: 可选局部修改遮罩 ID
    - prompt: 编辑指令，建议使用 "Change only X, preserve exact facial features, skin tone, and body pose"
    - model: codex 默认 "gpt-image-2.6-sunburst" (或 "gpt-image-2.6-flare")；gemini 默认 "gemini-nano-banana-3" (Nano Banana 3)；google-flow 仅支持 "nano3" (Nano Banana 3)
    - background: "auto", "transparent" (扣除背景生成透明底), "opaque"
    - quality: "auto", "low", "medium", "high", "xhigh", "max"
    """
    engine = _infer_engine_from_model(engine, model)
    if moss_mode is not None and engine.lower() != "moss-image":
        raise ValueError("INVALID_ARGUMENT: moss_mode requires moss-image")
    resolved_model = model or _default_model(engine, "edit")
    params = {
        "action": "edit",
        "source_artifact_id": source_artifact_id,
        "reference_artifact_ids": reference_artifact_ids or [],
        "mask_artifact_id": mask_artifact_id,
        "prompt": prompt,
        "model": resolved_model,
        "size": size,
        "resolution": resolution,
        "quality": quality,
        "background": background,
    }
    if edit_add:
        if engine != "midjourney":
            raise ValueError("capability_not_supported")
        params["edit_add"] = True
    if moss_mode is not None:
        params["moss_mode"] = moss_mode
    if aspect_ratio is not None:
        params["aspect_ratio"] = aspect_ratio
    if denoise is not None:
        params["denoise"] = denoise
    if workflow_params is not None:
        params["workflow_params"] = workflow_params
    if upscale is not None:
        if engine.lower() not in ("google-flow", "apimart"):
            raise ValueError("unsupported_upscale")
        params["upscale"] = upscale
    for key, val in (
        ("negative_prompt", negative_prompt), ("seed", seed), ("speed", speed),
        ("stylize", stylize), ("chaos", chaos), ("weird", weird),
        ("style_references", style_references), ("sref", sref), ("sw", sw), ("iw", iw), ("cref", cref), ("cw", cw),
        ("personalize", personalize), ("hd", hd), ("raw", raw), ("thinking", thinking), ("upscale_index", upscale_index),
    ):
        if val is not None:
            params[key] = val
    if channel_account_id is not None:
        params["channel_account_id"] = channel_account_id
    if session_id:
        params["session_id"] = str(session_id).strip()
    if continue_from_task_id:
        params["continue_from_task_id"] = str(continue_from_task_id).strip()
    if session_mode:
        params["session_mode"] = str(session_mode).strip()
    if allow_multi_image is not None:
        params["allow_multi_image"] = bool(allow_multi_image)
    try:
        if idempotency_key.startswith("tryon:"):
            params = await asyncio.to_thread(queue_manager.prepare, engine, project_id, params,
                                             tryon_key=idempotency_key)
        else:
            params = await asyncio.to_thread(queue_manager.prepare, engine, project_id, params)
    except ValueError as exc:
        if str(exc) in _STOPPED_CHANNEL_CODES:
            return _channel_stopped_result(engine, str(exc))
        raise
    task = await _submit_task(project_id, idempotency_key, engine, params.get("model") or resolved_model, "edit", params)

    if wait_seconds is not None and float(wait_seconds) > 0:
        return _result(await _wait_for_task(task.task_id, timeout_seconds=float(wait_seconds)))

    return _result(
        {
            **_order_identity(task),
            "task_id": task.task_id,
            "status": task.status,
            "created_at": task.created_at,
        }
    )


@mcp.tool(name="image.inpaint")
@_maintenance_response
async def image_inpaint(
    project_id: str,
    idempotency_key: str,
    source_artifact_id: str,
    mask_artifact_id: str,
    prompt: str,
    reference_artifact_ids: list[str] | None = None,
    engine: str = "codex",
    model: str = "",
    background: str = "auto",
    channel_account_id: str | None = None,
    denoise: float | None = None,
    workflow_params: dict[str, Any] | None = None,
    upscale: str | None = None,
    wait_seconds: float | None = None,
) -> types.CallToolResult:
    """按实际引擎能力执行遮罩局部重绘，支持可选参考图。

    prompt 描述修改范围、材质尺度和保留项；质感清理保留真实细节、光线与场次状态。
    生成后检查遮罩边缘及周围内容，不保证无痕或像素级不变。
    """
    engine = _infer_engine_from_model(engine, model)
    resolved_model = model or _default_model(engine, "inpaint")
    params = {
        "action": "inpaint",
        "source_artifact_id": source_artifact_id,
        "mask_artifact_id": mask_artifact_id,
        "reference_artifact_ids": reference_artifact_ids or [],
        "prompt": prompt,
        "model": resolved_model,
        "background": background,
    }
    if denoise is not None:
        params["denoise"] = denoise
    if workflow_params is not None:
        params["workflow_params"] = workflow_params
    if upscale is not None:
        if engine.lower() != "google-flow":
            raise ValueError("unsupported_upscale")
        params["upscale"] = upscale
    if channel_account_id is not None:
        params["channel_account_id"] = channel_account_id
    try:
        params = await asyncio.to_thread(queue_manager.prepare, engine, project_id, params)
    except ValueError as exc:
        if str(exc) in _STOPPED_CHANNEL_CODES:
            return _channel_stopped_result(engine, str(exc))
        raise
    task = await _submit_task(project_id, idempotency_key, engine, params.get("model") or resolved_model, "inpaint", params)

    if wait_seconds is not None and float(wait_seconds) > 0:
        return _result(await _wait_for_task(task.task_id, timeout_seconds=float(wait_seconds)))

    return _result(
        {
            **_order_identity(task),
            "task_id": task.task_id,
            "status": task.status,
            "created_at": task.created_at,
        }
    )


async def _face_delivery(store, request_id, project, actor):
    saved = store.get_face_request(request_id)
    if (not saved or saved["project_id"] != project or not actor
            or saved["request_data"].get("actor") != actor):
        return _result({"error": {"code": "not_found", "retryable": False}}, is_error=True)
    result = await recover_face_request(store, artifacts, request_id)
    if result.get("status") != "completed":
        return _result(result)

    def recheck():
        if authorize(authority_client, project, actor, require_write=True) != actor:
            raise ValueError("project_access_denied")

    try:
        saved["result"] = result
        return _result(await asyncio.to_thread(archive_face_result, store, artifacts, saved, actor, recheck))
    except (ValueError, KeyError, OSError, ArtifactNotFound, httpx.HTTPError, sqlite3.Error):
        return _result({"status": "archive_pending", "request_id": request_id,
                        "code": "ARCHIVE_UNAVAILABLE", "retryable": True}, is_error=True)


@mcp.tool(name="image.faceswap")
@_maintenance_response
async def image_faceswap(
    target_artifact_id: str,
    source_identity_artifact_id: str,
    identity_strength: float = 0.95,
    restore_face: bool = True,
    restoration_fidelity: float = 0.85,
    project_id: str | None = None,
    target_face_index: int = 0,
    request_id: str | None = None,
) -> types.CallToolResult:
    """图片换脸与可选人脸增强工具。

    将源身份应用到目标图片的指定人脸，保留实际处理参数与模型信息。
    - target_artifact_id: 阶段一原始大片 Artifact ID
    - source_identity_artifact_id: 源身份图片固定 Artifact ID
    - identity_strength: 身份强度 [0.5,1]，默认 0.95
    - restore_face: 是否开启面部超分修复，默认 True
    - restoration_fidelity: 超分修复保真度权重，默认 0.85
    - project_id: 可选项目 ID（若未指定则自动从 target_artifact 继承）
    - target_face_index: 按人脸面积降序排列的目标索引，默认 0
    """
    facefusion_operator_url = os.environ.get("FACEFUSION_OPERATOR_MCP_URL", "").strip()
    if facefusion_operator_url:
        eff_project_id = (project_id or "").strip()
        if not eff_project_id and target_artifact_id:
            try:
                rec = artifacts.get(target_artifact_id)
                if rec is not None and getattr(rec, "project_id", ""):
                    eff_project_id = str(rec.project_id)
            except Exception:
                pass
        if eff_project_id and os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip():
            await asyncio.to_thread(authorize, authority_client, eff_project_id, None, require_write=True)
        eff_req_id = (request_id or "").strip() or uuid.uuid4().hex
        return await _forward_to_operator_mcp(
            facefusion_operator_url,
            "facefusion.swap",
            {
                "project_id": eff_project_id or "default",
                "target_artifact_id": target_artifact_id,
                "source_identity_artifact_id": source_identity_artifact_id,
                "identity_strength": identity_strength,
                "restore_face": restore_face,
                "restoration_fidelity": restoration_fidelity,
                "target_face_index": target_face_index,
                "request_id": eff_req_id,
            },
            project_id=eff_project_id or None,
            request_id=eff_req_id,
        )

    store = tasks
    if not project_id:
        project_id = artifacts.get(target_artifact_id).project_id
    actor = await asyncio.to_thread(authorize, authority_client, project_id)
    tracked = bool(os.environ.get("FACEFUSION_REQUEST_TOKEN"))
    if request_id is not None:
        if not tracked:
            return _result({"error": {"code": "facefusion_recovery_unavailable", "retryable": False}}, is_error=True)
        if not project_id or not re.fullmatch(r"[0-9a-f]{32}", request_id):
            raise ValueError("invalid_face_request_identity")
        binding = hashlib.sha256(json.dumps([
            actor["organization_id"], actor["user_id"], target_artifact_id, source_identity_artifact_id, identity_strength, restore_face,
            restoration_fidelity, target_face_index,
        ], separators=(",", ":")).encode()).hexdigest()
        try:
            accepted = store.begin_named_face_request(request_id, project_id, binding)
        except TaskConflict:
            return _result({"error": {"code": "facefusion_request_conflict", "retryable": False}}, is_error=True)
        if not accepted:
            return await _face_delivery(store, request_id, project_id, actor)
        activity = request_id
    else:
        activity = store.begin_activity("faceswap", track_face_request=True)

    async def execute() -> types.CallToolResult:
        options = {"request_id": activity, "store": store, "actor": actor} if tracked else {}
        try:
            res = await handle_faceswap(
                artifacts=artifacts,
                target_artifact_id=target_artifact_id,
                source_identity_artifact_id=source_identity_artifact_id,
                identity_strength=identity_strength,
                restore_face=restore_face,
                restoration_fidelity=restoration_fidelity,
                project_id=project_id,
                target_face_index=target_face_index,
                **options,
            )
        except Exception:
            if tracked:
                if store.get_face_request(activity)["request_data"]:
                    store.enable_face_recovery(activity)
                    return _result({"request_id": activity, "status": "pending"})
                if request_id is not None:
                    return _result(store.settle_face_request(activity, {
                        "request_id": activity, "status": "failed", "error": "request_not_accepted",
                    }))
            store.discard_unsubmitted_face(activity)
            raise
        unconfirmed = res.pop("_execution_unconfirmed", False)
        if tracked:
            if unconfirmed:
                store.enable_face_recovery(activity)
                return _result({"request_id": activity, "status": "pending"})
            if request_id is not None or store.get_face_request(activity)["request_data"]:
                res = store.settle_face_request(activity, {"request_id": activity, **res})
            else:
                store.discard_unsubmitted_face(activity)
        elif not unconfirmed:
            if res.get("status") == "completed":
                res = store.settle_face_request(activity, {"request_id": activity, **res}, local_actor=actor)
            else:
                store.discard_unsubmitted_face(activity)
        if res.get("status") == "completed":
            return await _face_delivery(store, activity, project_id, actor)
        return _result(res)

    # A disconnected client must not interrupt a submitted provider operation.
    return await _finish_after_disconnect(execute())


@mcp.tool(name="image.faceswap_status")
async def image_faceswap_status(project_id: str, request_id: str) -> types.CallToolResult:
    """Read the original FaceFusion request and recover its artifact without resubmitting."""
    actor = await asyncio.to_thread(authorize, authority_client, project_id, None, require_write=False)
    if not re.fullmatch(r"[0-9a-f]{32}", request_id):
        return _result({"error": {"code": "not_found", "retryable": False}}, is_error=True)
    return await _face_delivery(tasks, request_id, project_id, actor)


@mcp.tool(name="image.upscale")
@_maintenance_response
async def image_upscale(
    project_id: str,
    source_artifact_id: str,
    scale: int = 2,
    creativity: int = 2,
    engine: str = "kandinsky-imagesr-2.0",
    seed: int | None = None,
    request_id: str | None = None,
    wait_seconds: float | None = None,
    prompt: str | None = None,
    mask_artifact_id: str | None = None,
    channel_account_id: str | None = None,
) -> types.CallToolResult:
    """Upscale (2x/4x) or native-resolution refine (1x) an image via self-hosted image-sr."""
    if os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip():
        await asyncio.to_thread(authorize, authority_client, project_id, None, require_write=True)

    # D4 forwarding alias: when IMAGESR_OPERATOR_MCP_URL is set, forward image.upscale
    # directly to the ImageSR operator's imagesr.upscale endpoint without local queue/lease.
    operator_mcp_url = os.environ.get("IMAGESR_OPERATOR_MCP_URL", "").strip()
    if operator_mcp_url:
        effective_request_id = (request_id or "").strip() or uuid.uuid4().hex
        sr_args: dict[str, Any] = {
            "project_id": project_id,
            "source_artifact_id": source_artifact_id,
            "scale": scale,
            "creativity": creativity,
            "request_id": effective_request_id,
        }
        if seed is not None:
            sr_args["seed"] = seed
        return await _forward_to_operator_mcp(
            operator_mcp_url,
            "imagesr.upscale",
            sr_args,
            project_id=project_id,
            request_id=effective_request_id,
        )

    raw_params = {
        "source_artifact_id": source_artifact_id,
        "scale": scale,
        "creativity": creativity,
        "engine": engine,
        "seed": seed,
        "request_id": request_id,
        "prompt": prompt,
        "mask_artifact_id": mask_artifact_id,
        "channel_account_id": channel_account_id,
    }
    prepared = await asyncio.to_thread(queue_manager.prepare, "image-sr", project_id, raw_params)
    effective_request_id = prepared["request_id"] or uuid.uuid4().hex
    prepared["request_id"] = effective_request_id

    task = await _submit_task(
        project_id,
        effective_request_id,
        "image-sr",
        prepared["model"],
        "upscale",
        prepared,
    )

    if wait_seconds is not None and float(wait_seconds) > 0:
        clamped = min(180.0, float(wait_seconds))
        waited = await _wait_for_task(task.task_id, timeout_seconds=clamped)
        waited.setdefault("request_id", effective_request_id)
        return _result(waited)

    return _result(
        {
            "task_id": task.task_id,
            "request_id": effective_request_id,
            "status": task.status,
            "created_at": task.created_at,
        }
    )


async def _recover_faceswap_results() -> None:
    logger = logging.getLogger(__name__)
    while True:
        await asyncio.sleep(5)
        try:
            request_ids = await asyncio.to_thread(tasks.pending_face_requests)
        except sqlite3.Error:
            logger.warning("FaceFusion recovery could not read pending requests")
            continue
        for start in range(0, len(request_ids), 4):
            batch = await asyncio.gather(
                *(recover_face_request(tasks, artifacts, rid) for rid in request_ids[start:start + 4]),
                return_exceptions=True,
            )
            if any(isinstance(result, Exception) for result in batch):
                logger.warning("FaceFusion recovery postponed an unreadable request")


def _active_ratings() -> ContentRatingStore:
    global ratings
    if ratings.db_path != tasks.db_path:
        ratings = ContentRatingStore(tasks.db_path, domain="image")
    return ratings


def _resolve_rating_target(version_id: str, project_id: str | None = None) -> tuple[str, str | None]:
    """Resolve (project_id, task_id) for an artifact_id or task_id, or raise TaskNotFound."""
    vid = (version_id or "").strip()
    if not vid:
        raise TaskNotFound("NOT_FOUND: version_id is required")
    matched_task, art = find_owning_task_for_artifact(
        tasks, artifacts, vid, project_id_hint=project_id
    )
    if matched_task is not None:
        if project_id and matched_task.project_id != project_id:
            raise TaskNotFound(f"NOT_FOUND: {vid}")
        _authorize_task_operation(matched_task, require_write=True)
        return matched_task.project_id, matched_task.task_id
    if art is not None:
        if project_id and art.project_id != project_id:
            raise TaskNotFound(f"NOT_FOUND: {vid}")
        return art.project_id, None
    raise TaskNotFound(f"NOT_FOUND: {vid}")


def _is_task_nsfw(task_id: str, artifact_id: str | None, *, task: Any = None) -> bool:
    store = _active_ratings()
    if getattr(task, "engine", None) == "muse" and store.is_nsfw(task_id, allow_task_fallback=False):
        return True
    if task is not None:
        try:
            specs, _, _ = collect_ordered_output_specs(task, artifacts, tasks, strict_primary=False)
        except Exception:
            specs = []
        if len(specs) > 1:
            return all(store.is_nsfw(s["artifact_id"], allow_task_fallback=False) for s in specs)
    return store.is_nsfw(artifact_id, allow_task_fallback=False) or store.is_nsfw(
        task_id, allow_task_fallback=False
    )


@mcp.tool(name="image.rate_content")
def image_rate_content(
    version_id: str,
    rating: str,
    reason: str | None = None,
    reasons: list[str] | None = None,
    rubric_version: str = "rubric v1.0",
    evaluator_model: str | None = None,
    project_id: str | None = None,
) -> types.CallToolResult:
    """为图片产物或任务版本记录内容分级（general 或 nsfw，只增不减）。"""
    resolved_project_id, resolved_task_id = _resolve_rating_target(version_id, project_id)
    caller = CALLER.get() or {}
    actor_id = caller.get("user_id") or "skill:k09"
    store = _active_ratings()
    res = store.rate_content(
        version_id=version_id,
        project_id=resolved_project_id,
        rating=rating,
        reasons=reasons,
        reason=reason,
        rubric_version=rubric_version,
        evaluator_model=evaluator_model,
        rated_by=actor_id,
        task_id=resolved_task_id,
    )
    # Only mirror task-level legacy call (version_id == task_id) to primary artifact;
    # never copy an individual artifact's rating onto primary or sibling outputs.
    if resolved_task_id and version_id == resolved_task_id:
        matched_task = tasks.find_by_artifact_or_task(version_id)
        if matched_task and matched_task.artifact_id and matched_task.artifact_id != version_id:
            store.rate_content(
                version_id=matched_task.artifact_id,
                project_id=resolved_project_id,
                rating=rating,
                reasons=reasons,
                reason=reason,
                rubric_version=rubric_version,
                evaluator_model=evaluator_model,
                rated_by=actor_id,
                task_id=resolved_task_id,
            )
    return _result(res)


def _authorize_task_operation(task, *, require_write: bool) -> None:
    if getattr(task, "engine", None) == "muse":
        actor = authorize(authority_client, task.project_id, require_write=require_write)
        saved = task.request_params.get("channel_authority") or {}
        if any(not actor.get(k) or saved.get(k) != actor[k] for k in ("organization_id", "user_id")):
            raise TaskNotFound("submission_not_found")
        return
    if getattr(task, "engine", None) == "google-flow":
        actor = authorize(authority_client, task.project_id, None, require_write=require_write)
        if actor["organization_id"] != task.request_params["channel_authority"]["organization_id"]:
            raise ValueError("project_access_denied")
        return
    if getattr(task, "engine", None) == "comfyui":
        queue_manager.authorize_task_caller(task, require_write=require_write)
        return
    caller = CALLER.get()
    has_caller_identity = isinstance(caller, dict) and bool(
        str(caller.get("organization_id") or "").strip()
        or str(caller.get("user_id") or "").strip()
    )
    project_auth_url = os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip()
    project_auth_token = os.environ.get("IMAGE_PROJECT_SERVICE_TOKEN", "").strip()
    req_params = getattr(task, "request_params", None) or {}
    saved_org = str((req_params.get("channel_authority") or {}).get("organization_id") or "").strip()
    if project_auth_url and project_auth_token:
        verified = authorize(authority_client, task.project_id, None, require_write=require_write)
        if saved_org and str(verified.get("organization_id") or "").strip() != saved_org:
            raise ValueError("project_access_denied")
    elif project_auth_url or project_auth_token:
        raise ValueError("project_authorization_not_configured")
    elif has_caller_identity:
        caller_org = str(caller.get("organization_id") or "").strip()
        if saved_org and caller_org and caller_org != saved_org:
            raise ValueError("project_access_denied")
        if saved_org and not caller_org and require_write and not str(caller.get("user_id") or "").strip():
            raise ValueError("verified_studio_identity_required")


IMAGE_WAIT_DEFAULT_TIMEOUT_SECONDS = 90.0
IMAGE_WAIT_MAX_TIMEOUT_SECONDS = 120.0
_TERMINAL_TASK_STATUSES = {"completed", "failed", "canceled"}
_ATTENTION_TASK_PHASES = {"submission_unknown", "collect_retry", "canceling"}


def _is_partial_persistence_task(task) -> bool:
    req_params = getattr(task, "request_params", None) or {}
    return task.status == "failed" and (
        task.error == "partial_persistence" or req_params.get("error_code") == "partial_persistence"
    )


def _has_registered_outputs(task):
    return (task.status == "completed" and (getattr(task, "order_id", None) or task.request_params.get("channel_authority")))


def _registered_result(task, original=False, index=None):
    from .order_view import registered_result
    actor = authorize(authority_client, task.project_id, require_write=False)
    try:
        if task.engine == "moss-image":
            from .video_archive import registered_moss_result

            def recheck():
                if (authorize(authority_client, task.project_id, require_write=False) != actor
                        or _is_task_nsfw(task.task_id, task.artifact_id, task=task)):
                    raise TaskNotFound("output_not_found")

            if index not in (None, 0):
                raise TaskNotFound("output_not_found")
            result = registered_moss_result(authority_client, tasks, task, actor, recheck)
        else:
            result = registered_result(task, tasks, _active_ratings(), actor, original=original, index=index)
    except (ValueError, httpx.HTTPError, OSError):
        return dict(task_id=task.task_id, order_id=task.order_id, status="collection_failed",
                    received_count=0, error="original_receipt_unavailable", can_recover=True)
    if authorize(authority_client, task.project_id, require_write=False) != actor:
        raise ValueError("project_access_denied")
    return result


def _build_result_payload(task, *, include_nsfw: bool = False) -> dict[str, Any]:
    if _has_registered_outputs(task):
        return _registered_result(task)
    if getattr(task, "order_id", None):
        from .order_view import result
        return result(task, artifacts, tasks, _active_ratings(), original=False, index=None)
    if _is_partial_persistence_task(task):
        visible_outputs, _, _, merged_meta = build_task_outputs(
            task,
            artifacts,
            tasks,
            _active_ratings(),
            include_nsfw=include_nsfw,
            strict=False,
        )
        res_payload: dict[str, Any] = {
            "task_id": task.task_id,
            "status": task.status,
            "error": {"code": "partial_persistence", "message": "partial_persistence"},
            "error_code": "partial_persistence",
            "available_count": len(visible_outputs),
            "received_count": len(visible_outputs),
            "outputs": visible_outputs,
        }
        for k in ("channel_call_id", "upstream_request_count", "provider_response_id"):
            if k in merged_meta and merged_meta[k] is not None:
                res_payload[k] = merged_meta[k]
        return res_payload

    if task.status != "completed" or not task.artifact_id:
        return {
            "task_id": task.task_id,
            "status": task.status,
            "error": task.error or "任务尚未完成",
        }

    visible_outputs, total_count, primary_art, merged_meta = build_task_outputs(
        task,
        artifacts,
        tasks,
        _active_ratings(),
        include_nsfw=include_nsfw,
        strict=True,
    )
    if total_count > 0 and not visible_outputs:
        raise TaskNotFound(f"NOT_FOUND: {task.task_id}")

    lead_out = visible_outputs[0]
    if primary_art is not None and lead_out["artifact_id"] == primary_art.artifact_id:
        lead_art = primary_art
    else:
        lead_art = artifacts.get(lead_out["artifact_id"], task.project_id)

    res_payload = {
        "task_id": task.task_id,
        "artifact_id": lead_art.artifact_id,
        "project_id": lead_art.project_id,
        "filename": lead_art.filename,
        "sha256": lead_art.sha256,
        "size_bytes": lead_art.size_bytes,
        "metadata": merged_meta,
        "duration_seconds": task.duration_seconds,
        "download_path": artifacts.download_path(lead_art.artifact_id),
        "received_count": len(visible_outputs),
        "outputs": visible_outputs,
    }
    actor = CALLER.get()
    if task.engine == "moss-image" and actor and lead_art.artifact_id == task.artifact_id:
        ref = tasks.archived_moss_ref(actor, task, lead_art.sha256)
        if ref:
            res_payload["station_receipt"] = {"artifact_id": "vfa1_" + ref["version_id"],
                                              "sha256": lead_art.sha256, "size": lead_art.size_bytes}
            lead_out["station_receipt"] = res_payload["station_receipt"]
    for k in ("channel_call_id", "upstream_request_count", "provider_response_id"):
        if k in merged_meta and merged_meta[k] is not None:
            res_payload[k] = merged_meta[k]
    return res_payload


def _order_summary(task):
    from .order_view import summarize
    records = tasks.order_members(task) if task.request_params.get("order_set") else [task]
    return summarize(records, artifacts, tasks, _active_ratings())


def _order_identity(task):
    if not getattr(task, "order_id", None):
        return {}
    group = task.request_params.get("order_set") or {}
    return {"order_id": task.order_id, "turn": group.get("index", 1),
            "turn_count": group.get("total", 1),
            "reconciliation_required": task.phase in {"submitting", "submission_unknown"}}


def _muse_phase(value):
    return value if value in (
        "muse_queued", "muse_acceptance_unknown", "muse_running", "muse_collecting",
        "muse_collection_failed", "muse_awaiting_collection", "muse_awaiting_import",
        "muse_failed", "muse_cancelled", "muse_registered",
    ) else None


def _build_status_payload(task, *, include_result: bool = False) -> dict[str, Any]:
    if task.engine == "muse":
        return dict(task_id=task.task_id, project_id=task.project_id, engine="muse", status=task.status,
                    phase=_muse_phase(task.phase))
    payload: dict[str, Any] = {
        **_order_identity(task),
        "task_id": task.task_id,
        "status": task.status,
        "created_at": task.created_at,
        "execution_started_at": task.execution_started_at,
        "updated_at": task.updated_at,
        "duration_seconds": task.duration_seconds,
        "artifact_id": task.artifact_id,
        "error": task.error,
        "phase": task.phase,
        "needs_attention": task.phase in _ATTENTION_TASK_PHASES,
    }
    if task.status == "completed" and task.artifact_id:
        if include_result:
            result_obj = _build_result_payload(task, include_nsfw=False)
            payload["result"] = result_obj
            payload["received_count"] = result_obj["received_count"]
            payload["artifact_id"] = result_obj.get("artifact_id")
        else:
            specs, _, merged_meta = collect_ordered_output_specs(task, artifacts, tasks, strict_primary=False)
            store = _active_ratings()
            single_out = len(specs) <= 1
            visible_ids = [
                s["artifact_id"]
                for s in specs
                if not (
                    store.is_nsfw(s["artifact_id"], allow_task_fallback=False)
                    or (single_out and store.is_nsfw(task.task_id, allow_task_fallback=False))
                )
            ]
            payload["received_count"] = len(visible_ids)
            if visible_ids and visible_ids[0] != task.artifact_id:
                payload["artifact_id"] = visible_ids[0]
            for k in ("channel_call_id", "upstream_request_count", "provider_response_id"):
                if k in merged_meta and merged_meta[k] is not None:
                    payload[k] = merged_meta[k]
    elif _is_partial_persistence_task(task):
        result_obj = _build_result_payload(task, include_nsfw=False)
        payload["error_code"] = "partial_persistence"
        payload["available_count"] = result_obj["available_count"]
        payload["received_count"] = result_obj["received_count"]
        if include_result:
            payload["result"] = result_obj
    if getattr(task, "order_id", None):
        payload["order"] = _order_summary(task)
        if payload["order"]["mismatch_count"]:
            payload["needs_attention"] = True
            if not any(item.get("task_id") == task.task_id and item["delivery"] == "validated"
                       for item in payload["order"]["outputs"]):
                payload["artifact_id"] = None
        payload["needs_attention"] |= payload["order"]["collection_failed"]
        if payload["order"]["collection_failed"]:
            payload["recovery"] = "dashboard" if any(row["can_recover"] for row in payload["order"]["outputs"]) else "unavailable"
    return payload


def _refresh_attention_task(task):
    if task.engine == "muse":
        return task
    if task.status == "running" and task.phase in _ATTENTION_TASK_PHASES:
        try:
            if task.engine == "comfyui":
                queue_manager.poll_comfyui_task(task.task_id)
            else:
                queue_manager._recover_channel_unknown(task)
            return tasks.get(task.task_id)
        except Exception:
            pass
    return task


async def _wait_for_task(
    task_id: str,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    raw_timeout = IMAGE_WAIT_DEFAULT_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)
    clamped = max(0.0, min(raw_timeout, IMAGE_WAIT_MAX_TIMEOUT_SECONDS))

    def _initial_check():
        rec = tasks.get(task_id)
        _authorize_task_operation(rec, require_write=False)
        if _is_task_nsfw(rec.task_id, rec.artifact_id, task=rec):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        return rec

    def _poll_once():
        rec = tasks.get(task_id)
        if rec.engine == "muse":
            _authorize_task_operation(rec, require_write=False)
        rec = _refresh_attention_task(rec)
        if _is_task_nsfw(rec.task_id, rec.artifact_id, task=rec):
            raise TaskNotFound(f"NOT_FOUND: {task_id}")
        return rec

    await asyncio.to_thread(_initial_check)

    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    tasks.subscribe(task_id, loop, event)
    deadline = time.monotonic() + clamped
    try:
        while True:
            event.clear()
            task = await asyncio.to_thread(_poll_once)
            muse_attention = task.engine == "muse" and task.phase in ("muse_acceptance_unknown", "muse_collection_failed")
            if task.status in _TERMINAL_TASK_STATUSES or task.phase in _ATTENTION_TASK_PHASES or muse_attention:
                payload = await asyncio.to_thread(_build_status_payload, task, include_result=True)
                payload["timed_out"] = False
                return payload
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                payload = await asyncio.to_thread(_build_status_payload, task, include_result=True)
                payload["timed_out"] = True
                return payload
            try:
                await asyncio.wait_for(event.wait(), timeout=min(remaining, 2.0))
            except asyncio.TimeoutError:
                pass
    finally:
        tasks.unsubscribe(task_id, event)


@mcp.tool(name="image.status")
def image_status(task_id: str = "", project_id: str | None = None,
                 idempotency_key: str | None = None) -> types.CallToolResult:
    """Read by task ID, or resolve an original project/key pair without resubmitting."""
    if project_id is not None or idempotency_key is not None:
        if (task_id or not project_id or not project_id.strip() or not idempotency_key
                or not idempotency_key.strip() or len(idempotency_key) > 128):
            raise ValueError("invalid_submission_lookup")
        actor = authorize(authority_client, project_id, require_write=False)
        task = tasks.find_submission(project_id, idempotency_key)
        saved = (task.request_params.get("channel_authority") or {}) if task else {}
        if (not task or any(not actor.get(k) or saved.get(k) != actor[k] for k in ("organization_id", "user_id"))
                or _is_task_nsfw(task.task_id, task.artifact_id, task=task)):
            raise TaskNotFound("submission_not_found")
        if task.project_id != project_id or task.idempotency_key != idempotency_key:
            raise TaskNotFound("submission_not_found")
        return _result(dict(project_id=task.project_id, idempotency_key=task.idempotency_key,
                            task_id=task.task_id, status=task.status,
                            **({"phase": _muse_phase(task.phase)} if task.engine == "muse" else {})))
    if not task_id:
        raise ValueError("task_id_required")
    task = tasks.get(task_id)
    _authorize_task_operation(task, require_write=False)
    if _is_task_nsfw(task.task_id, task.artifact_id, task=task):
        raise TaskNotFound(f"NOT_FOUND: {task_id}")
    task = _refresh_attention_task(task)
    return _result(_build_status_payload(task, include_result=False))


@mcp.tool(name="image.wait")
async def image_wait(
    task_id: str,
    timeout_seconds: float = IMAGE_WAIT_DEFAULT_TIMEOUT_SECONDS,
) -> types.CallToolResult:
    """长轮询等待图像任务进入终态（或未决态），完成后直接返回合并的 status 与 result。"""
    return _result(await _wait_for_task(task_id, timeout_seconds=timeout_seconds))


@mcp.tool(name="image.cancel")
def image_cancel(task_id: str, project_id: str | None = None) -> types.CallToolResult:
    task = tasks.get(task_id)
    if project_id and task.project_id != project_id:
        raise TaskNotFound(f"NOT_FOUND: {task_id}")
    _authorize_task_operation(task, require_write=True)
    if _is_task_nsfw(task.task_id, task.artifact_id):
        raise TaskNotFound(f"NOT_FOUND: {task_id}")
    if task.engine == "muse":
        from . import muse
        return _result(muse.unavailable(), is_error=True)
    if getattr(task, "order_id", None):
        current = tasks.cancel_order(task)
        outcome = ("confirmed" if current.status == "canceled" else "already_terminal"
                   if current.status in {"completed", "failed"} else "unsupported")
        return _result(dict(task_id=task_id, order_id=current.order_id, status=current.status,
                            cancellation=outcome, canceled=current.status == "canceled",
                            order=_order_summary(current)))
    if task.status in {"completed", "failed", "canceled"}:
        return _result({"task_id": task.task_id, "status": task.status, "canceled": task.status == "canceled"})
    if task.status == "queued":
        task = tasks.cancel_unstarted_task(task_id)
        if task.status != "running":
            return _result({"task_id": task_id, "status": task.status, "canceled": task.status == "canceled"})
    if task.engine != "comfyui":
        return _result({"task_id": task_id, "status": task.status, "canceled": False,
                        "cancel_pending": True, "reason": "original_call_pending"})
    if task.engine == "comfyui":
        outcome = queue_manager.cancel_comfyui_task(task)
        if not outcome.confirmed_terminal:
            updated = tasks.update_status(
                task.task_id,
                "running",
                error="cancel_requested",
                phase="canceling",
                expected_status="running",
            )
            return _result(
                {
                    "task_id": updated.task_id,
                    "status": updated.status,
                    "phase": updated.phase,
                    "canceled": updated.status == "canceled",
                    "cancel_pending": updated.status == "running",
                    "reason": outcome.reason,
                }
            )
        if outcome.terminal_status == "completed":
            queue_manager.poll_comfyui_task(task.task_id)
            refreshed = tasks.get(task.task_id)
            return _result(
                {
                    "task_id": refreshed.task_id,
                    "status": refreshed.status,
                    "canceled": False,
                }
            )
        if outcome.terminal_status == "failed":
            updated = tasks.update_status(
                task.task_id,
                "failed",
                error="comfyui_execution_failed",
                phase="failed",
                expected_status="running",
            )
            return _result(
                {
                    "task_id": updated.task_id,
                    "status": updated.status,
                    "canceled": False,
                }
            )
    updated = tasks.update_status(
        task.task_id, "canceled", error="canceled_by_caller", phase="canceled", expected_status="running",
    )
    return _result({"task_id": updated.task_id, "status": updated.status, "canceled": updated.status == "canceled"})


@mcp.tool(name="image.archive_for_video")
def image_archive_for_video(project_id: str, task_id: str, expected_sha256: str) -> types.CallToolResult:
    """Archive only an authorized, visible, completed MOSS output. Never enqueue generation."""
    from .video_archive import publish

    def check_task(current):
        if (current.project_id != project_id or current.artifact_id != task.artifact_id
                or current.engine != task.engine):
            raise ValueError("project_access_denied")
        saved = (current.request_params.get("channel_authority") or {}).get("organization_id")
        if saved and saved != actor["organization_id"]:
            raise ValueError("project_access_denied")
        if current.status != "completed" or _is_task_nsfw(task_id, current.artifact_id, task=current):
            raise ValueError("image_archive_not_available")

    def recheck():
        if authorize(authority_client, project_id, require_write=True) != actor:
            raise ValueError("project_access_denied")
        check_task(tasks.get(task_id))

    activity = None
    try:
        actor = authorize(authority_client, project_id, require_write=True)
        task = tasks.get(task_id)
        check_task(task)
        # Short synchronous writes use the batch guard. Worker entries require
        # a queued task owner and would survive an interrupted archive.
        activity = tasks.begin_activity("batch")
        receipt = publish(authority_client, tasks, artifacts, task, expected_sha256, actor, recheck)
        return _result({key: receipt[key] for key in ("status", "artifact_id", "sha256", "size", "media_type")})
    except (TaskNotFound, ArtifactNotFound):
        code = "image_archive_not_available"
    except (httpx.HTTPError, OSError, sqlite3.Error, ArtifactError):
        code = "image_archive_unavailable"
    except ValueError as exc:
        known = {"project_access_denied", "project_authorization_unavailable",
                 "project_authorization_not_configured", "verified_studio_identity_required",
                 "image_archive_mismatch", "image_archive_not_available", "image_archive_unavailable",
                 "image_archive_requires_completed_moss", "image_upgrade_draining"}
        code = str(exc) if str(exc) in known else "image_archive_unavailable"
    finally:
        if activity is not None:
            tasks.finish_activity(activity)
    return _result({"error": {"code": code, "retryable": code in {
        "image_archive_unavailable", "project_authorization_unavailable", "image_upgrade_draining"}}}, is_error=True)


@mcp.tool(name="image.result")
def image_result(task_id: str, execution_proof_only: bool = False, original: bool = False,
                 output_index: int | None = None, turn: int | None = None) -> types.CallToolResult:
    if execution_proof_only and (original or output_index is not None or turn is not None):
        raise ValueError("conflicting_result_mode")
    if output_index is not None and (type(output_index) is not int or output_index < 0):
        raise ValueError("invalid_output_index")
    task = tasks.get(task_id)
    _authorize_task_operation(task, require_write=False)
    if turn is not None:
        if type(turn) is not int or turn < 1 or not task.order_id:
            raise ValueError("invalid_turn")
        matches = [r for r in tasks.order_members(task)
                   if (r.request_params.get("order_set") or {}).get("index") == turn]
        if not matches:
            raise TaskNotFound("turn_unavailable")
        task = matches[0]
        _authorize_task_operation(task, require_write=False)
    if _is_task_nsfw(task.task_id, task.artifact_id, task=task):
        raise TaskNotFound(f"NOT_FOUND: {task_id}")
    if task.engine == "muse":
        from . import muse
        if execution_proof_only or task.phase != "muse_registered" or not _has_registered_outputs(task):
            return _result(muse.unavailable(), is_error=True)
        result = _registered_result(task, original, output_index)
        current = tasks.get(task_id)
        _authorize_task_operation(current, require_write=False)
        if current != task:
            raise TaskNotFound("output_not_found")
        if (result.get("status") != "completed" or not result.get("outputs")
                or _is_task_nsfw(task.task_id, task.artifact_id, task=task)
                or any(_active_ratings().is_nsfw(item["artifact_id"], allow_task_fallback=False)
                       for item in result["outputs"])):
            raise TaskNotFound("output_not_found")
        return _result(result)
    if execution_proof_only:
        from .execution_proof import proof
        authorize(authority_client, task.project_id, require_write=False)
        if task.order_id and (task.status != "completed" or task.engine not in {"codex", "google-flow", "midjourney"}):
            return _result({"execution_proof": dict(order_id=task.order_id, task_id=task.task_id,
                                                     status=task.status, phase=task.phase)})
        return _result({'execution_proof': proof(task, artifacts, tasks_store=tasks)})
    if _has_registered_outputs(task):
        result = _registered_result(task, original, output_index)
        return _result(result, is_error=result.get("status") == "collection_failed")
    if original or output_index is not None:
        if not getattr(task, "order_id", None):
            raise ValueError("original_not_available")
        from .order_view import result
        return _result(result(task, artifacts, tasks, _active_ratings(), original=original, index=output_index))
    return _result(_build_result_payload(task, include_nsfw=False))


@mcp.tool(name="image.list")
def image_list(
    project_id: str | None = None,
    engine: str | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    view: str = "tasks",
    order_filter: str | None = None,
) -> types.CallToolResult:
    if (view not in {"tasks", "orders"} or order_filter not in {None, "partial", "collection_failed", "mismatch"}
            or (view != "orders" and order_filter) or limit < 1 or offset < 0):
        raise ValueError("invalid_order_query")
    url = os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip()
    token = os.environ.get("IMAGE_PROJECT_SERVICE_TOKEN", "").strip()
    if url or token:
        if not url or not token:
            raise ValueError("project_authorization_not_configured")
        caller = CALLER.get() or {}
        if not caller.get("user_id") or not caller.get("organization_id"):
            raise ValueError("verified_studio_identity_required")
        if project_id:
            authorize(authority_client, project_id, require_write=False)
    records, _ = tasks.list_tasks(project_id=project_id, engine=engine,
                                  status=status if view == "tasks" else None,
                                  limit=-1, offset=0, include_nsfw=False)
    allowed = []
    checked = {}
    for record in records:
        authority = record.request_params.get("channel_authority") or {}
        key = (record.project_id, record.engine, authority.get("organization_id"),
               authority.get("user_id") if record.engine == "muse" else None)
        if key not in checked:
            try:
                _authorize_task_operation(record, require_write=False)
                checked[key] = True
            except ValueError as exc:
                if str(exc) != "project_access_denied":
                    raise
                checked[key] = False
            except (PermissionError, TaskNotFound):
                checked[key] = False
        if checked[key] and not _is_task_nsfw(record.task_id, record.artifact_id, task=record):
            allowed.append(record)
    if view == "orders":
        from .order_view import summarize
        groups = {}
        for record in allowed:
            if record.order_id:
                groups.setdefault(record.order_id, []).append(record)
        orders = []
        for members in groups.values():
            if status and not any(r.status == status for r in members):
                continue
            order = summarize(members, artifacts, tasks, _active_ratings())
            if order_filter and not order["mismatch_count" if order_filter == "mismatch" else order_filter]:
                continue
            orders.append(order)
        return _result(dict(orders=orders[offset:offset+limit], total=len(orders), limit=limit, offset=offset))
    total = len(allowed)
    records = allowed[offset:offset+limit]
    return _result(
        {
            "tasks": [r.to_dict() for r in records],
            "total": total,
            "limit": limit,
            "offset": offset,
        }
    )


def transport_security_from_environment() -> TransportSecuritySettings:
    raw_hosts = [x.strip() for x in os.environ.get("IMAGE_MCP_ALLOWED_HOSTS", "").split(",") if x.strip()]
    hosts = set(raw_hosts)
    for h in raw_hosts:
        if not h.endswith(":*"):
            hosts.add(f"{h}:*")
    origins = [x.strip() for x in os.environ.get("IMAGE_MCP_ALLOWED_ORIGINS", "").split(",") if x.strip()]
    default_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", "testserver", "testserver:*"]
    default_origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*", "http://testserver:*", "http://testserver"]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(hosts) if hosts else default_hosts,
        allowed_origins=origins if origins else default_origins,
    )


async def health(request: Request) -> JSONResponse:
    artifacts.ensure_ready()
    tasks.ensure_ready()
    return JSONResponse({"status": "ok", "service": "image-mcp-server", "version": SERVICE_VERSION, "midjourney": {"configured": midjourney_channel is not None, "first_validation": midjourney_channel.first_validation_status if midjourney_channel else "disabled"}})


async def artifact_content(request: Request) -> Response:
    request.app.state.tasks = tasks
    request.app.state.artifacts = artifacts
    request.app.state.ratings = _active_ratings()
    request.app.state.authority_client = authority_client
    return await api_artifact_content(request)


async def artifact_thumbnail(request: Request) -> Response:
    request.app.state.tasks = tasks
    request.app.state.artifacts = artifacts
    request.app.state.ratings = _active_ratings()
    request.app.state.authority_client = authority_client
    return await api_artifact_thumbnail(request)


async def artifact_thumbnail_json(request: Request) -> Response:
    if getattr(request.app.state, "tasks", None) is None:
        request.app.state.tasks = tasks
    if getattr(request.app.state, "artifacts", None) is None:
        request.app.state.artifacts = artifacts
    if getattr(request.app.state, "ratings", None) is None:
        request.app.state.ratings = _active_ratings()
    if getattr(request.app.state, "authority_client", None) is None:
        request.app.state.authority_client = authority_client
    return await api_artifact_thumbnail_json(request)


async def artifact_chunk_json(request: Request) -> Response:
    if getattr(request.app.state, "tasks", None) is None:
        request.app.state.tasks = tasks
    if getattr(request.app.state, "artifacts", None) is None:
        request.app.state.artifacts = artifacts
    if getattr(request.app.state, "ratings", None) is None:
        request.app.state.ratings = _active_ratings()
    if getattr(request.app.state, "authority_client", None) is None:
        request.app.state.authority_client = authority_client
    return await api_artifact_chunk_json(request)


async def internal_read_result(request: Request) -> JSONResponse:
    return await read_result(request, artifacts, _active_ratings(), authority_client)


async def internal_clear_rating(request: Request) -> JSONResponse:
    version_id = (request.path_params.get("version_id") or "").strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        body = {}
    project_id = body.get("project_id") or request.headers.get("X-Project-Id") or None
    note = body.get("note") or body.get("reason")
    actor_id = request.headers.get("X-User-Id", "").strip() or body.get("actor_user_id") or body.get("actor_id") or "human"
    store = _active_ratings()
    try:
        resolved_project_id, resolved_task_id = _resolve_rating_target(version_id, project_id)
        rec = store.clear_rating(
            version_id=version_id,
            project_id=resolved_project_id,
            actor_user_id=actor_id,
            note=note,
            task_id=resolved_task_id,
        )
        matched_task = tasks.find_by_artifact_or_task(version_id)
        if matched_task:
            for cid in {matched_task.task_id, matched_task.artifact_id}:
                if cid and cid != version_id:
                    store.clear_rating(
                        version_id=cid,
                        project_id=resolved_project_id,
                        actor_user_id=actor_id,
                        note=note,
                        task_id=resolved_task_id,
                    )
        return JSONResponse(rec)
    except TaskNotFound:
        return JSONResponse({"error": "not_found"}, status_code=404)
    except ContentRatingError as exc:
        return JSONResponse({"error": exc.error_code, "message": exc.message}, status_code=exc.status_code)


async def internal_mark_rating(request: Request) -> JSONResponse:
    version_id = (request.path_params.get("version_id") or "").strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        body = {}
    project_id = body.get("project_id") or request.headers.get("X-Project-Id") or None
    reason = body.get("reason") or body.get("note")
    actor_id = request.headers.get("X-User-Id", "").strip() or body.get("actor_user_id") or body.get("actor_id") or "human"
    store = _active_ratings()
    try:
        resolved_project_id, resolved_task_id = _resolve_rating_target(version_id, project_id)
        rec = store.mark_rating(
            version_id=version_id,
            project_id=resolved_project_id,
            actor_user_id=actor_id,
            reason=reason,
            task_id=resolved_task_id,
        )
        matched_task = tasks.find_by_artifact_or_task(version_id)
        if matched_task:
            for cid in {matched_task.task_id, matched_task.artifact_id}:
                if cid and cid != version_id:
                    store.mark_rating(
                        version_id=cid,
                        project_id=resolved_project_id,
                        actor_user_id=actor_id,
                        reason=reason,
                        task_id=resolved_task_id,
                    )
        return JSONResponse(rec)
    except TaskNotFound:
        return JSONResponse({"error": "not_found"}, status_code=404)
    except ContentRatingError as exc:
        return JSONResponse({"error": exc.error_code, "message": exc.message}, status_code=exc.status_code)


class MCPPathRewriteMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # 兼容直连 /image、/image/ 或 /，重写为 /mcp，使 streamable_http_app 能够无缝匹配
        path = request.url.path
        if path in ("/image", "/image/", "/", "/image/mcp", "/image/mcp/"):
            request.scope["path"] = "/mcp"
        return await call_next(request)


_SR_PUBLIC_PATH_RE = re.compile(
    r"^(?:/image)?/sr(?:/|/new|/tasks/[A-Za-z0-9_-]{1,128}|/static/sr\.(?:css|js))?$"
)


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/internal/muse/collect":
            notice = getattr(request.app.state, "muse_notice", None)
            if notice is None:
                from starlette.responses import Response as EmptyResponse
                return EmptyResponse(status_code=404)
            return await notice.handle(request)
        # Trust identity headers only when Studio's internal bearer is verified.
        tokens = expected_dashboard_tokens()
        auth_header = request.headers.get('authorization', '')
        valid = bool(tokens) and bool(auth_header) and any(
            hmac.compare_digest(auth_header, 'Bearer ' + token) for token in tokens
        )
        caller = {'user_id': request.headers.get('X-User-Id', ''),
                  'organization_id': request.headers.get('X-Organization-Id', '')}
        context = CALLER.set(caller if valid else None)
        binding = None
        if valid and all(len(request.headers.getlist(k)) == 1 for k in
                         ("X-User-Id", "X-Organization-Id", "X-Request-Id", "X-PhotoCraft-Version", "Authorization")):
            binding = (request.headers["X-Request-Id"], request.headers["X-PhotoCraft-Version"])
        spec_context = photocraft_spec.CONTEXT.set(binding)
        try:
            dispatch = getattr(mcp, "muse_execution_dispatch", None)
            if dispatch is not None and valid:
                return await dispatch(request, caller, lambda req: self._dispatch(req, call_next))
            return await self._dispatch(request, call_next)
        finally:
            photocraft_spec.CONTEXT.reset(spec_context)
            CALLER.reset(context)

    async def _dispatch(self, request: Request, call_next):
        path = request.url.path
        # 放行健康检查、独立看板入口（前端自适应 Token 输入）、精确 ImageSR 静态入口、API（内部鉴权）与产物下载；
        # /internal/dashboard/* 绝不在此公开免鉴权，必须携带有效内部 Bearer Token！
        if (
            path in (
                "/health",
                "/image/health",
                "/internal/results/read",
                "/internal/upgrade-drain",
                "/dashboard",
                "/dashboard/",
                "/image/dashboard",
                "/image/dashboard/",
            )
            or path.startswith("/internal/dashboard/")
            or path.startswith("/image/internal/dashboard/")
            or _SR_PUBLIC_PATH_RE.fullmatch(path) is not None
            or path.startswith("/api/")
            or path.startswith("/image/api/")
            or "/artifacts/" in path
        ):
            return await call_next(request)

        tokens = expected_dashboard_tokens()
        if tokens:
            auth_header = request.headers.get("authorization", "")
            query_token = request.query_params.get("token", "")
            valid_header = bool(auth_header) and any(
                hmac.compare_digest(auth_header, f"Bearer {token}") for token in tokens
            )
            valid_query = bool(query_token) and any(
                hmac.compare_digest(query_token, token) for token in tokens
            )
            if not (valid_header or valid_query):
                return JSONResponse({"code": "UNAUTHORIZED", "error": "unauthorized"}, status_code=401)

        return await call_next(request)


def _muse_creation():
    if os.getenv("MUSE_IMAGE_CREATION"):
        from muse_execution import installed_creation
        return installed_creation(mcp, "image", CALLER, expected_dashboard_tokens())
    if getattr(mcp, "muse_execution_policy", None) is None:
        if getattr(mcp, "muse_host", None) is not None:
            raise ValueError("unmanaged_muse_host")
        return contextlib.nullcontext()
    from muse_installation import creation_session
    return creation_session(mcp, "image", expected_dashboard_tokens())


@contextlib.asynccontextmanager
async def _muse_collection(app):
    policy = getattr(mcp, "muse_collection_policy", None)
    notice = None
    if os.getenv("MUSE_IMAGE_COLLECT_TOKEN"):
        if policy is not None:
            raise ValueError("ambiguous_collection_policy")
        from muse_notice import Notice
        policy = notice = Notice("image", expected_dashboard_tokens())
    if policy is None:
        yield
        return
    from muse_collection import collection_session
    async with collection_session("image", policy) as dispatch:
        app.state.muse_collect = dispatch
        if notice is not None:
            app.state.muse_notice = notice
        try:
            yield
        finally:
            if notice is not None:
                del app.state.muse_notice
            del app.state.muse_collect


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    artifacts.ensure_ready()
    tasks.ensure_ready()
    ratings.ensure_ready()
    app.state.tasks = tasks
    app.state.artifacts = artifacts
    app.state.ratings = ratings
    app.state.queue_manager = queue_manager
    app.state.authority_client = authority_client
    if midjourney_channel is not None:
        try:
            await asyncio.to_thread(midjourney_channel.capabilities)
        except Exception:
            pass  # Closed catalog and mismatch status remain observable in health.
    if channel_discovery:
        channel_discovery.start()
    with tasks.execution_owner():
        await queue_manager.start()
        await registry.start()
        faceswap_recovery = (
            asyncio.create_task(_recover_faceswap_results()) if os.environ.get("FACEFUSION_REQUEST_TOKEN") else None
        )
        try:
            if getattr(mcp.session_manager, "_has_started", False):
                mcp.session_manager._has_started = False
            async with mcp.session_manager.run(), _muse_collection(app):
                with _muse_creation():
                    yield
        finally:
            if faceswap_recovery is not None:
                faceswap_recovery.cancel()
                await asyncio.gather(faceswap_recovery, return_exceptions=True)
            if channel_discovery:
                await channel_discovery.stop()
            await registry.stop()
            await queue_manager.stop()


mcp_app = mcp.streamable_http_app(
    json_response=True,
    stateless_http=True,
    transport_security=transport_security_from_environment(),
)
app = Starlette(
    routes=[
        Route("/internal/styles/{action}", style_api.http, methods=["POST"]),
        Route("/health", health, methods=["GET"]),
        Route("/image/health", health, methods=["GET"]),
        Route("/dashboard", dashboard_page, methods=["GET"]),
        Route("/dashboard/", dashboard_page, methods=["GET"]),
        Route("/image/dashboard", dashboard_page, methods=["GET"]),
        Route("/image/dashboard/", dashboard_page, methods=["GET"]),
        Route("/internal/dashboard/declaration", internal_dashboard_declaration, methods=["GET"]),
        Route("/image/internal/dashboard/declaration", internal_dashboard_declaration, methods=["GET"]),
        Route("/internal/dashboard/index", internal_dashboard_index, methods=["GET"]),
        Route("/image/internal/dashboard/index", internal_dashboard_index, methods=["GET"]),
        Route("/internal/dashboard/assets/{asset_path:path}", internal_dashboard_asset, methods=["GET"]),
        Route("/image/internal/dashboard/assets/{asset_path:path}", internal_dashboard_asset, methods=["GET"]),
        Route("/sr", sr_page, methods=["GET"]),
        Route("/sr/", sr_page, methods=["GET"]),
        Route("/sr/new", sr_page, methods=["GET"]),
        Route("/sr/tasks/{task_id}", sr_page, methods=["GET"]),
        Route("/sr/static/{filename}", sr_static_asset, methods=["GET"]),
        Route("/image/sr", sr_page, methods=["GET"]),
        Route("/image/sr/", sr_page, methods=["GET"]),
        Route("/image/sr/new", sr_page, methods=["GET"]),
        Route("/image/sr/tasks/{task_id}", sr_page, methods=["GET"]),
        Route("/image/sr/static/{filename}", sr_static_asset, methods=["GET"]),
        Route("/api/sr/status", api_sr_status, methods=["GET"]),
        Route("/image/api/sr/status", api_sr_status, methods=["GET"]),
        Route("/api/sr/tasks", api_sr_list_tasks, methods=["GET"]),
        Route("/image/api/sr/tasks", api_sr_list_tasks, methods=["GET"]),
        Route("/api/sr/tasks", api_sr_create_task, methods=["POST"]),
        Route("/image/api/sr/tasks", api_sr_create_task, methods=["POST"]),
        Route("/api/sr/tasks/{task_id}", api_sr_get_task, methods=["GET"]),
        Route("/image/api/sr/tasks/{task_id}", api_sr_get_task, methods=["GET"]),
        Route("/api/sr/upload", api_sr_upload, methods=["POST"]),
        Route("/image/api/sr/upload", api_sr_upload, methods=["POST"]),
        Route("/api/capabilities", api_capabilities, methods=["GET"]),
        Route("/image/api/capabilities", api_capabilities, methods=["GET"]),
        Route("/api/tasks", api_list_tasks, methods=["GET"]),
        Route("/image/api/tasks", api_list_tasks, methods=["GET"]),
        Route("/api/tasks/query", api_query_tasks, methods=["POST"]),
        Route("/image/api/tasks/query", api_query_tasks, methods=["POST"]),
        Route("/api/tasks", api_create_task, methods=["POST"]),
        Route("/image/api/tasks", api_create_task, methods=["POST"]),
        Route("/api/tasks/stats", api_task_stats, methods=["GET"]),
        Route("/image/api/tasks/stats", api_task_stats, methods=["GET"]),
        Route("/api/tasks/cleanup", api_cleanup_tasks, methods=["POST"]),
        Route("/image/api/tasks/cleanup", api_cleanup_tasks, methods=["POST"]),
        Route("/api/tasks/{task_id}/title", api_update_task_title, methods=["POST"]),
        Route("/image/api/tasks/{task_id}/title", api_update_task_title, methods=["POST"]),
        *[Route(prefix + "/tasks/{task_id}/order/" + kind, api_order_delivery, methods=["POST"])
          for prefix in ("/api", "/image/api") for kind in ("read", "revalidate", "correct")],
        Route("/api/tasks/{task_id}/order/recover", api_recover_order, methods=["POST"]),
        Route("/image/api/tasks/{task_id}/order/recover", api_recover_order, methods=["POST"]),
        Route("/api/tasks/{task_id}/delete", api_delete_task, methods=["POST"]),
        Route("/image/api/tasks/{task_id}/delete", api_delete_task, methods=["POST"]),
        Route("/api/tasks/{task_id}", api_get_task, methods=["GET"]),
        Route("/image/api/tasks/{task_id}", api_get_task, methods=["GET"]),
        Route("/api/tasks/{task_id}", api_delete_task, methods=["DELETE"]),
        Route("/image/api/tasks/{task_id}", api_delete_task, methods=["DELETE"]),
        Route("/api/tasks/{task_id}/content-rating", api_task_content_rating, methods=["POST"]),
        Route("/image/api/tasks/{task_id}/content-rating", api_task_content_rating, methods=["POST"]),
        Route("/api/artifacts/upload", api_upload_artifact, methods=["POST"]),
        Route("/image/api/artifacts/upload", api_upload_artifact, methods=["POST"]),
        Route("/api/artifacts/{artifact_id}/thumbnail/{edge}", artifact_thumbnail_json, methods=["GET"]),
        Route("/image/api/artifacts/{artifact_id}/thumbnail/{edge}", artifact_thumbnail_json, methods=["GET"]),
        Route("/api/artifacts/{artifact_id}/chunk/{chunk_index}", artifact_chunk_json, methods=["GET"]),
        Route("/image/api/artifacts/{artifact_id}/chunk/{chunk_index}", artifact_chunk_json, methods=["GET"]),
        Route("/artifacts/{artifact_id}/content", artifact_content, methods=["GET", "HEAD"]),
        Route("/image/artifacts/{artifact_id}/content", artifact_content, methods=["GET", "HEAD"]),
        Route("/artifacts/{artifact_id}/thumbnail", artifact_thumbnail, methods=["GET", "HEAD"]),
        Route("/image/artifacts/{artifact_id}/thumbnail", artifact_thumbnail, methods=["GET", "HEAD"]),
        Route("/internal/results/read", internal_read_result, methods=["POST"]),
        Route("/internal/upgrade-drain", internal_upgrade_drain, methods=["POST"]),
        Route("/internal/content-ratings/{version_id}/clear", internal_clear_rating, methods=["POST"]),
        Route("/image/internal/content-ratings/{version_id}/clear", internal_clear_rating, methods=["POST"]),
        Route("/internal/content-ratings/{version_id}/mark", internal_mark_rating, methods=["POST"]),
        Route("/image/internal/content-ratings/{version_id}/mark", internal_mark_rating, methods=["POST"]),
        Mount("/mcp", app=mcp_app),
        Mount("/image", app=mcp_app),
        Mount("/", app=mcp_app),
    ],
    middleware=[
        Middleware(MCPPathRewriteMiddleware),
        Middleware(BearerAuthMiddleware),
    ],
    lifespan=lifespan,
)
app.state.tasks = tasks
app.state.artifacts = artifacts
app.state.ratings = ratings
app.state.queue_manager = queue_manager
