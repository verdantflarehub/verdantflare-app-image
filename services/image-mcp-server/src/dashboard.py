from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import httpx
import json
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .providers.google_flow import DEFAULT_FLOW_MODEL
from .budget import obsolete
from .artifacts import ArtifactError, ArtifactNotFound, ArtifactStore, etag_matches
from .channel_authority import CALLER, authorize
from .content_rating import ContentRatingError, include_nsfw_from_headers
from .outputs import (
    OutputResolutionError,
    build_task_outputs,
    collect_ordered_output_specs,
    find_owning_task_for_artifact,
    list_task_output_ids,
)
from .muse import catalog_notices
from .tasks import MAX_SQLITE_INT, TaskConflict, TaskNotFound, TaskStillExecuting, TaskStore, parse_sort_cursor

STATIC_HTML_PATH = Path(__file__).parent / "static" / "index.html"
STATIC_ROOT_PATH = Path(__file__).parent / "static"
DEFAULT_PYPROJECT_PATH = Path(__file__).resolve().parents[1] / "pyproject.toml"
WUJIE_CHUNK_RAW_BYTES = 1_572_864  # 1.5 MiB raw (~2.0 MiB base64 JSON, under Studio 4 MiB cap)
_STRICT_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_SAFE_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$")
_DASHBOARD_MIME_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
}


def canonical_dashboard_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def resolve_dashboard_app_version(
    env: Mapping[str, str] | None = None,
    *,
    pyproject_path: Path | None = None,
) -> str:
    effective_env = os.environ if env is None else env
    for key in ("IMAGE_MCP_SERVICE_VERSION", "SERVICE_VERSION"):
        raw = str(effective_env.get(key) or "").strip()
        if raw:
            cleaned = raw[1:] if raw.startswith("v") else raw
            cleaned = cleaned.split("-", 1)[0].split("+", 1)[0]
            if _STRICT_SEMVER_RE.fullmatch(cleaned):
                return cleaned
    target_pyproject = DEFAULT_PYPROJECT_PATH if pyproject_path is None else pyproject_path
    if target_pyproject.is_file():
        parsed = tomllib.loads(target_pyproject.read_text(encoding="utf-8"))
        project_ver = str((parsed.get("project") or {}).get("version") or "").strip()
        cleaned = project_ver[1:] if project_ver.startswith("v") else project_ver
        cleaned = cleaned.split("-", 1)[0].split("+", 1)[0]
        if _STRICT_SEMVER_RE.fullmatch(cleaned):
            return cleaned
    return "0.2.128"


def build_wujie_dashboard_bundle(
    app_version: str | None = None,
    *,
    html_path: Path | None = None,
) -> dict[str, Any]:
    resolved_version = app_version or resolve_dashboard_app_version()
    if not _STRICT_SEMVER_RE.fullmatch(resolved_version):
        raise ValueError("invalid_dashboard_app_version")
    entry_file = STATIC_HTML_PATH if html_path is None else html_path
    html_text = entry_file.read_text(encoding="utf-8").replace("\r\n", "\n")
    if entry_file == STATIC_HTML_PATH:
        # Materialize a single integrity-checked, offline Wujie entry.
        for suffix in ("css", "js"):
            source = entry_file.with_name("creation." + suffix).read_text(encoding="utf-8")
            html_text = html_text.replace("/* inline:creation." + suffix + " */", source)
    html_bytes = html_text.encode("utf-8")
    files: dict[str, bytes] = {"index.html": html_bytes}
    index_payload = {
        "schemaVersion": 1,
        "files": {
            name: hashlib.sha256(data).hexdigest()
            for name, data in sorted(files.items())
        },
    }
    index_bytes = canonical_dashboard_json(index_payload)
    artifact_digest = "sha256:" + hashlib.sha256(index_bytes).hexdigest()
    declaration_payload = {
        "schemaVersion": 1,
        "appId": "image-mcp",
        "appVersion": resolved_version,
        "dashboard": {
            "entryRef": "dashboard/index.html",
            "artifactDigest": artifact_digest,
            "adapter": "wujie",
            "sdkMajor": 1,
            "minimumSdkVersion": "1.1.0",
            "requiredCapabilities": ["app.request", "navigation.request"],
            "optionalCapabilities": ["navigation.openApp", "image.creation"],
            "appApiPolicyRef": "image-mcp-dashboard-v1",
            "keepAlive": True,
        },
    }
    declaration_bytes = canonical_dashboard_json(declaration_payload)
    declaration_digest = "sha256:" + hashlib.sha256(declaration_bytes).hexdigest()
    return {
        "files": files,
        "index": index_payload,
        "index_bytes": index_bytes,
        "artifact_digest": artifact_digest,
        "declaration": declaration_payload,
        "declaration_bytes": declaration_bytes,
        "declaration_digest": declaration_digest,
    }

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VerdantFlare Image Station - 任务监控看板</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            brand: { 50: '#ecfdf5', 500: '#10b981', 600: '#059669', 900: '#064e3b' }
          }
        }
      }
    }
  </script>
  <style>
    @keyframes pulse-slow { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
    .animate-pulse-slow { animation: pulse-slow 2s cubic-bezier(0.4, 0, 0.6, 1) infinite; }
  </style>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans antialiased">
  <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
    <!-- Header -->
    <header class="flex flex-col md:flex-row md:items-center md:justify-between pb-6 border-b border-slate-800 gap-4">
      <div>
        <div class="flex items-center gap-3">
          <span class="inline-flex items-center justify-center p-2 bg-emerald-500/10 text-emerald-400 rounded-lg border border-emerald-500/20">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"></path>
            </svg>
          </span>
          <div>
            <h1 class="text-xl font-bold tracking-tight text-white">VerdantFlare Image Station</h1>
            <p class="text-xs text-slate-400">异步任务排队与双核生图状态监控</p>
          </div>
        </div>
      </div>

      <div class="flex items-center gap-3">
        <div class="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-300">
          <span id="pollIndicator" class="w-2 h-2 rounded-full bg-emerald-500 animate-ping"></span>
          <span id="pollText">实时轮询中</span>
        </div>
        <button id="togglePollBtn" onclick="togglePolling()" class="px-3 py-1.5 text-xs bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg border border-slate-700 transition">
          暂停刷新
        </button>
        <button onclick="fetchData()" class="px-3 py-1.5 text-xs bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg font-medium transition flex items-center gap-1.5">
          <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"></path></svg>
          立即刷新
        </button>
      </div>
    </header>

    <!-- Stats Cards -->
    <div class="grid grid-cols-2 md:grid-cols-5 gap-4 my-6">
      <div class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-4">
        <div class="text-xs font-medium text-slate-400">⏳ 排队中 (Queued)</div>
        <div class="text-2xl font-bold mt-1 text-amber-400" id="statQueued">0</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-4">
        <div class="text-xs font-medium text-slate-400">⚡ 执行中 (Running)</div>
        <div class="text-2xl font-bold mt-1 text-sky-400" id="statRunning">0</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-4">
        <div class="text-xs font-medium text-slate-400">✅ 已完成 (Completed)</div>
        <div class="text-2xl font-bold mt-1 text-emerald-400" id="statCompleted">0</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-4">
        <div class="text-xs font-medium text-slate-400">❌ 已失败 (Failed)</div>
        <div class="text-2xl font-bold mt-1 text-rose-400" id="statFailed">0</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-4 col-span-2 md:col-span-1">
        <div class="text-xs font-medium text-slate-400">⏱️ 平均生成耗时</div>
        <div class="text-2xl font-bold mt-1 text-purple-400" id="statAvgDuration">0.0s</div>
      </div>
    </div>

    <!-- Filter Bar -->
    <div class="bg-slate-900/40 border border-slate-800/60 rounded-xl p-3.5 mb-6 flex flex-wrap items-center justify-between gap-3 text-xs">
      <div class="flex flex-wrap items-center gap-3">
        <div class="flex items-center gap-1.5">
          <span class="text-slate-400 font-medium">状态:</span>
          <select id="filterStatus" onchange="fetchData()" class="bg-slate-800 border border-slate-700 text-slate-200 rounded-lg px-2.5 py-1 focus:outline-none focus:border-emerald-500">
            <option value="">全部状态</option>
            <option value="queued">排队中</option>
            <option value="running">执行中</option>
            <option value="completed">已完成</option>
            <option value="failed">已失败</option>
          </select>
        </div>

        <div class="flex items-center gap-1.5">
          <span class="text-slate-400 font-medium">引擎:</span>
          <select id="filterEngine" onchange="fetchData()" class="bg-slate-800 border border-slate-700 text-slate-200 rounded-lg px-2.5 py-1 focus:outline-none focus:border-emerald-500">
            <option value="">全部引擎</option>
            <option value="gemini">Gemini</option>
            <option value="codex">Codex</option>
          </select>
        </div>

        <div class="flex items-center gap-1.5">
          <span class="text-slate-400 font-medium">项目:</span>
          <input type="text" id="filterProject" placeholder="项目 ID..." onkeyup="if(event.key==='Enter') fetchData()" class="bg-slate-800 border border-slate-700 text-slate-200 rounded-lg px-2.5 py-1 placeholder-slate-500 focus:outline-none focus:border-emerald-500 w-32">
        </div>
      </div>

      <div class="text-slate-500 text-xs" id="totalTasksCount">共 0 条任务记录</div>
    </div>

    <!-- Tasks Table -->
    <div class="bg-slate-900/60 border border-slate-800 rounded-xl overflow-hidden shadow-xl">
      <div class="overflow-x-auto">
        <table class="w-full text-left text-xs text-slate-300">
          <thead class="bg-slate-900/90 text-slate-400 uppercase font-semibold border-b border-slate-800 tracking-wider">
            <tr>
              <th class="px-4 py-3">任务 ID</th>
              <th class="px-4 py-3">引擎 / 模型</th>
              <th class="px-4 py-3">提示词摘要</th>
              <th class="px-4 py-3">状态</th>
              <th class="px-4 py-3">耗时</th>
              <th class="px-4 py-3">创建时间</th>
              <th class="px-4 py-3 text-right">操作</th>
            </tr>
          </thead>
          <tbody id="tasksBody" class="divide-y divide-slate-800/60">
            <tr>
              <td colspan="7" class="px-4 py-8 text-center text-slate-500">加载中...</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Detail Modal -->
  <div id="detailModal" class="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm hidden flex items-center justify-center p-4">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl max-w-2xl w-full p-6 shadow-2xl relative max-h-[90vh] overflow-y-auto">
      <button onclick="closeModal()" class="absolute top-4 right-4 text-slate-400 hover:text-white p-1 rounded-lg hover:bg-slate-800 transition">
        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>
      </button>
      <h3 class="text-base font-bold text-white mb-4 flex items-center gap-2">
        <span>任务详情</span>
        <span id="modalTaskIdBadge" class="text-xs font-mono font-normal text-slate-400"></span>
      </h3>

      <div class="space-y-4 text-xs">
        <div id="modalImageContainer" class="rounded-xl overflow-hidden bg-slate-950 border border-slate-800 flex items-center justify-center min-h-[220px] max-h-[380px]">
          <img id="modalImg" src="" alt="Output Preview" class="max-h-[380px] w-auto object-contain hidden" />
          <div id="modalImgPlaceholder" class="text-slate-500">暂无图片产物</div>
        </div>

        <div class="grid grid-cols-2 gap-3 bg-slate-950/60 p-3 rounded-xl border border-slate-800/80 font-mono text-[11px]">
          <div><span class="text-slate-500">引擎:</span> <span id="modalEngine" class="text-slate-200"></span></div>
          <div><span class="text-slate-500">模型:</span> <span id="modalModel" class="text-slate-200"></span></div>
          <div><span class="text-slate-500">耗时:</span> <span id="modalDuration" class="text-slate-200"></span></div>
          <div><span class="text-slate-500">状态:</span> <span id="modalStatus" class="text-slate-200"></span></div>
          <div class="col-span-2 truncate"><span class="text-slate-500">Artifact ID:</span> <span id="modalArtifactId" class="text-emerald-400"></span></div>
        </div>

        <div>
          <div class="text-slate-400 font-medium mb-1">提示词 (Prompt):</div>
          <div id="modalPrompt" class="bg-slate-950 p-3 rounded-lg border border-slate-800 text-slate-300 whitespace-pre-wrap max-h-28 overflow-y-auto"></div>
        </div>

        <div id="modalErrorBox" class="hidden">
          <div class="text-rose-400 font-medium mb-1">错误原因:</div>
          <div id="modalError" class="bg-rose-950/40 border border-rose-900/60 p-3 rounded-lg text-rose-300 font-mono"></div>
        </div>

        <div class="flex justify-end gap-2 pt-2">
          <a id="modalDownloadBtn" href="#" target="_blank" class="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg font-medium transition hidden">
            下载原图
          </a>
        </div>
      </div>
    </div>
  </div>

  <script>
    let pollInterval = null;
    let isPolling = true;

    function getAuthToken() {
      const urlParams = new URLSearchParams(window.location.search);
      return urlParams.get('token') || localStorage.getItem('image_mcp_token') || '';
    }

    function getHeaders() {
      const token = getAuthToken();
      return token ? { 'Authorization': `Bearer ${token}` } : {};
    }

    async function fetchData() {
      const status = document.getElementById('filterStatus').value;
      const engine = document.getElementById('filterEngine').value;
      const project = document.getElementById('filterProject').value.trim();

      const params = new URLSearchParams({ limit: '50', offset: '0' });
      if (status) params.append('status', status);
      if (engine) params.append('engine', engine);
      if (project) params.append('project_id', project);

      try {
        const [tasksResp, statsResp] = await Promise.all([
          fetch(`/api/tasks?${params.toString()}`, { headers: getHeaders() }),
          fetch('/api/tasks/stats', { headers: getHeaders() })
        ]);

        if (tasksResp.status === 401 || statsResp.status === 401) {
          const userToken = prompt('请输入访问鉴权 Token (IMAGE_MCP_BEARER_TOKEN):');
          if (userToken) {
            localStorage.setItem('image_mcp_token', userToken.trim());
            fetchData();
          }
          return;
        }

        const tasksData = await tasksResp.json();
        const statsData = await statsResp.json();

        updateStats(statsData);
        renderTasks(tasksData.tasks || []);
        document.getElementById('totalTasksCount').innerText = `共 ${tasksData.total || 0} 条任务记录`;
      } catch (err) {
        console.error('获取数据失败:', err);
      }
    }

    function updateStats(s) {
      document.getElementById('statQueued').innerText = s.queued || 0;
      document.getElementById('statRunning').innerText = s.running || 0;
      document.getElementById('statCompleted').innerText = s.completed || 0;
      document.getElementById('statFailed').innerText = s.failed || 0;
      document.getElementById('statAvgDuration').innerText = `${s.avg_duration || 0}s`;
    }

    function renderTasks(tasks) {
      const tbody = document.getElementById('tasksBody');
      if (!tasks.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="px-4 py-8 text-center text-slate-500">暂无任务记录</td></tr>';
        return;
      }

      tbody.innerHTML = tasks.map(t => {
        const badgeColor = {
          'queued': 'bg-amber-500/10 text-amber-400 border-amber-500/20',
          'running': 'bg-sky-500/10 text-sky-400 border-sky-500/20 animate-pulse',
          'completed': 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
          'failed': 'bg-rose-500/10 text-rose-400 border-rose-500/20',
          'canceled': 'bg-slate-500/10 text-slate-400 border-slate-500/20',
        }[t.status] || 'bg-slate-800 text-slate-400';

        const statusLabel = {
          'queued': '⏳ 排队中',
          'running': '⚡ 执行中',
          'completed': '✅ 已完成',
          'failed': '❌ 失败',
          'canceled': '⏹️ 已取消'
        }[t.status] || t.status;

        const dur = t.duration_seconds > 0 ? `${Math.round(t.duration_seconds)}s` : '--';
        const dateStr = t.created_at ? new Date(t.created_at).toLocaleTimeString() : '--';
        const engineLabel = t.engine === 'gemini' ? 'Gemini' : 'Codex';
        const modelLabel = t.model || (t.engine === 'gemini' ? 'gemini-3.1-f' : 'gpt-image-2.6-sunburst');

        return `
          <tr class="hover:bg-slate-800/40 transition">
            <td class="px-4 py-3 font-mono font-medium text-slate-300">${t.task_id}</td>
            <td class="px-4 py-3">
              <span class="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-slate-800 text-slate-300 border border-slate-700">
                ${engineLabel} · ${modelLabel}
              </span>
            </td>
            <td class="px-4 py-3 max-w-xs truncate text-slate-400" title="${t.prompt_preview || ''}">
              ${t.prompt_preview || '--'}
            </td>
            <td class="px-4 py-3">
              <span class="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ${badgeColor}">
                ${statusLabel}
              </span>
            </td>
            <td class="px-4 py-3 font-mono text-slate-400">${dur}</td>
            <td class="px-4 py-3 text-slate-400">${dateStr}</td>
            <td class="px-4 py-3 text-right">
              <button onclick='viewTask(${JSON.stringify(t)})' class="px-2.5 py-1 text-xs bg-slate-800 hover:bg-slate-700 text-slate-200 rounded border border-slate-700 transition">
                查看
              </button>
            </td>
          </tr>
        `;
      }).join('');
    }

    function viewTask(t) {
      document.getElementById('modalTaskIdBadge').innerText = t.task_id;
      document.getElementById('modalEngine').innerText = t.engine;
      document.getElementById('modalModel').innerText = t.model || '--';
      document.getElementById('modalDuration').innerText = t.duration_seconds ? `${Math.round(t.duration_seconds)}s` : '--';
      document.getElementById('modalStatus').innerText = t.status;
      document.getElementById('modalArtifactId').innerText = t.artifact_id || '未生成';
      document.getElementById('modalPrompt').innerText = (t.request_params && t.request_params.prompt) || t.prompt_preview || '--';

      const img = document.getElementById('modalImg');
      const placeholder = document.getElementById('modalImgPlaceholder');
      const dlBtn = document.getElementById('modalDownloadBtn');
      const errBox = document.getElementById('modalErrorBox');

      if (t.artifact_id) {
        const token = getAuthToken();
        const srcUrl = `/artifacts/${t.artifact_id}/content` + (token ? `?token=${token}` : '');
        img.src = srcUrl;
        img.classList.remove('hidden');
        placeholder.classList.add('hidden');
        dlBtn.href = srcUrl;
        dlBtn.classList.remove('hidden');
      } else {
        img.classList.add('hidden');
        placeholder.classList.remove('hidden');
        dlBtn.classList.add('hidden');
      }

      if (t.error) {
        document.getElementById('modalError').innerText = t.error;
        errBox.classList.remove('hidden');
      } else {
        errBox.classList.add('hidden');
      }

      document.getElementById('detailModal').classList.remove('hidden');
    }

    function closeModal() {
      document.getElementById('detailModal').classList.add('hidden');
    }

    function togglePolling() {
      isPolling = !isPolling;
      const indicator = document.getElementById('pollIndicator');
      const text = document.getElementById('pollText');
      const btn = document.getElementById('togglePollBtn');

      if (isPolling) {
        indicator.className = 'w-2 h-2 rounded-full bg-emerald-500 animate-ping';
        text.innerText = '实时轮询中';
        btn.innerText = '暂停刷新';
        startPolling();
      } else {
        indicator.className = 'w-2 h-2 rounded-full bg-slate-500';
        text.innerText = '已暂停';
        btn.innerText = '开启轮询';
        clearInterval(pollInterval);
      }
    }

    function startPolling() {
      clearInterval(pollInterval);
      pollInterval = setInterval(fetchData, 3000);
    }

    document.addEventListener('DOMContentLoaded', () => {
      fetchData();
      startPolling();
    });
  </script>
</body>
</html>
"""


def expected_dashboard_tokens(env: Mapping[str, str] | None = None) -> list[str]:
    effective_env = os.environ if env is None else env
    tokens: list[str] = []
    for key in ("STUDIO_APP_IMAGE_MCP_TOKEN", "IMAGE_MCP_BEARER_TOKEN"):
        val = str(effective_env.get(key) or "").strip()
        if val and val not in tokens:
            tokens.append(val)
    return tokens


def check_internal_bearer_only(request: Request) -> bool:
    tokens = expected_dashboard_tokens()
    if not tokens:
        return False
    values = request.headers.getlist("authorization")
    if len(values) != 1:
        return False
    auth_header = values[0]
    return any(hmac.compare_digest(auth_header, f"Bearer {token}") for token in tokens)


def check_auth(request: Request) -> bool:
    tokens = expected_dashboard_tokens()
    if not tokens:
        return True

    # 1. Check Header
    auth_header = request.headers.get("authorization", "")
    if auth_header and any(hmac.compare_digest(auth_header, f"Bearer {token}") for token in tokens):
        return True

    # 2. Check Query Param
    query_token = request.query_params.get("token", "")
    if query_token and any(hmac.compare_digest(query_token, token) for token in tokens):
        return True

    # 3. Check X-MCP-Token Header
    x_token = request.headers.get("x-mcp-token", "")
    if x_token and any(hmac.compare_digest(x_token, token) for token in tokens):
        return True

    return False


def _unauthorized_json() -> JSONResponse:
    return JSONResponse(
        {"code": "UNAUTHORIZED", "error": "unauthorized"},
        status_code=401,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


async def internal_dashboard_declaration(request: Request) -> Response:
    if not check_internal_bearer_only(request):
        return _unauthorized_json()
    bundle = await asyncio.to_thread(build_wujie_dashboard_bundle)
    return Response(
        content=bundle["declaration_bytes"],
        media_type="application/json",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


async def internal_dashboard_index(request: Request) -> Response:
    if not check_internal_bearer_only(request):
        return _unauthorized_json()
    bundle = await asyncio.to_thread(build_wujie_dashboard_bundle)
    return Response(
        content=bundle["index_bytes"],
        media_type="application/json",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


async def internal_dashboard_asset(request: Request) -> Response:
    if not check_internal_bearer_only(request):
        return _unauthorized_json()
    asset_path = str(request.path_params.get("asset_path") or "").strip()
    if (
        not asset_path
        or not _SAFE_ASSET_NAME_RE.fullmatch(asset_path)
        or any(not part or part in (".", "..") or part.startswith(".") for part in asset_path.split("/"))
    ):
        return JSONResponse(
            {"code": "ASSET_NOT_FOUND", "error": "asset_not_found"},
            status_code=404,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    bundle = await asyncio.to_thread(build_wujie_dashboard_bundle)
    raw = bundle["files"].get(asset_path)
    mime = _DASHBOARD_MIME_TYPES.get(Path(asset_path).suffix.lower())
    if raw is None or mime is None:
        return JSONResponse(
            {"code": "ASSET_NOT_FOUND", "error": "asset_not_found"},
            status_code=404,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    return Response(
        content=raw,
        media_type=mime,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


async def dashboard_page(request: Request) -> Response:
    if STATIC_HTML_PATH.exists():
        st = STATIC_HTML_PATH.stat()
        etag = f'"img-dash-{st.st_mtime_ns}-{st.st_size}"'
        headers = {
            "Cache-Control": "private, no-cache",
            "ETag": etag,
            "X-Content-Type-Options": "nosniff",
        }
        if etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        content = await asyncio.to_thread(STATIC_HTML_PATH.read_text, encoding="utf-8")
        return HTMLResponse(content, headers=headers)
    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
        "X-Content-Type-Options": "nosniff",
    }
    return HTMLResponse(DASHBOARD_HTML, headers=headers)


def _extract_verified_caller(request: Request) -> dict[str, str] | None:
    caller = CALLER.get()
    if isinstance(caller, dict):
        uid = str(caller.get("user_id") or "").strip()
        oid = str(caller.get("organization_id") or "").strip()
        if uid or oid:
            return {"user_id": uid, "organization_id": oid}
    uid = request.headers.get("x-user-id", "").strip()
    oid = request.headers.get("x-organization-id", "").strip()
    if uid or oid:
        return {"user_id": uid, "organization_id": oid}
    return None


def _saved_task_org(task: Any) -> str | None:
    req_params = getattr(task, "request_params", None) or {}
    saved = str((req_params.get("channel_authority") or {}).get("organization_id") or "").strip()
    return saved or None


def _project_config_error() -> JSONResponse | None:
    url = os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip()
    token = os.environ.get("IMAGE_PROJECT_SERVICE_TOKEN", "").strip()
    if bool(url) != bool(token):
        return JSONResponse({"code": "AUTHORITY_UNAVAILABLE", "error": "project_configuration_incomplete"},
                            status_code=503, headers={"Cache-Control": "no-store"})
    return None


def _muse_viewer() -> tuple[str, str]:
    # Only the middleware can attest the caller. Query tokens and raw headers
    # alone must not expose a personal order.
    actor = CALLER.get() or {}
    if not _is_project_auth_active():
        return "", ""
    return actor.get("organization_id") or "", actor.get("user_id") or ""


def _authorize_dashboard_project(
    request: Request,
    project_id: str,
    *,
    saved_org: str | None = None,
    task: Any = None,
    require_write: bool = False,
) -> JSONResponse | None:
    """Enforce project-level authorization when Project service or caller identity context is active."""
    no_store = {"Cache-Control": "no-store"}
    caller = _extract_verified_caller(request)
    personal = getattr(task, "engine", None) == "muse"
    if personal:
        org, user = _muse_viewer()
        owner = (task.request_params or {}).get("channel_authority") or {}
        if not org or not user or (owner.get("organization_id"), owner.get("user_id")) != (org, user):
            return JSONResponse({"code": "ACCESS_DENIED", "error": "access_denied"}, status_code=403, headers=no_store)
    error = _project_config_error()
    if error is not None:
        return error
    if _is_project_auth_active():
        authority_client = getattr(request.app.state, "authority_client", None)
        if authority_client is None:
            from .channel_authority import create_client
            authority_client = create_client()
            request.app.state.authority_client = authority_client
        try:
            verified = authorize(authority_client, project_id, caller, require_write=require_write)
        except ValueError as exc:
            code = str(exc)
            if code == "verified_studio_identity_required":
                return JSONResponse({"code": "UNAUTHORIZED", "error": "unauthorized"}, status_code=401, headers=no_store)
            if code == "project_access_denied":
                return JSONResponse({"code": "ACCESS_DENIED", "error": "access_denied"}, status_code=403, headers=no_store)
            return JSONResponse({"code": "AUTHORITY_UNAVAILABLE", "error": code}, status_code=503, headers=no_store)
        if personal and (verified.get("organization_id"), verified.get("user_id")) != (org, user):
            return JSONResponse({"code": "ACCESS_DENIED", "error": "access_denied"}, status_code=403, headers=no_store)
        if saved_org and str(verified.get("organization_id") or "").strip() != saved_org:
            return JSONResponse({"code": "ACCESS_DENIED", "error": "access_denied"}, status_code=403, headers=no_store)
        return None
    if caller is not None and saved_org:
        caller_org = str(caller.get("organization_id") or "").strip()
        if caller_org and caller_org != saved_org:
            return JSONResponse({"code": "ACCESS_DENIED", "error": "access_denied"}, status_code=403, headers=no_store)
    return None


def _is_project_auth_active() -> bool:
    return bool(
        os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip()
        and os.environ.get("IMAGE_PROJECT_SERVICE_TOKEN", "").strip()
    )


def _infer_recent_writable_project(request: Request) -> str:
    """When project_id is omitted or 'default' under active project auth, infer caller's recent writable project."""
    if not _is_project_auth_active():
        return "default"
    if _authorize_dashboard_project(request, "default", require_write=True) is None:
        return "default"
    tasks_store = getattr(request.app.state, "tasks", None)
    if tasks_store is None or not hasattr(tasks_store, "list_tasks"):
        return "default"
    try:
        records, _ = tasks_store.list_tasks(limit=50, include_nsfw=True, muse_viewer=_muse_viewer())
    except TypeError:
        records, _ = tasks_store.list_tasks(limit=50)
    checked: set[tuple[str, str | None]] = set()
    for rec in records:
        cand_proj = str(getattr(rec, "project_id", "") or "").strip()
        if not cand_proj or cand_proj == "default":
            continue
        key = (cand_proj, _saved_task_org(rec))
        if key in checked:
            continue
        checked.add(key)
        if _authorize_dashboard_project(
            request, cand_proj, saved_org=key[1], require_write=True
        ) is None:
            return cand_proj
    return "default"


def _is_single_output_task(record: Any, tasks_store: Any = None, artifacts_store: Any = None) -> bool:
    if tasks_store is not None and hasattr(tasks_store, "list_task_outputs"):
        try:
            rows = tasks_store.list_task_outputs(record.task_id)
            if len(rows) > 1:
                return False
        except Exception:
            pass
    req_meta = (record.request_params or {}).get("metadata")
    if isinstance(req_meta, dict):
        if len(req_meta.get("extra_artifact_ids") or []) > 0:
            return False
        if len(req_meta.get("candidates") or []) > 1:
            return False
    if artifacts_store is not None and record.artifact_id:
        try:
            art = artifacts_store.get(record.artifact_id, record.project_id)
            meta = art.metadata if isinstance(art.metadata, dict) else {}
            if len(meta.get("extra_artifact_ids") or []) > 0:
                return False
            if len(meta.get("candidates") or []) > 1:
                return False
        except Exception:
            pass
    return True


def _apply_primary_media_fields(value: dict[str, Any], art_or_output: Any) -> None:
    if isinstance(art_or_output, dict):
        media_info: dict[str, Any] = {}
        for k in ("width", "height", "format", "media_type", "sha256"):
            if art_or_output.get(k) not in (None, ""):
                media_info[k] = art_or_output[k]
        size_b = art_or_output.get("size_bytes") or 0
        if size_b > 0:
            media_info["size_bytes"] = size_b
            media_info["sizeBytes"] = size_b
        value["media"] = media_info
        if "width" in media_info:
            value["outputWidth"] = media_info["width"]
        if "height" in media_info:
            value["outputHeight"] = media_info["height"]
        if "format" in media_info:
            value["outputFormat"] = media_info["format"]
        if "size_bytes" in media_info:
            value["outputSizeBytes"] = media_info["size_bytes"]
        if "media_type" in media_info:
            value["outputMediaType"] = media_info["media_type"]
        if "sha256" in media_info:
            value["outputSha256"] = media_info["sha256"]
        return
    metadata = art_or_output.metadata or {}
    media_info = {
        k: metadata[k]
        for k in ("width", "height", "format")
        if k in metadata and metadata[k] is not None and metadata[k] != ""
    }
    if art_or_output.size_bytes and art_or_output.size_bytes > 0:
        media_info["size_bytes"] = art_or_output.size_bytes
        media_info["sizeBytes"] = art_or_output.size_bytes
    if art_or_output.media_type:
        media_info["media_type"] = art_or_output.media_type
    if art_or_output.sha256:
        media_info["sha256"] = art_or_output.sha256
    value["media"] = media_info
    if "width" in media_info:
        value["outputWidth"] = media_info["width"]
    if "height" in media_info:
        value["outputHeight"] = media_info["height"]
    if "format" in media_info:
        value["outputFormat"] = media_info["format"]
    if "size_bytes" in media_info:
        value["outputSizeBytes"] = media_info["size_bytes"]
    if art_or_output.media_type:
        value["outputMediaType"] = art_or_output.media_type
    if art_or_output.sha256:
        value["outputSha256"] = art_or_output.sha256


def _enrich_task_dict(
    record: Any,
    artifacts_store: ArtifactStore,
    ratings_store: Any,
    *,
    ratings_bulk: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
    tasks_store: Any = None,
    include_outputs: bool = False,
    include_nsfw: bool = True,
    viewer: dict[str, str] | None = None,
) -> dict[str, Any]:
    value = record.to_dict()
    sort_cursor = getattr(record, "sort_cursor", None)
    if sort_cursor:
        value["sort_cursor"] = sort_cursor

    is_partial_failed = (
        record.status == "failed"
        and (
            record.error == "partial_persistence"
            or (record.request_params or {}).get("error_code") == "partial_persistence"
        )
    )

    if include_outputs and (record.status == "completed" or is_partial_failed):
        visible_outputs, total_count, primary_art, merged_meta = build_task_outputs(
            record,
            artifacts_store,
            tasks_store,
            ratings_store,
            include_nsfw=include_nsfw,
            strict=(record.status == "completed"),
            include_ui_rating=True,
            ratings_bulk=ratings_bulk,
        )
        value["outputs"] = visible_outputs
        value["received_count"] = len(visible_outputs)
        if is_partial_failed:
            value["error_code"] = "partial_persistence"
            value["available_count"] = len(visible_outputs)
        if merged_meta:
            existing_meta = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
            value["metadata"] = {**existing_meta, **merged_meta}
            for k in ("channel_call_id", "upstream_request_count", "provider_response_id"):
                if k in merged_meta and merged_meta[k] is not None:
                    value[k] = merged_meta[k]
        if visible_outputs:
            first_out = visible_outputs[0]
            # Never leak an individually NSFW-hidden primary artifact in top-level fields.
            if not include_nsfw and record.artifact_id and first_out["artifact_id"] != record.artifact_id:
                value["artifact_id"] = first_out["artifact_id"]
                _apply_primary_media_fields(value, first_out)
            elif primary_art is not None:
                _apply_primary_media_fields(value, primary_art)
            else:
                _apply_primary_media_fields(value, first_out)
        elif primary_art is not None and include_nsfw:
            _apply_primary_media_fields(value, primary_art)
    else:
        primary_art = None
        if record.artifact_id:
            try:
                primary_art = artifacts_store.get(record.artifact_id, record.project_id)
                _apply_primary_media_fields(value, primary_art)
            except (OSError, ValueError, KeyError, ArtifactNotFound):
                pass
        # List summary: attach visible received_count without loading extra output files.
        if record.status == "completed" or is_partial_failed:
            specs, _, merged_meta = collect_ordered_output_specs(
                record, artifacts_store, tasks_store, strict_primary=False
            )
            single_output = len(specs) <= 1
            visible_ids: list[str] = []
            for spec in specs:
                aid = spec["artifact_id"]
                if not include_nsfw and ratings_store is not None:
                    if ratings_bulk is not None:
                        by_ver, _ = ratings_bulk
                        rrec = by_ver.get(aid) or (by_ver.get(record.task_id) if single_output else None)
                        if rrec and rrec.get("rating") == "nsfw":
                            continue
                    else:
                        if ratings_store.is_nsfw(aid, allow_task_fallback=False) or (
                            single_output and ratings_store.is_nsfw(record.task_id, allow_task_fallback=False)
                        ):
                            continue
                visible_ids.append(aid)
            value["received_count"] = len(visible_ids)
            if is_partial_failed:
                value["error_code"] = "partial_persistence"
                value["available_count"] = len(visible_ids)
            if not include_nsfw and visible_ids and record.artifact_id and visible_ids[0] != record.artifact_id:
                value["artifact_id"] = visible_ids[0]
                try:
                    alt_art = artifacts_store.get(visible_ids[0], record.project_id)
                    _apply_primary_media_fields(value, alt_art)
                except (OSError, ValueError, KeyError, ArtifactNotFound):
                    pass

    if ratings_store is not None:
        single_out = _is_single_output_task(record, tasks_store, artifacts_store)
        target_vid = value.get("artifact_id") or record.artifact_id
        if ratings_bulk is not None:
            by_version, _ = ratings_bulk
            matched = by_version.get(target_vid) if target_vid else None
            if matched is None and single_out:
                matched = by_version.get(record.task_id)
            value.update(ratings_store.format_ui_fields(matched, can_write=True))
        else:
            rec_rating = ratings_store.get(target_vid, allow_task_fallback=False)
            if rec_rating.get("rating") == "unrated" and single_out:
                task_rating = ratings_store.get(record.task_id, allow_task_fallback=False)
                if task_rating.get("rating") != "unrated":
                    rec_rating = task_rating
            value.update(ratings_store.format_ui_fields(rec_rating, can_write=True))
    owner = (record.request_params or {}).get("channel_authority") or {}
    if viewer and owner.get("user_id") != viewer.get("user_id"):
        # Keep the visible result and creative settings, never the original
        # submission identity, retry key, private inputs or channel metadata.
        value["request_params"] = {k: v for k, v in (record.request_params or {}).items()
                                   if k in {"prompt", "model", "aspect_ratio", "resolution", "size"}}
        for key in ("idempotency_key", "metadata", "channel_call_id", "provider_response_id"):
            value.pop(key, None)
        for item in [value, *value.get("outputs", [])]:
            item.update(can_mark_rating=False, can_clear_rating=False)
    return value


def _get_list_capabilities(queue_manager: Any) -> Any:
    try:
        return queue_manager.capabilities(allow_stale=True)
    except TypeError:
        return queue_manager.capabilities()


class _HistoryAccessError(Exception):
    """A failed authority check cannot be treated as an empty or partial page."""

    def __init__(self, response: Response):
        self.response = response


def _history_scope(request: Request, project_id: str | None = None, *, orders: bool = False) -> dict[str, Any]:
    error = _project_config_error()
    if error is not None:
        raise _HistoryAccessError(error)
    caller = _extract_verified_caller(request)
    if _is_project_auth_active() and (not caller or not all(caller.values())):
        raise _HistoryAccessError(_unauthorized_json())

    def allowed(key: str) -> bool:
        denied = _authorize_dashboard_project(request, key, require_write=False)
        if denied is None:
            return True
        if denied.status_code != 403 or project_id:
            raise _HistoryAccessError(denied)
        return False

    if project_id:
        allowed(project_id)
    return {
        "organization_id": caller["organization_id"] if caller else None,
        "muse_viewer": _muse_viewer(),
        "project_allowed": allowed if not project_id and (orders or _is_project_auth_active()) else None,
    }


async def _list_tasks_from_params(request: Request, params: Mapping[str, Any]) -> Response:
    if not check_auth(request):
        return _unauthorized_json()

    tasks_store = request.app.state.tasks
    ratings_store = getattr(request.app.state, "ratings", None)
    if ratings_store is None or ratings_store.db_path != tasks_store.db_path:
        from .content_rating import ContentRatingStore
        ratings_store = ContentRatingStore(tasks_store.db_path, domain="image")
        request.app.state.ratings = ratings_store
    include_nsfw = include_nsfw_from_headers(request.headers)
    raw_project = params.get("project_id")
    project_id = str(raw_project).strip() if raw_project is not None and str(raw_project).strip() else None
    raw_engine = params.get("engine")
    engine = str(raw_engine).strip() if raw_engine is not None and str(raw_engine).strip() else None
    raw_status = params.get("status")
    status = str(raw_status).strip() if raw_status is not None and str(raw_status).strip() else None
    q = str(params.get("q") or "").strip()
    raw_before_cursor = params.get("before_cursor")
    if raw_before_cursor is not None:
        raw_before_cursor = str(raw_before_cursor)
    want_cleanup_summary = str(params.get("cleanup_summary") or "").strip() in ("1", "true", "True")
    parsed_cursor: tuple[str, int] | None = None
    try:
        raw_limit = str(params.get("limit", "50"))
        raw_offset = str(params.get("offset", "0"))
        if len(raw_limit) > 10 or len(raw_offset) > 20:
            raise ValueError()
        limit = int(raw_limit)
        offset = int(raw_offset)
        if not 1 <= limit <= 100 or not 0 <= offset <= MAX_SQLITE_INT or len(q) > 500:
            raise ValueError()
        if raw_before_cursor is not None:
            if offset != 0 or raw_before_cursor == "":
                raise ValueError()
            parsed_cursor = parse_sort_cursor(raw_before_cursor)
    except ValueError:
        return JSONResponse({"code": "INVALID_QUERY", "error": "invalid_query"}, status_code=400)

    artifacts_store = request.app.state.artifacts
    queue_manager = request.app.state.queue_manager

    def _query_and_build() -> dict[str, Any]:
        order_view = params.get("view") == "orders"
        scope = _history_scope(request, project_id, orders=order_view)
        if order_view:
            from .order_view import summarize
            records, _ = tasks_store.list_tasks(project_id=project_id, engine=engine, limit=-1,
                                                 include_nsfw=False, orders_only=True, **scope)
            groups = {}
            for rec in records:
                groups.setdefault((rec.project_id, rec.order_id), []).append(rec)
            orders = []
            for members in groups.values():
                first = members[-1]
                if q and not any(q.casefold() in (r.task_id + " " + str(r.request_params.get("prompt") or "")).casefold()
                                 for r in members):
                    continue
                order = summarize(members, artifacts_store, tasks_store, ratings_store)
                order["recoverable"] = sum(bool(row["can_recover"]) for row in order["outputs"])
                if status and not order.get({"partial":"partial", "mismatch":"mismatch_count",
                                             "failed":"collection_failed"}.get(status, "")):
                    continue
                order.update(engine=first.engine, created_at=first.created_at,
                             title=str(first.to_dict().get("title") or first.request_params.get("prompt")
                                       or first.model or "图片订单")[:120])
                orders.append(order)
            return {"orders": orders[offset:offset+limit], "total": len(orders)}

        records, total = tasks_store.list_tasks(
            project_id=project_id,
            q=q,
            engine=engine,
            status=status,
            limit=limit + 1 if parsed_cursor is not None else limit,
            offset=offset,
            include_nsfw=include_nsfw,
            before_cursor=parsed_cursor,
            **scope,
        )
        has_more = len(records) > limit if parsed_cursor is not None else offset + len(records) < total
        records = records[:limit]

        ratings_bulk = (
            ratings_store.load_all_ratings()
            if ratings_store is not None and hasattr(ratings_store, "load_all_ratings")
            else None
        )
        if params.get("view") == "sr-sources":
            # Keep history authorization and individual output ratings identical to the dashboard.
            items = []
            for record in records:
                if record.status != "completed":
                    continue
                visible, _, _, _ = build_task_outputs(
                    record, artifacts_store, tasks_store, ratings_store, strict=False,
                    include_nsfw=include_nsfw, ratings_bulk=ratings_bulk,
                )
                inputs = record.request_params or {}
                for output in visible:
                    if not str(output["media_type"]).startswith("image/"):
                        continue
                    items.append({
                        "id": "im-" + output["artifact_id"],
                        "name": str(inputs.get("title") or record.prompt_preview or output["filename"])[:120],
                        "filename": output["filename"], "date": record.created_at[:10],
                        "model": record.model or inputs.get("model") or record.engine,
                        "prompt": str(inputs.get("prompt") or record.prompt_preview or "")[:1000],
                        "width": output["width"], "height": output["height"],
                    })
            return {"sr_items": items, "next": offset + len(records), "more": has_more}

        viewer = _extract_verified_caller(request)
        values = [
            _enrich_task_dict(
                record,
                artifacts_store,
                ratings_store,
                ratings_bulk=ratings_bulk,
                tasks_store=tasks_store,
                include_outputs=False,
                include_nsfw=include_nsfw,
                viewer=viewer,
            )
            for record in records
        ]
        next_cursor = values[-1].get("sort_cursor") if (has_more and values) else None
        cleanup = {}
        if want_cleanup_summary:
            candidates, _ = tasks_store.list_tasks(
                project_id=project_id, engine=engine, q=q, include_nsfw=include_nsfw,
                cleanup_only=True, limit=-1,
            )
            allowed = {}
            items = []
            for rec in candidates:
                key = (rec.project_id, _saved_task_org(rec))
                if key not in allowed:
                    allowed[key] = _authorize_dashboard_project(
                        request, key[0], saved_org=key[1], require_write=True
                    ) is None
                if allowed[key]:
                    items.append({"task_id": rec.task_id, "project_id": rec.project_id,
                                  "model": rec.model or rec.request_params.get("model"),
                                  "engine": rec.engine, "status": rec.status, "phase": rec.phase})
            cleanup["cleanup_candidates"] = items
        caps = _get_list_capabilities(queue_manager)
        return {
            **cleanup,
            "tasks": values,
            # Informational only. Never advertise website access as an executable engine.
            "catalog_notices": catalog_notices(caps),
            "capabilities": caps,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": has_more,
            "next_cursor": next_cursor,
        }

    try:
        payload = await asyncio.to_thread(_query_and_build)
    except _HistoryAccessError as exc:
        return exc.response
    return JSONResponse(payload)


async def api_list_tasks(request: Request) -> Response:
    return await _list_tasks_from_params(request, request.query_params)


async def api_query_tasks(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    try:
        raw_body = await request.body()
        body = json.loads(raw_body) if raw_body else {}
    except Exception:
        return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
    return await _list_tasks_from_params(request, body)


def _attach_output_receipts(tasks: TaskStore, record, actor, outputs) -> None:
    """Project only already pinned versions for visible slots. Never archive on a detail read."""
    from .providers.comfyui import is_uuid7
    for slot in outputs:
        index = slot["index"]
        pinned = tasks.station_output(record, actor, index, dashboard_read=True)
        ref = None
        if pinned:
            if ((slot["sha256"], slot["size_bytes"], slot["media_type"]) !=
                    (pinned["sha256"], pinned["size"], pinned["mime"])):
                raise ValueError("image_archive_mismatch")
            ref = pinned["content_ref"]
        elif record.engine == "moss-image" and index == 0 and slot["artifact_id"] == record.artifact_id:
            ref = tasks.archived_moss_ref(actor, record, slot["sha256"], dashboard_read=True)
        if ref is None and not pinned:
            continue
        if not isinstance(ref, dict) or not is_uuid7(ref.get("version_id")):
            raise ValueError("image_archive_mismatch")
        slot["station_receipt"] = {"artifact_id": "vfa1_" + ref["version_id"],
                                   "sha256": slot["sha256"], "size": slot["size_bytes"]}


async def api_get_task(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    task_id = str(request.path_params.get("task_id", "")).strip()
    tasks_store = request.app.state.tasks
    ratings_store = _get_ratings_store(request)
    include_nsfw = include_nsfw_from_headers(request.headers)
    try:
        record = tasks_store.get(task_id)
        denied = await asyncio.to_thread(
            _authorize_dashboard_project,
            request,
            record.project_id,
            task=record, saved_org=_saved_task_org(record),
            require_write=False,
        )
        if denied is not None:
            return denied
        if record.engine == "google-flow" and record.status == "running" and record.phase:
            manager = getattr(request.app.state, "queue_manager", None)
            if manager is not None:
                try:
                    await asyncio.to_thread(manager._recover_channel_unknown, record)
                    record = tasks_store.get(task_id)
                except Exception:
                    pass
        if not include_nsfw and ratings_store is not None:
            if _is_single_output_task(record, tasks_store, request.app.state.artifacts):
                if ratings_store.is_nsfw(record.artifact_id, allow_task_fallback=False) or ratings_store.is_nsfw(
                    record.task_id, allow_task_fallback=False
                ):
                    return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
        value = await asyncio.to_thread(
            _enrich_task_dict,
            record,
            request.app.state.artifacts,
            ratings_store,
            tasks_store=tasks_store,
            include_outputs=True,
            include_nsfw=include_nsfw,
            viewer=_extract_verified_caller(request),
        )
        if _is_project_auth_active() and record.status == "completed" and value.get("outputs"):
            try:
                await asyncio.to_thread(_attach_output_receipts, tasks_store, record,
                                        _extract_verified_caller(request), value["outputs"])
            except ValueError:
                return JSONResponse({"code": "OUTPUT_UNAVAILABLE"}, status_code=403,
                                    headers={"Cache-Control": "no-store"})
        if (
            not include_nsfw
            and ratings_store is not None
            and record.status == "completed"
            and record.artifact_id
            and len(value.get("outputs") or []) == 0
        ):
            return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
        return JSONResponse(value)
    except OutputResolutionError as exc:
        return JSONResponse(
            {"code": "UNRESOLVABLE_OUTPUT_ARTIFACT", "error": str(exc), "error_code": "unresolvable_output_artifact"},
            status_code=500,
        )
    except TaskNotFound:
        return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)


async def api_task_stats(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()

    tasks_store = request.app.state.tasks
    include_nsfw = include_nsfw_from_headers(request.headers)
    error = _project_config_error()
    if error is not None:
        return error
    if _is_project_auth_active() or _extract_verified_caller(request) is not None:
        def _scoped_stats() -> dict[str, Any]:
            records, _ = tasks_store.list_tasks(limit=-1, include_nsfw=include_nsfw, **_history_scope(request))
            counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "canceled": 0}
            durations: list[float] = []
            for rec in records:
                st = rec.status if rec.status in counts else "queued"
                counts[st] = counts.get(st, 0) + 1
                dur = getattr(rec, "duration_seconds", None)
                if rec.status == "completed" and isinstance(dur, (int, float)) and dur >= 0:
                    durations.append(float(dur))
            avg_dur = round(sum(durations) / len(durations), 2) if durations else 0.0
            return {**counts, "total": sum(counts.values()), "avg_duration": avg_dur}

        try:
            return JSONResponse(await asyncio.to_thread(_scoped_stats))
        except _HistoryAccessError as exc:
            return exc.response
    stats = tasks_store.get_stats(include_nsfw=include_nsfw)
    return JSONResponse(stats)


async def api_create_task(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "invalid_json"}, status_code=400)
    if error := obsolete(body):
        return JSONResponse({"error": error["code"], "field": error["field"],
                             "message": error["message"]}, status_code=400)
    raw_project = body.get("project_id")
    project_id = str(raw_project if raw_project is not None else "").strip() or "default"
    if project_id == "default" and _is_project_auth_active():
        project_id = await asyncio.to_thread(_infer_recent_writable_project, request)
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        return JSONResponse({"error": "prompt_is_required"}, status_code=400)

    model = str(body.get("model", "")).strip()
    raw_engine = str(body.get("engine", "")).strip().lower()
    engine = raw_engine or ("comfyui" if model.startswith("comfyui:") else "codex")
    if engine == "codex" and not raw_engine and model.startswith("comfyui:"):
        engine = "comfyui"
    if engine not in ("codex", "gemini", "google-flow", "grok", "apimart", "midjourney", "moss-image", "comfyui"):
        return JSONResponse({"error": "unsupported_engine"}, status_code=400)

    if not raw_engine and model in ("midjourney-v9", "midjourney-v8.2", "midjourney-niji-8"):
        engine = "apimart"
    aspect_ratio = str(body.get("aspect_ratio", "1:1" if engine == "moss-image" else "16:9")).strip()
    resolution = str(body.get("resolution", "1k" if engine == "moss-image" else "2k")).strip()
    quality = str(body.get("quality", "hd")).strip()
    if not quality or quality == "auto":
        quality = "hd"

    resolved_model = model or (
        "gpt-image-2.6-sunburst" if engine == "codex"
        else "moss-image-sft-int8-convrot" if engine == "moss-image"
        else "" if engine == "comfyui"
        else "gemini-nano-banana-3"
    )

    if engine == "google-flow":
        resolved_model = model or DEFAULT_FLOW_MODEL
        quality = body.get("quality")
        resolution = body.get("resolution")
    if engine == "grok":
        resolved_model = model or request.app.state.queue_manager.grok_provider.model
    if engine in ("apimart", "midjourney"):
        is_edit_req = bool(str(body.get("source_artifact_id", "")).strip() or str(body.get("action", "generate")).strip().lower() == "edit")
        resolved_model = model or ("midjourney-v8.2" if (engine == "apimart" or is_edit_req) else "midjourney-v9")
        quality = body.get("quality")

    source_artifact_id = str(body.get("source_artifact_id", "")).strip()
    ref_ids = body.get("reference_artifact_ids") or []
    action = str(body.get("action", "generate")).strip().lower()
    if source_artifact_id and action == "generate":
        if "action" in body and engine in ("midjourney", "apimart"):
            return JSONResponse({"error": "source_conflicts_with_generate"}, status_code=400)
        action = "edit"

    params: dict[str, Any] = {
        "action": action,
        "prompt": prompt,
        "model": resolved_model,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "quality": quality,
    }
    if engine in ("moss-image", "comfyui"):
        for key in (
            "negative_prompt",
            "width",
            "height",
            "steps",
            "cfg_scale",
            "sampler",
            "scheduler",
            "shift",
            "skip_single_layers",
            "seed",
            "denoise",
            "workflow_params",
            "layout",
        ):
            if body.get(key) is not None:
                params[key] = body[key]
    if engine in ("apimart", "midjourney"):
        for key in (
            "speed", "stylize", "chaos", "weird", "seed", "negative_prompt",
            "style_references", "sref", "sw", "iw", "cref", "cw", "personalize", "hd", "raw", "thinking",
            "stealth", "upscale", "upscale_index",
        ):
            if body.get(key) is not None:
                params[key] = body[key]
    if source_artifact_id:
        params["source_artifact_id"] = source_artifact_id
    if ref_ids:
        params["reference_artifact_ids"] = ref_ids
    mask_artifact_id = body.get("mask_artifact_id")
    if mask_artifact_id is not None:
        if not isinstance(mask_artifact_id, str) or not mask_artifact_id.strip():
            return JSONResponse({"error": "invalid_mask_artifact_id"}, status_code=400)
        params["mask_artifact_id"] = mask_artifact_id
    instructions = body.get("instructions")
    if instructions:
        params["instructions"] = str(instructions).strip()
    if "allow_multi_image" in body and body.get("allow_multi_image") is not None:
        raw_multi = body.get("allow_multi_image")
        if type(raw_multi) is not bool:
            return JSONResponse({"error": "invalid_allow_multi_image"}, status_code=400)
        if raw_multi:
            params["allow_multi_image"] = True

    import uuid
    if engine in ("grok", "google-flow") and not body.get("idempotency_key"):
        return JSONResponse({"error": "idempotency_key_required"}, status_code=400)
    idempotency_key = str(body.get("idempotency_key", "")).strip() or f"ui-{uuid.uuid4().hex[:12]}"

    tasks_store = request.app.state.tasks
    queue_mgr = getattr(request.app.state, "queue_manager", None)

    try:
        if body.get("channel_account_id") is not None:
            params["channel_account_id"] = body["channel_account_id"]
        if engine == "midjourney" and not body.get("resolution"):
            params.pop("resolution", None)
        if engine in ("midjourney", "apimart"):
            selected = body.get("selected_model", resolved_model)
            if selected != resolved_model and not (
                action == "edit" and selected == "midjourney-v9" and resolved_model == "midjourney-v8.2"
            ):
                raise ValueError("unsupported_parameter")
            if any(key in body for key in ("styles", "style_weights", "executed_model")):
                raise ValueError("unsupported_parameter")
        params = queue_mgr.prepare(engine, project_id, params)
        if engine in ("midjourney", "apimart") and "selected_model" in body:
            params.update(selected_model=selected, executed_model=resolved_model)
    except ValueError as exc:
        err_code = str(exc)
        status_code = 409 if err_code == "comfyui_worker_image_digest_mismatch" else 400
        return JSONResponse({"error": err_code}, status_code=status_code)
    from .tasks import TaskAdmissionClosed, TaskConflict
    try:
        task = tasks_store.create(project_id=project_id, idempotency_key=idempotency_key,
                                 engine=engine, model=params.get("model") or resolved_model, request_params=params)
    except TaskConflict:
        return JSONResponse({"error": "idempotency_conflict"}, status_code=409)
    except TaskAdmissionClosed as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)

    if task.status == "queued" and queue_mgr and not obsolete(task.request_params):
        await queue_mgr.enqueue(
            task_id=task.task_id,
            project_id=project_id,
            engine=engine,
            action=action,
            params=params,
        )

    return JSONResponse(task.to_dict(), status_code=201)


def _resolve_version_target(request: Request, version_id: str, project_id_hint: str | None = None) -> tuple[str, str | None, str]:
    tasks_store: TaskStore = request.app.state.tasks
    artifacts_store: ArtifactStore = request.app.state.artifacts
    if version_id.startswith("imgtask-"):
        task = tasks_store.get(version_id)
        if project_id_hint and task.project_id != project_id_hint:
            raise TaskNotFound(f"任务未找到: {version_id}")
        return task.artifact_id or task.task_id, task.task_id, task.project_id
    matched_task, art = find_owning_task_for_artifact(
        tasks_store, artifacts_store, version_id, project_id_hint=project_id_hint
    )
    if art is not None:
        return art.artifact_id, (matched_task.task_id if matched_task else None), art.project_id
    if matched_task is not None:
        return matched_task.artifact_id or matched_task.task_id, matched_task.task_id, matched_task.project_id
    task = tasks_store.get(version_id)
    if project_id_hint and task.project_id != project_id_hint:
        raise TaskNotFound(f"任务未找到: {version_id}")
    return task.artifact_id or task.task_id, task.task_id, task.project_id


async def api_clear_content_rating(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    version_id = str(request.path_params.get("version_id", "")).strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    actor_user_id = (
        request.headers.get("x-user-id", "").strip()
        or str(body.get("actor_user_id") or body.get("user_id") or "").strip()
    )
    project_hint = str(body.get("project_id") or "").strip() or None
    note = body.get("note")
    try:
        resolved_ver, task_id, project_id = _resolve_version_target(request, version_id, project_hint)
        res = request.app.state.ratings.clear_rating(
            version_id=resolved_ver,
            project_id=project_id,
            actor_user_id=actor_user_id,
            note=note,
            task_id=task_id,
        )
        return JSONResponse(res, status_code=200)
    except (ArtifactNotFound, TaskNotFound):
        return JSONResponse({"error_code": "NOT_FOUND", "message": f"Version not found: {version_id}"}, status_code=404)
    except ContentRatingError as exc:
        return JSONResponse({"error_code": exc.error_code, "message": exc.message}, status_code=exc.status_code)


async def api_mark_content_rating(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    version_id = str(request.path_params.get("version_id", "")).strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    actor_user_id = (
        request.headers.get("x-user-id", "").strip()
        or str(body.get("actor_user_id") or body.get("user_id") or "").strip()
    )
    project_hint = str(body.get("project_id") or "").strip() or None
    reason = body.get("reason")
    try:
        resolved_ver, task_id, project_id = _resolve_version_target(request, version_id, project_hint)
        res = request.app.state.ratings.mark_rating(
            version_id=resolved_ver,
            project_id=project_id,
            actor_user_id=actor_user_id,
            reason=reason,
            task_id=task_id,
        )
        return JSONResponse(res, status_code=200)
    except (ArtifactNotFound, TaskNotFound):
        return JSONResponse({"error_code": "NOT_FOUND", "message": f"Version not found: {version_id}"}, status_code=404)
    except ContentRatingError as exc:
        return JSONResponse({"error_code": exc.error_code, "message": exc.message}, status_code=exc.status_code)


async def _resolve_and_authorize_artifact(
    request: Request,
    artifact_id: str,
    *,
    original: bool = False,
) -> tuple[Any | None, JSONResponse | None]:
    no_store = {"Cache-Control": "no-store"}
    if not check_auth(request):
        return None, _unauthorized_json()
    if not artifact_id:
        return None, JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404, headers=no_store)
    include_nsfw = include_nsfw_from_headers(request.headers)
    req_project_id = (
        request.query_params.get("project_id")
        or request.headers.get("x-project-id")
        or ""
    ).strip() or None
    tasks_store: TaskStore = request.app.state.tasks
    artifacts_store: ArtifactStore = request.app.state.artifacts
    ratings_store = _get_ratings_store(request)

    matched_task, rec = find_owning_task_for_artifact(
        tasks_store, artifacts_store, artifact_id, project_id_hint=req_project_id
    )
    if rec is None:
        return None, JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404, headers=no_store)

    target_project_id = matched_task.project_id if matched_task is not None else rec.project_id
    if rec.project_id != target_project_id:
        return None, JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404, headers=no_store)

    denied = await asyncio.to_thread(
        _authorize_dashboard_project,
        request,
        target_project_id,
        task=matched_task, saved_org=_saved_task_org(matched_task) if matched_task is not None else None,
        require_write=False,
    )
    if denied is not None:
        return None, denied

    if not include_nsfw and ratings_store is not None:
        if ratings_store.is_nsfw(artifact_id, allow_task_fallback=False):
            return None, JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404, headers=no_store)
        if (
            matched_task is not None
            and artifact_id == matched_task.artifact_id
            and _is_single_output_task(matched_task, tasks_store, artifacts_store)
            and ratings_store.is_nsfw(matched_task.task_id, allow_task_fallback=False)
        ):
            return None, JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404, headers=no_store)

    if original and matched_task is not None and await asyncio.to_thread(
        tasks_store.output_is_archived, matched_task, rec
    ):
        return None, JSONResponse({"code": "FIXED_ARTIFACT_REQUIRED"}, status_code=410, headers=no_store)
    return rec, None


def _artifact_cache_headers(etag: str) -> dict[str, str]:
    # A browser profile can switch Studio identities without clearing its HTTP cache.
    policy = "no-store" if _is_project_auth_active() else "private, max-age=2592000, immutable"
    return {"Cache-Control": policy, "ETag": etag}


async def api_artifact_content(request: Request) -> Response:
    try:
        artifact_id = request.path_params.get("artifact_id") or ""
        rec, err_resp = await _resolve_and_authorize_artifact(request, artifact_id, original=True)
        if err_resp is not None or rec is None:
            return err_resp or JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
        artifacts_store: ArtifactStore = request.app.state.artifacts
        etag = f'"{rec.sha256}"'
        cache_headers = _artifact_cache_headers(etag)
        if etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=cache_headers)
        path = artifacts_store.content_path(rec)
        return FileResponse(path, media_type=rec.media_type, filename=rec.filename, headers=cache_headers)
    except (ValueError, ArtifactNotFound):
        return JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})


async def api_artifact_thumbnail(request: Request) -> Response:
    raw_edge = request.query_params.get("edge", "320").strip()
    if raw_edge not in ("320", "640"):
        return JSONResponse({"error": "invalid_edge"}, status_code=400, headers={"Cache-Control": "no-store"})
    edge = int(raw_edge)
    try:
        artifact_id = request.path_params.get("artifact_id") or ""
        rec, err_resp = await _resolve_and_authorize_artifact(request, artifact_id)
        if err_resp is not None or rec is None:
            return err_resp or JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
        artifacts_store: ArtifactStore = request.app.state.artifacts
        etag = artifacts_store.thumbnail_etag(rec.sha256, edge)
        cache_headers = _artifact_cache_headers(etag)
        if etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=cache_headers)
        thumb_path, _ = await asyncio.to_thread(
            artifacts_store.get_or_create_thumbnail,
            artifact_id,
            edge,
            rec.project_id,
        )
        return FileResponse(thumb_path, media_type="image/webp", headers=cache_headers)
    except ArtifactNotFound:
        return JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400, headers={"Cache-Control": "no-store"})
    except ArtifactError as exc:
        return JSONResponse({"code": "UNSUPPORTED_MEDIA", "error": str(exc)}, status_code=415, headers={"Cache-Control": "no-store"})


async def api_artifact_thumbnail_json(request: Request) -> Response:
    raw_edge = str(request.path_params.get("edge") or "320").strip()
    if raw_edge not in ("320", "640"):
        return JSONResponse(
            {"code": "INVALID_EDGE", "error": "invalid_edge"},
            status_code=400,
            headers={"Cache-Control": "no-store"},
        )
    edge = int(raw_edge)
    try:
        artifact_id = str(request.path_params.get("artifact_id") or "").strip()
        rec, err_resp = await _resolve_and_authorize_artifact(request, artifact_id)
        if err_resp is not None or rec is None:
            return err_resp or JSONResponse(
                {"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"},
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        artifacts_store: ArtifactStore = request.app.state.artifacts
        etag = artifacts_store.thumbnail_etag(rec.sha256, edge)
        thumb_path, _ = await asyncio.to_thread(
            artifacts_store.get_or_create_thumbnail,
            artifact_id,
            edge,
            rec.project_id,
        )
        raw_bytes = await asyncio.to_thread(Path(thumb_path).read_bytes)
        return JSONResponse(
            {
                "artifact_id": artifact_id,
                "edge": edge,
                "media_type": "image/webp",
                "size": len(raw_bytes),
                "etag": etag,
                "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
            },
            headers={"Cache-Control": "no-store"},
        )
    except ArtifactNotFound:
        return JSONResponse(
            {"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )
    except (ValueError, ArtifactError) as exc:
        return JSONResponse(
            {"code": "INVALID_ARTIFACT", "error": str(exc)},
            status_code=400,
            headers={"Cache-Control": "no-store"},
        )


async def api_artifact_chunk_json(request: Request) -> Response:
    artifact_id = str(request.path_params.get("artifact_id") or "").strip()
    raw_chunk = str(request.path_params.get("chunk_index") or "0").strip()
    try:
        chunk_index = int(raw_chunk)
        if chunk_index < 0:
            raise ValueError()
    except ValueError:
        return JSONResponse(
            {"code": "INVALID_CHUNK_INDEX", "error": "invalid_chunk_index"},
            status_code=400,
            headers={"Cache-Control": "no-store"},
        )
    try:
        rec, err_resp = await _resolve_and_authorize_artifact(request, artifact_id, original=True)
        if err_resp is not None or rec is None:
            return err_resp or JSONResponse(
                {"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"},
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        artifacts_store: ArtifactStore = request.app.state.artifacts
        content_file = Path(artifacts_store.content_path(rec))
        total_size = content_file.stat().st_size
        total_chunks = max(1, (total_size + WUJIE_CHUNK_RAW_BYTES - 1) // WUJIE_CHUNK_RAW_BYTES)
        if chunk_index >= total_chunks:
            return JSONResponse(
                {"code": "CHUNK_OUT_OF_RANGE", "error": "chunk_out_of_range"},
                status_code=400,
                headers={"Cache-Control": "no-store"},
            )

        def _read_slice() -> bytes:
            with content_file.open("rb") as fh:
                fh.seek(chunk_index * WUJIE_CHUNK_RAW_BYTES)
                return fh.read(WUJIE_CHUNK_RAW_BYTES)

        chunk_bytes = await asyncio.to_thread(_read_slice)
        return JSONResponse(
            {
                "artifact_id": artifact_id,
                "filename": rec.filename,
                "media_type": rec.media_type,
                "size": total_size,
                "sha256": rec.sha256,
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
                "data_b64": base64.b64encode(chunk_bytes).decode("ascii"),
            },
            headers={"Cache-Control": "no-store"},
        )
    except (ValueError, ArtifactNotFound, OSError):
        return JSONResponse(
            {"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


UPLOAD_ARTIFACT_MAX_BYTES = 10 * 1024 * 1024


async def api_upload_artifact(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"code": "UNAUTHORIZED", "error": "unauthorized"}, status_code=401)
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    is_json = content_type == "application/json" or content_type.endswith("+json")
    try:
        if is_json:
            try:
                body = await request.json()
            except Exception:
                return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
            if not isinstance(body, dict):
                return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
            raw_project = body.get("project_id")
            if raw_project is not None and not isinstance(raw_project, str):
                return JSONResponse({"code": "INVALID_PROJECT_ID", "error": "invalid_project_id"}, status_code=400)
            project_id = (raw_project or "").strip() or "default"
            raw_filename = body.get("filename")
            if raw_filename is not None and not isinstance(raw_filename, str):
                return JSONResponse({"code": "INVALID_FILENAME", "error": "invalid_filename"}, status_code=400)
            clean_name = Path((raw_filename or "").replace("\\", "/")).name.strip()
            if clean_name in ("", ".", ".."):
                clean_name = "upload.png"
            filename = clean_name
            raw_mime = body.get("mime_type")
            if raw_mime is not None and not isinstance(raw_mime, str):
                return JSONResponse({"code": "INVALID_MIME_TYPE", "error": "invalid_mime_type"}, status_code=400)
            raw_b64 = body.get("data_b64")
            if not isinstance(raw_b64, str) or not raw_b64.strip():
                return JSONResponse({"code": "FILE_REQUIRED", "error": "data_b64_is_required"}, status_code=400)
            b64_str = raw_b64.strip()
            header_mime = ""
            if b64_str.startswith("data:") and "," in b64_str:
                prefix, rest = b64_str.split(",", 1)
                if ";base64" in prefix.lower():
                    header_part = prefix[5:].split(";", 1)[0].strip()
                    if header_part:
                        header_mime = header_part
                    b64_str = rest.strip()
            if len(b64_str) > 15 * 1024 * 1024:
                return JSONResponse({"code": "PAYLOAD_TOO_LARGE", "error": "payload_too_large"}, status_code=413)
            try:
                content = base64.b64decode(b64_str, validate=True)
            except Exception:
                try:
                    compact = re.sub(r"\s+", "", b64_str)
                    content = base64.b64decode(compact, validate=True)
                except Exception:
                    return JSONResponse({"code": "INVALID_BASE64", "error": "invalid_base64"}, status_code=400)
            if not content:
                return JSONResponse({"code": "EMPTY_FILE", "error": "empty_file"}, status_code=400)
            if len(content) > UPLOAD_ARTIFACT_MAX_BYTES:
                return JSONResponse({"code": "PAYLOAD_TOO_LARGE", "error": "payload_too_large"}, status_code=413)
            media_type = (raw_mime or "").strip() or header_mime or "image/png"
        else:
            form = await request.form()
            project_id = str(form.get("project_id", "default")).strip() or "default"
            upload_file = form.get("file")
            if not upload_file:
                return JSONResponse({"code": "FILE_REQUIRED", "error": "file_is_required"}, status_code=400)
            filename = getattr(upload_file, "filename", "upload.png") or "upload.png"
            content = await upload_file.read()
            media_type = getattr(upload_file, "content_type", "image/png") or "image/png"

        if _is_project_auth_active():
            if project_id == "default":
                project_id = await asyncio.to_thread(_infer_recent_writable_project, request)
            else:
                denied = await asyncio.to_thread(
                    _authorize_dashboard_project, request, project_id, require_write=True
                )
                if denied is not None:
                    return denied

        artifacts_store = request.app.state.artifacts
        rec = artifacts_store.create_from_bytes(
            project_id=project_id,
            filename=filename,
            data=content,
            media_type=media_type,
        )
        return JSONResponse(
            {
                "status": "completed",
                "project_id": project_id,
                "artifact": rec.to_dict(),
                "download_path": artifacts_store.download_path(rec.artifact_id),
            },
            status_code=201,
        )
    except Exception as exc:
        return JSONResponse({"code": "UPLOAD_FAILED", "error": str(exc)}, status_code=400)


def _get_ratings_store(request: Request):
    tasks_store = request.app.state.tasks
    ratings_store = getattr(request.app.state, "ratings", None)
    if ratings_store is None or ratings_store.db_path != tasks_store.db_path:
        from .content_rating import ContentRatingStore
        ratings_store = ContentRatingStore(tasks_store.db_path, domain="image")
        request.app.state.ratings = ratings_store
    return ratings_store


async def api_update_task_title(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    task_id = str(request.path_params.get("task_id", "")).strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
    title = str(body.get("title", "")).strip()
    if not title:
        return JSONResponse({"code": "TITLE_REQUIRED", "error": "title_required"}, status_code=400)
    try:
        existing = request.app.state.tasks.get(task_id)
        denied = await asyncio.to_thread(
            _authorize_dashboard_project,
            request,
            existing.project_id,
            task=existing, saved_org=_saved_task_org(existing),
            require_write=True,
        )
        if denied is not None:
            return denied
        updated = request.app.state.tasks.rename_task(task_id, title)
        return JSONResponse({"ok": True, "task_id": updated.task_id, "title": updated.to_dict()["title"], "task": updated.to_dict()})
    except TaskNotFound:
        return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
    except ValueError as exc:
        err_code = str(exc)
        status_code = 409 if err_code == "comfyui_worker_image_digest_mismatch" else 400
        return JSONResponse({"code": "INVALID_TASK_TITLE", "error": err_code}, status_code=status_code)


async def api_cleanup_tasks(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)
    clean_unknown = bool(body.get("clean_unknown", True))
    clean_failed = bool(body.get("clean_failed", False))
    engine = str(body.get("engine") or "").strip() or None
    if not clean_unknown and not clean_failed:
        return JSONResponse({"code": "EMPTY_CLEANUP_SELECTION", "error": "empty_cleanup_selection"}, status_code=400)
    selection = {}
    project_auth_active = bool(
        os.environ.get("IMAGE_PROJECT_SERVICE_URL", "").strip()
        and os.environ.get("IMAGE_PROJECT_SERVICE_TOKEN", "").strip()
    )
    caller_ctx = _extract_verified_caller(request)
    if "task_ids" in body:
        ids = body["task_ids"]
        if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
            return JSONResponse({"code": "INVALID_TASK_IDS", "error": "invalid_task_ids"}, status_code=400)
        wanted = set(ids)
        candidates, _ = await asyncio.to_thread(
            request.app.state.tasks.list_tasks, engine=engine, cleanup_only=True, limit=-1,
            include_nsfw=include_nsfw_from_headers(request.headers),
        )
        eligible = [rec for rec in candidates if rec.task_id in wanted]
        for project_id, org in {(rec.project_id, _saved_task_org(rec)) for rec in eligible}:
            denied = await asyncio.to_thread(
                _authorize_dashboard_project, request, project_id, saved_org=org, require_write=True
            )
            if denied is not None:
                return denied
        selection["task_ids"] = {rec.task_id for rec in eligible}
    elif project_auth_active or caller_ctx is not None:
        candidates, _ = await asyncio.to_thread(
            request.app.state.tasks.list_tasks, engine=engine, cleanup_only=True, limit=-1,
            include_nsfw=include_nsfw_from_headers(request.headers),
        )
        allowed_scopes: dict[tuple[str, str | None], bool] = {}
        authorized_ids: set[str] = set()
        for rec in candidates:
            scope_key = (rec.project_id, _saved_task_org(rec))
            if scope_key not in allowed_scopes:
                denied = await asyncio.to_thread(
                    _authorize_dashboard_project, request, scope_key[0], saved_org=scope_key[1], require_write=True
                )
                allowed_scopes[scope_key] = denied is None
            if allowed_scopes[scope_key]:
                authorized_ids.add(rec.task_id)
        selection["task_ids"] = authorized_ids
    queue_mgr = getattr(request.app.state, "queue_manager", None)
    if queue_mgr is not None and hasattr(queue_mgr, "cleanup_tasks"):
        result = await asyncio.to_thread(
            queue_mgr.cleanup_tasks,
            clean_unknown=clean_unknown,
            clean_failed=clean_failed,
            engine=engine, **selection,
        )
        return JSONResponse(result)
    tasks_store: TaskStore = request.app.state.tasks
    cleaned_unknown_ids: list[str] = []
    cleaned_failed_ids: list[str] = []
    retained_order_ids: list[str] = []
    if clean_failed:
        failed_records, _ = tasks_store.list_tasks(status="failed", engine=engine, limit=10000, include_nsfw=True)
        for rec in failed_records:
            if rec.engine == "muse":
                continue
            if selection and rec.task_id not in selection["task_ids"]:
                continue
            try:
                tasks_store.delete_task(rec.task_id)
                cleaned_failed_ids.append(rec.task_id)
            except TaskConflict as exc:
                if str(exc) == "generation_order_retained":
                    retained_order_ids.append(rec.task_id)
    return JSONResponse({
        "ok": True,
        "recovered_count": 0,
        "cleaned_unknown_count": len(cleaned_unknown_ids),
        "cleaned_failed_count": len(cleaned_failed_ids),
        "recovered_task_ids": [],
        "cleaned_unknown_task_ids": cleaned_unknown_ids,
        "cleaned_failed_task_ids": cleaned_failed_ids,
        "retained_order_count": len(retained_order_ids),
        "retained_order_task_ids": retained_order_ids,
    })


async def api_order_delivery(request: Request) -> Response:
    from .order_delivery import deliver
    if not check_auth(request):
        return _unauthorized_json()
    kind = request.url.path.rsplit("/", 1)[1]
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("invalid_action")
        task = await asyncio.to_thread(request.app.state.tasks.get, request.path_params["task_id"])
        if _saved_task_org(task) and not _is_project_auth_active():
            return JSONResponse({"code":"AUTHORITY_UNAVAILABLE"}, status_code=503)
        denied = await asyncio.to_thread(_authorize_dashboard_project, request, task.project_id,
                                         task=task, saved_org=_saved_task_org(task), require_write=kind != "read")
        if denied is not None:
            return denied
        ratings = _get_ratings_store(request)
        if ratings.is_nsfw(task.task_id, allow_task_fallback=False):
            raise TaskNotFound("not_found")
        def recheck():
            if (not _is_project_auth_active() or ratings.is_nsfw(task.task_id, allow_task_fallback=False)):
                raise PermissionError("project_access_denied")
            actor = authorize(request.app.state.authority_client, task.project_id,
                              _extract_verified_caller(request), require_write=True)
            if actor["organization_id"] != _saved_task_org(task):
                raise PermissionError("project_access_denied")
            return actor

        value = await asyncio.to_thread(deliver, request.app.state.tasks, request.app.state.artifacts,
                                        ratings, task, kind, body, recheck=recheck)
        return JSONResponse(value, headers={"Cache-Control":"private, no-store"})
    except (PermissionError, TaskNotFound, ArtifactNotFound):
        return JSONResponse({"code":"NOT_FOUND"}, status_code=404)
    except httpx.HTTPError:
        return JSONResponse({"code":"ARCHIVE_UNAVAILABLE"}, status_code=503)
    except (TaskConflict, ArtifactError, ValueError, OSError):
        return JSONResponse({"code":"ORDER_ACTION_FAILED"}, status_code=409)


async def api_recover_order(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    task_id = request.path_params["task_id"]
    try:
        body = await request.json()
        operation = body.get("operation_id") if isinstance(body, dict) else None
        if not isinstance(operation, str) or not re.fullmatch("[0-9a-f]{32}", operation):
            return JSONResponse({"code": "INVALID_OPERATION"}, status_code=400)
        rec = await asyncio.to_thread(request.app.state.tasks.get, task_id)
        caller = CALLER.get()
        if not caller or not caller.get("user_id") or not caller.get("organization_id"):
            return _unauthorized_json()
        if not os.getenv("IMAGE_PROJECT_SERVICE_URL") or not os.getenv("IMAGE_PROJECT_SERVICE_TOKEN"):
            return JSONResponse({"code": "AUTHORITY_UNAVAILABLE"}, status_code=503)
        denied = await asyncio.to_thread(_authorize_dashboard_project, request, rec.project_id,
                                         task=rec, saved_org=_saved_task_org(rec), require_write=True)
        if denied is not None:
            return denied
        ratings = _get_ratings_store(request)
        if ratings.is_nsfw(rec.task_id, allow_task_fallback=False) or (
                rec.artifact_id and ratings.is_nsfw(rec.artifact_id, allow_task_fallback=False)):
            raise TaskNotFound("not_found")
        result = await asyncio.to_thread(request.app.state.queue_manager.recover_original,
                                         task_id, caller, operation)
        return JSONResponse(dict(task_id=task_id, order_id=result.order_id, status=result.status,
                                 phase=result.phase), headers={"Cache-Control": "no-store"})
    except (TaskNotFound, PermissionError):
        return JSONResponse({"code": "NOT_FOUND"}, status_code=404)
    except (TaskConflict, ValueError):
        return JSONResponse({"code": "RECOVERY_UNAVAILABLE"}, status_code=409)


async def api_delete_task(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    task_id = str(request.path_params.get("task_id", "")).strip()
    if task_id == "_cleanup":
        return await api_cleanup_tasks(request)
    try:
        tasks_store: TaskStore = request.app.state.tasks
        rec = tasks_store.get(task_id)
        denied = await asyncio.to_thread(
            _authorize_dashboard_project,
            request,
            rec.project_id,
            task=rec, saved_org=_saved_task_org(rec),
            require_write=True,
        )
        if denied is not None:
            return denied
        if rec.engine == "muse" or rec.order_id:
            return JSONResponse({"code": "GENERATION_ORDER_RETAINED"}, status_code=409)
        queue_mgr = getattr(request.app.state, "queue_manager", None)
        confirmed_terminal = False
        if rec.engine == "google-flow" and rec.status == "running":
            if queue_mgr and rec.phase:
                try:
                    await asyncio.to_thread(queue_mgr._recover_channel_unknown, rec)
                except Exception:
                    pass
            refreshed = tasks_store.get(task_id)
            if refreshed.status == "running":
                cleaned = False
                if (
                    refreshed.phase == "submission_unknown"
                    and queue_mgr is not None
                    and hasattr(queue_mgr, "cleanup_single_flow_unknown")
                ):
                    try:
                        cleaned = await asyncio.to_thread(queue_mgr.cleanup_single_flow_unknown, refreshed)
                    except Exception:
                        cleaned = False
                if not cleaned:
                    return JSONResponse({"code": "ORIGINAL_CALL_PENDING", "error": "original_call_pending"}, status_code=409)
                confirmed_terminal = True
        if rec.engine == "comfyui":
            if rec.status not in ("completed", "failed", "canceled"):
                if queue_mgr is None:
                    return JSONResponse(
                        {"code": "TASK_CANCEL_PENDING", "error": "task_cancel_pending", "status": rec.status, "task_id": task_id},
                        status_code=409,
                    )
                try:
                    outcome = await asyncio.to_thread(queue_mgr.cancel_comfyui_task, rec)
                except Exception:
                    outcome = None
                if outcome is None or not outcome.confirmed_terminal:
                    updated = tasks_store.update_status(
                        task_id,
                        "running",
                        error="cancel_requested",
                        phase="canceling",
                        expected_status="running",
                    )
                    return JSONResponse(
                        {
                            "code": "TASK_CANCEL_PENDING",
                            "error": "task_cancel_pending",
                            "status": updated.status,
                            "phase": updated.phase,
                            "task_id": task_id,
                        },
                        status_code=409,
                    )
                confirmed_terminal = True
        if rec.engine == "midjourney":
            if rec.status not in ("completed", "failed", "canceled") or queue_mgr is None or queue_mgr.midjourney_channel is None:
                return JSONResponse({"code": "ORIGINAL_CALL_PENDING", "error": "original_call_pending"}, status_code=409)
            try:
                await asyncio.to_thread(queue_mgr.midjourney_channel.delete_outputs, queue_mgr, rec)
            except Exception:
                return JSONResponse({"code": "ARTIFACT_DELETE_PENDING", "error": "artifact_delete_pending"}, status_code=503)
        owned_ids = list_task_output_ids(rec, request.app.state.artifacts, tasks_store)
        tasks_store.delete_task(task_id, confirmed_terminal=confirmed_terminal, extra_artifact_ids=owned_ids)
        if rec.engine == "comfyui" and queue_mgr is not None:
            try:
                journal = queue_mgr._comfyui_journal(task_id)
                for path in (journal, journal.with_suffix(".tmp"), journal.with_suffix(".cancel")):
                    path.unlink(missing_ok=True)
            except Exception:
                pass
        return JSONResponse({"ok": True, "deleted": True, "task_id": task_id})
    except TaskNotFound:
        return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
    except TaskStillExecuting:
        return JSONResponse({"code": "ORIGINAL_CALL_PENDING", "error": "original_call_pending", "task_id": task_id}, status_code=409)


async def api_task_content_rating(request: Request) -> Response:
    if not check_auth(request):
        return _unauthorized_json()
    task_id = str(request.path_params.get("task_id", "")).strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"code": "INVALID_JSON", "error": "invalid_json"}, status_code=400)

    action = str(body.get("action", "")).strip().lower()
    if action not in ("mark", "clear"):
        rating_val = str(body.get("rating", "")).strip().lower()
        if rating_val == "nsfw":
            action = "mark"
        elif rating_val == "general":
            action = "clear"
        else:
            return JSONResponse({"code": "INVALID_ACTION", "error": "invalid_action"}, status_code=400)

    actor_user_id = (
        request.headers.get("x-user-id", "").strip()
        or str(body.get("actor_user_id") or body.get("user_id") or "human").strip()
    )
    reason = str(body.get("reason") or body.get("note") or "manual_card_action").strip()
    tasks_store: TaskStore = request.app.state.tasks
    artifacts_store: ArtifactStore = request.app.state.artifacts
    ratings_store = _get_ratings_store(request)
    try:
        task = tasks_store.get(task_id)
        denied = await asyncio.to_thread(
            _authorize_dashboard_project,
            request,
            task.project_id,
            task=task, saved_org=_saved_task_org(task),
            require_write=True,
        )
        if denied is not None:
            return denied
        owned_ids = list_task_output_ids(task, artifacts_store, tasks_store)
        target_artifact_id = str(body.get("artifact_id") or "").strip()
        if target_artifact_id:
            if target_artifact_id not in owned_ids:
                return JSONResponse({"code": "ARTIFACT_NOT_FOUND", "error": "artifact_not_found"}, status_code=404)
            target_ver = target_artifact_id
            candidate_ids = [target_artifact_id]
        else:
            target_ver = task.artifact_id or task.task_id
            if len(owned_ids) <= 1:
                candidate_ids = [cid for cid in dict.fromkeys([target_ver, task.task_id, task.artifact_id]) if cid]
            else:
                # Multi-output task default targets primary artifact only; never copy primary rating to siblings.
                candidate_ids = [target_ver]
        res: dict[str, Any] = {}
        if action == "mark":
            res = ratings_store.mark_rating(
                version_id=target_ver,
                project_id=task.project_id,
                actor_user_id=actor_user_id,
                reason=reason,
                task_id=task.task_id,
            )
            for cid in candidate_ids:
                if cid != target_ver:
                    ratings_store.mark_rating(
                        version_id=cid,
                        project_id=task.project_id,
                        actor_user_id=actor_user_id,
                        reason=reason,
                        task_id=task.task_id,
                    )
        else:
            res = ratings_store.clear_rating(
                version_id=target_ver,
                project_id=task.project_id,
                actor_user_id=actor_user_id,
                note=reason,
                task_id=task.task_id,
            )
            for cid in candidate_ids:
                if cid != target_ver:
                    ratings_store.clear_rating(
                        version_id=cid,
                        project_id=task.project_id,
                        actor_user_id=actor_user_id,
                        note=reason,
                        task_id=task.task_id,
                    )
        ui = ratings_store.ui_fields(target_ver, allow_task_fallback=False, can_write=True)
        resp_body = {"ok": True, "task_id": task.task_id, **res, **ui}
        if target_artifact_id:
            resp_body["artifact_id"] = target_artifact_id
        return JSONResponse(resp_body)
    except TaskNotFound:
        return JSONResponse({"code": "NOT_FOUND", "error": "not_found"}, status_code=404)
    except ContentRatingError as exc:
        code_upper = re.sub(r"[^A-Z0-9_]", "_", str(exc.error_code or "CONTENT_RATING_ERROR").upper())
        if not code_upper or not code_upper[0].isalpha():
            code_upper = "CONTENT_RATING_ERROR"
        return JSONResponse({"code": code_upper[:64], "error": exc.error_code, "message": exc.message}, status_code=exc.status_code)



