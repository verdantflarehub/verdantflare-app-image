from __future__ import annotations

import asyncio
import hmac
import os
from pathlib import Path
from typing import Any
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .artifacts import ArtifactError, ArtifactNotFound, ArtifactStore, etag_matches
from .content_rating import ContentRatingError, include_nsfw_from_headers
from .tasks import MAX_SQLITE_INT, TaskNotFound, TaskStillExecuting, TaskStore, parse_sort_cursor

STATIC_HTML_PATH = Path(__file__).parent / "static" / "index.html"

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


def check_auth(request: Request) -> bool:
    token = os.environ.get("IMAGE_MCP_BEARER_TOKEN", "").strip()
    if not token:
        return True

    # 1. Check Header
    auth_header = request.headers.get("authorization", "")
    if auth_header and hmac.compare_digest(auth_header, f"Bearer {token}"):
        return True

    # 2. Check Query Param
    query_token = request.query_params.get("token", "")
    if query_token and hmac.compare_digest(query_token, token):
        return True

    # 3. Check X-MCP-Token Header
    x_token = request.headers.get("x-mcp-token", "")
    if x_token and hmac.compare_digest(x_token, token):
        return True

    return False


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


def _enrich_task_dict(
    record: Any,
    artifacts_store: ArtifactStore,
    ratings_store: Any,
    *,
    ratings_bulk: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    value = record.to_dict()
    sort_cursor = getattr(record, "sort_cursor", None)
    if sort_cursor:
        value["sort_cursor"] = sort_cursor
    if record.artifact_id:
        try:
            art = artifacts_store.get(record.artifact_id, record.project_id)
            metadata = art.metadata or {}
            media_info: dict[str, Any] = {
                k: metadata[k]
                for k in ("width", "height", "format")
                if k in metadata and metadata[k] is not None and metadata[k] != ""
            }
            if art.size_bytes and art.size_bytes > 0:
                media_info["size_bytes"] = art.size_bytes
                media_info["sizeBytes"] = art.size_bytes
            if art.media_type:
                media_info["media_type"] = art.media_type
            if art.sha256:
                media_info["sha256"] = art.sha256
            value["media"] = media_info
            if "width" in media_info:
                value["outputWidth"] = media_info["width"]
            if "height" in media_info:
                value["outputHeight"] = media_info["height"]
            if "format" in media_info:
                value["outputFormat"] = media_info["format"]
            if "size_bytes" in media_info:
                value["outputSizeBytes"] = media_info["size_bytes"]
            if art.media_type:
                value["outputMediaType"] = art.media_type
            if art.sha256:
                value["outputSha256"] = art.sha256
        except (OSError, ValueError, KeyError, ArtifactNotFound):
            pass
    if ratings_store is not None:
        if ratings_bulk is not None:
            by_version, by_task = ratings_bulk
            matched = (by_version.get(record.artifact_id) if record.artifact_id else None) or by_task.get(record.task_id)
            value.update(ratings_store.format_ui_fields(matched, can_write=True))
        else:
            value.update(
                ratings_store.ui_fields(
                    record.artifact_id,
                    task_id=record.task_id,
                    can_write=True,
                )
            )
    return value


def _get_list_capabilities(queue_manager: Any) -> Any:
    try:
        return queue_manager.capabilities(allow_stale=True)
    except TypeError:
        return queue_manager.capabilities()


async def api_list_tasks(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    tasks_store = request.app.state.tasks
    ratings_store = getattr(request.app.state, "ratings", None)
    if ratings_store is None or ratings_store.db_path != tasks_store.db_path:
        from .content_rating import ContentRatingStore
        ratings_store = ContentRatingStore(tasks_store.db_path, domain="image")
        request.app.state.ratings = ratings_store
    include_nsfw = include_nsfw_from_headers(request.headers)
    project_id = request.query_params.get("project_id")
    engine = request.query_params.get("engine")
    status = request.query_params.get("status")
    q = request.query_params.get("q", "").strip()
    raw_before_cursor = request.query_params.get("before_cursor")
    parsed_cursor: tuple[str, int] | None = None
    try:
        raw_limit = request.query_params.get("limit", "50")
        raw_offset = request.query_params.get("offset", "0")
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
        return JSONResponse({"error": "invalid_query"}, status_code=400)

    artifacts_store = request.app.state.artifacts
    queue_manager = request.app.state.queue_manager

    def _query_and_build() -> dict[str, Any]:
        if parsed_cursor is not None:
            records, total = tasks_store.list_tasks(
                project_id=project_id,
                q=q,
                engine=engine,
                status=status,
                limit=limit + 1,
                offset=0,
                include_nsfw=include_nsfw,
                before_cursor=parsed_cursor,
            )
            has_more = len(records) > limit
            records = records[:limit]
        else:
            records, total = tasks_store.list_tasks(
                project_id=project_id,
                q=q,
                engine=engine,
                status=status,
                limit=limit,
                offset=offset,
                include_nsfw=include_nsfw,
            )
            has_more = (offset + len(records)) < total

        ratings_bulk = (
            ratings_store.load_all_ratings()
            if ratings_store is not None and hasattr(ratings_store, "load_all_ratings")
            else None
        )
        values = [
            _enrich_task_dict(record, artifacts_store, ratings_store, ratings_bulk=ratings_bulk)
            for record in records
        ]
        next_cursor = values[-1].get("sort_cursor") if (has_more and values) else None
        return {
            "tasks": values,
            "capabilities": _get_list_capabilities(queue_manager),
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": has_more,
            "next_cursor": next_cursor,
        }

    payload = await asyncio.to_thread(_query_and_build)
    return JSONResponse(payload)


async def api_get_task(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    task_id = str(request.path_params.get("task_id", "")).strip()
    tasks_store = request.app.state.tasks
    ratings_store = _get_ratings_store(request)
    include_nsfw = include_nsfw_from_headers(request.headers)
    try:
        record = tasks_store.get(task_id)
        if not include_nsfw and ratings_store is not None:
            if ratings_store.is_nsfw(record.artifact_id or record.task_id, task_id=record.task_id):
                return JSONResponse({"error": "not_found"}, status_code=404)
        if record.engine == "google-flow" and record.status == "running" and record.phase:
            manager = getattr(request.app.state, "queue_manager", None)
            if manager is not None:
                try:
                    await asyncio.to_thread(manager._recover_channel_unknown, record)
                    record = tasks_store.get(task_id)
                except Exception:
                    pass
        value = _enrich_task_dict(record, request.app.state.artifacts, ratings_store)
        return JSONResponse(value)
    except TaskNotFound:
        return JSONResponse({"error": "not_found"}, status_code=404)


async def api_task_stats(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    tasks_store = request.app.state.tasks
    include_nsfw = include_nsfw_from_headers(request.headers)
    stats = tasks_store.get_stats(include_nsfw=include_nsfw)
    return JSONResponse(stats)


async def api_create_task(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    project_id = str(body.get("project_id", "default")).strip() or "default"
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
        resolved_model = model or "nano2"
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
            "sref", "sw", "cref", "cw", "personalize", "hd", "raw", "thinking",
            "upscale", "upscale_index",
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

    import uuid
    if engine in ("grok", "google-flow") and not body.get("idempotency_key"):
        return JSONResponse({"error": "idempotency_key_required"}, status_code=400)
    idempotency_key = str(body.get("idempotency_key", "")).strip() or f"ui-{uuid.uuid4().hex[:12]}"

    tasks_store = request.app.state.tasks
    queue_mgr = getattr(request.app.state, "queue_manager", None)

    try:
        for key in ("channel_account_id", "budget_limit", "budget_unit"):
            if body.get(key) is not None:
                params[key] = body[key]
        if "budget_limit" not in params and queue_mgr is not None:
            ch = {"gemini": queue_mgr.google_channel,
                  "grok": queue_mgr.grok_channel,
                  "codex": queue_mgr.chatgpt_channel,
                  "apimart": queue_mgr.apimart_channel}.get(engine)
            if ch is not None:
                params["budget_limit"] = os.environ.get("IMAGE_DEFAULT_BUDGET_LIMIT", "1")
        if engine == "midjourney" and not body.get("resolution"):
            params.pop("resolution", None)
        params = queue_mgr.prepare(engine, project_id, params)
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

    if task.status == "queued" and queue_mgr:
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
        return task.artifact_id or task.task_id, task.task_id, task.project_id
    try:
        art = artifacts_store.get(version_id, project_id_hint)
        records, _ = tasks_store.list_tasks(project_id=art.project_id, limit=1000, include_nsfw=True)
        matched_task_id = next((r.task_id for r in records if r.artifact_id == art.artifact_id), None)
        return art.artifact_id, matched_task_id, art.project_id
    except ArtifactNotFound:
        task = tasks_store.get(version_id)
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


async def api_artifact_content(request: Request) -> Response:
    try:
        artifact_id = request.path_params.get("artifact_id")
        if not artifact_id:
            return JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
        include_nsfw = include_nsfw_from_headers(request.headers)
        tasks_store: TaskStore = request.app.state.tasks
        artifacts_store: ArtifactStore = request.app.state.artifacts
        ratings_store = _get_ratings_store(request)
        matched_task = tasks_store.find_by_artifact_or_task(artifact_id)
        if not include_nsfw and ratings_store is not None:
            if ratings_store.is_nsfw(artifact_id, task_id=matched_task.task_id if matched_task else None):
                return JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
        rec = artifacts_store.get(artifact_id, matched_task.project_id if matched_task else None)
        etag = f'"{rec.sha256}"'
        cache_headers = {
            "Cache-Control": "private, max-age=2592000, immutable",
            "ETag": etag,
        }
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
        artifact_id = request.path_params.get("artifact_id")
        if not artifact_id:
            return JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
        include_nsfw = include_nsfw_from_headers(request.headers)
        tasks_store: TaskStore = request.app.state.tasks
        artifacts_store: ArtifactStore = request.app.state.artifacts
        ratings_store = _get_ratings_store(request)
        matched_task = tasks_store.find_by_artifact_or_task(artifact_id)
        if not include_nsfw and ratings_store is not None:
            if ratings_store.is_nsfw(artifact_id, task_id=matched_task.task_id if matched_task else None):
                return JSONResponse({"error": "artifact_not_found"}, status_code=404, headers={"Cache-Control": "no-store"})
        rec = artifacts_store.get(artifact_id, matched_task.project_id if matched_task else None)
        etag = artifacts_store.thumbnail_etag(rec.sha256, edge)
        cache_headers = {
            "Cache-Control": "private, max-age=2592000, immutable",
            "ETag": etag,
        }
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
        return JSONResponse({"error": str(exc)}, status_code=415, headers={"Cache-Control": "no-store"})


async def api_upload_artifact(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    try:
        form = await request.form()
        project_id = str(form.get("project_id", "default")).strip() or "default"
        upload_file = form.get("file")
        if not upload_file:
            return JSONResponse({"error": "file_is_required"}, status_code=400)
        filename = getattr(upload_file, "filename", "upload.png") or "upload.png"
        content = await upload_file.read()
        artifacts_store = request.app.state.artifacts
        rec = artifacts_store.create_from_bytes(
            project_id=project_id,
            filename=filename,
            data=content,
            media_type=getattr(upload_file, "content_type", "image/png") or "image/png",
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
        return JSONResponse({"error": str(exc)}, status_code=400)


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
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    task_id = str(request.path_params.get("task_id", "")).strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)
    title = str(body.get("title", "")).strip()
    if not title:
        return JSONResponse({"error": "title_required"}, status_code=400)
    try:
        updated = request.app.state.tasks.rename_task(task_id, title)
        return JSONResponse({"ok": True, "task_id": updated.task_id, "title": updated.to_dict()["title"], "task": updated.to_dict()})
    except TaskNotFound:
        return JSONResponse({"error": "not_found"}, status_code=404)
    except ValueError as exc:
        err_code = str(exc)
        status_code = 409 if err_code == "comfyui_worker_image_digest_mismatch" else 400
        return JSONResponse({"error": err_code}, status_code=status_code)


async def api_cleanup_tasks(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "invalid_json"}, status_code=400)
    clean_unknown = bool(body.get("clean_unknown", True))
    clean_failed = bool(body.get("clean_failed", False))
    engine = str(body.get("engine") or "").strip() or None
    if not clean_unknown and not clean_failed:
        return JSONResponse({"error": "empty_cleanup_selection"}, status_code=400)
    queue_mgr = getattr(request.app.state, "queue_manager", None)
    if queue_mgr is not None and hasattr(queue_mgr, "cleanup_tasks"):
        result = await asyncio.to_thread(
            queue_mgr.cleanup_tasks,
            clean_unknown=clean_unknown,
            clean_failed=clean_failed,
            engine=engine,
        )
        return JSONResponse(result)
    tasks_store: TaskStore = request.app.state.tasks
    cleaned_unknown_ids: list[str] = []
    cleaned_failed_ids: list[str] = []
    if clean_failed:
        failed_records, _ = tasks_store.list_tasks(status="failed", engine=engine, limit=10000, include_nsfw=True)
        for rec in failed_records:
            tasks_store.delete_task(rec.task_id)
            cleaned_failed_ids.append(rec.task_id)
    return JSONResponse({
        "ok": True,
        "recovered_count": 0,
        "cleaned_unknown_count": len(cleaned_unknown_ids),
        "cleaned_failed_count": len(cleaned_failed_ids),
        "recovered_task_ids": [],
        "cleaned_unknown_task_ids": cleaned_unknown_ids,
        "cleaned_failed_task_ids": cleaned_failed_ids,
    })


async def api_delete_task(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    task_id = str(request.path_params.get("task_id", "")).strip()
    if task_id == "_cleanup":
        return await api_cleanup_tasks(request)
    try:
        tasks_store: TaskStore = request.app.state.tasks
        rec = tasks_store.get(task_id)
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
                    return JSONResponse({"error": "original_call_pending"}, status_code=409)
                confirmed_terminal = True
        if rec.engine == "comfyui":
            if rec.status not in ("completed", "failed", "canceled"):
                if queue_mgr is None:
                    return JSONResponse(
                        {"error": "task_cancel_pending", "status": rec.status, "task_id": task_id},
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
                return JSONResponse({"error": "original_call_pending"}, status_code=409)
            try:
                await asyncio.to_thread(queue_mgr.midjourney_channel.delete_outputs, queue_mgr, rec)
            except Exception:
                return JSONResponse({"error": "artifact_delete_pending"}, status_code=503)
        tasks_store.delete_task(task_id, confirmed_terminal=confirmed_terminal)
        if rec.engine == "comfyui" and queue_mgr is not None:
            try:
                journal = queue_mgr._comfyui_journal(task_id)
                for path in (journal, journal.with_suffix(".tmp"), journal.with_suffix(".cancel")):
                    path.unlink(missing_ok=True)
            except Exception:
                pass
        return JSONResponse({"ok": True, "deleted": True, "task_id": task_id})
    except TaskNotFound:
        return JSONResponse({"error": "not_found"}, status_code=404)
    except TaskStillExecuting:
        return JSONResponse({"error": "original_call_pending", "task_id": task_id}, status_code=409)


async def api_task_content_rating(request: Request) -> Response:
    if not check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    task_id = str(request.path_params.get("task_id", "")).strip()
    try:
        body = await request.json() if await request.body() else {}
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    action = str(body.get("action", "")).strip().lower()
    if action not in ("mark", "clear"):
        rating_val = str(body.get("rating", "")).strip().lower()
        if rating_val == "nsfw":
            action = "mark"
        elif rating_val == "general":
            action = "clear"
        else:
            return JSONResponse({"error": "invalid_action"}, status_code=400)

    actor_user_id = (
        request.headers.get("x-user-id", "").strip()
        or str(body.get("actor_user_id") or body.get("user_id") or "human").strip()
    )
    reason = str(body.get("reason") or body.get("note") or "manual_card_action").strip()
    tasks_store: TaskStore = request.app.state.tasks
    ratings_store = _get_ratings_store(request)
    try:
        task = tasks_store.get(task_id)
        primary_ver = task.artifact_id or task.task_id
        candidate_ids = [cid for cid in dict.fromkeys([primary_ver, task.task_id, task.artifact_id]) if cid]
        res: dict[str, Any] = {}
        if action == "mark":
            res = ratings_store.mark_rating(
                version_id=primary_ver,
                project_id=task.project_id,
                actor_user_id=actor_user_id,
                reason=reason,
                task_id=task.task_id,
            )
            for cid in candidate_ids:
                if cid != primary_ver:
                    ratings_store.mark_rating(
                        version_id=cid,
                        project_id=task.project_id,
                        actor_user_id=actor_user_id,
                        reason=reason,
                        task_id=task.task_id,
                    )
        else:
            res = ratings_store.clear_rating(
                version_id=primary_ver,
                project_id=task.project_id,
                actor_user_id=actor_user_id,
                note=reason,
                task_id=task.task_id,
            )
            for cid in candidate_ids:
                if cid != primary_ver:
                    ratings_store.clear_rating(
                        version_id=cid,
                        project_id=task.project_id,
                        actor_user_id=actor_user_id,
                        note=reason,
                        task_id=task.task_id,
                    )
        ui = ratings_store.ui_fields(task.artifact_id, task_id=task.task_id, can_write=True)
        return JSONResponse({"ok": True, "task_id": task.task_id, **res, **ui})
    except TaskNotFound:
        return JSONResponse({"error": "not_found"}, status_code=404)
    except ContentRatingError as exc:
        return JSONResponse({"error": exc.error_code, "message": exc.message}, status_code=exc.status_code)



