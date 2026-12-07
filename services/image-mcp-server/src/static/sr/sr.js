(() => {
  'use strict';

  const MAX_OUTPUT_PIXELS = 40_000_000;
  const MAX_FILE_BYTES = 20_447_232; // 19.5 MiB soft file ceiling to keep multipart body <= 20 MiB
  const ALLOWED_MIMES = new Set(['image/png', 'image/jpeg', 'image/webp']);
  const params = new URLSearchParams(location.search);
  const isEmbedded = params.get('embed') === '1' && window.parent !== window;
  const viewEpoch = params.get('view') || '';
  const hostOrigin = (() => {
    try {
      const origin = document.referrer ? new URL(document.referrer).origin : location.origin;
      return origin && origin !== 'null' ? origin : '*';
    } catch {
      return '*';
    }
  })();

  const $ = (id) => document.getElementById(id);
  const state = {
    page: 'list',
    viewMode: 'gallery',
    q: '',
    scaleFilter: '',
    projectFilter: '',
    statusFilter: '',
    tasks: [],
    total: 0,
    nextCursor: null,
    hasMore: false,
    activeTask: null,
    includeNsfw: false,
    // New task state
    selectedFile: null,
    selectedArtifactId: null,
    selectedWidth: 0,
    selectedHeight: 0,
    selectedScale: 2,
    selectedCreativity: 2,
    // Split curtain state
    splitPct: 50,
    zoom: 1,
    panX: 0,
    panY: 0,
    holdingBefore: false,
    inspectorCollapsed: false,
    pollTimer: null,
    blobUrls: new Map(),
    beforeBytes: null,
    beforeMime: '',
    afterBytes: null,
    afterMime: '',
  };

  let nextReqId = 0;
  const pendingReqs = new Map();

  function showToast(msg) {
    const el = $('srToast');
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { el.hidden = true; }, 2800);
  }

  function applyTheme(t) {
    const norm = t === 'dark' ? 'dark' : 'light';
    document.documentElement.dataset.theme = norm;
    document.body.dataset.theme = norm;
  }

  if (params.get('theme')) applyTheme(params.get('theme'));
  if (isEmbedded) {
    document.documentElement.dataset.embedded = 'true';
    document.body.dataset.embedded = 'true';
  }

  function revokeAllBlobs() {
    for (const url of state.blobUrls.values()) {
      try { URL.revokeObjectURL(url); } catch {}
    }
    state.blobUrls.clear();
  }

  function postToHost(payload, transfer) {
    if (!isEmbedded) return;
    window.parent.postMessage({ channel: 'vf-image', view: viewEpoch, ...payload }, hostOrigin, transfer);
  }

  function notifyResize() {
    if (!isEmbedded) return;
    const appEl = $('srApp');
    const contentH = appEl ? Math.ceil(appEl.getBoundingClientRect().height) + 20 : 640;
    const h = Math.max(contentH, 600);
    postToHost({ type: 'resize', height: h });
  }

  function studioRequest(path, options = {}) {
    if (!isEmbedded) {
      const headers = { ...(options.headers || {}) };
      if (state.includeNsfw) headers['X-VF-Include-NSFW'] = '1';
      let body = options.body;
      if (body && typeof body === 'object' && !(body instanceof FormData)) {
        headers['Content-Type'] = 'application/json';
        body = JSON.stringify(body);
      }
      return fetch(path, { method: options.method || 'GET', headers, body });
    }
    return new Promise((resolve, reject) => {
      const id = ++nextReqId;
      const timer = setTimeout(() => {
        pendingReqs.delete(id);
        reject(new Error('请求超时，请重试。'));
      }, 95000);
      pendingReqs.set(id, { resolve, reject, timer });
      let reqBody = options.body;
      if (reqBody && typeof reqBody === 'object') reqBody = JSON.stringify(reqBody);
      postToHost({ type: 'request', id, path, method: options.method || 'GET', body: reqBody });
    });
  }

  function studioBinaryFetch(path) {
    if (!isEmbedded) {
      return fetch(path).then(async (resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const mime = (resp.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
        if (!ALLOWED_MIMES.has(mime)) throw new Error('不支持的图片 MIME 类型');
        const bytes = await resp.arrayBuffer();
        return { bytes, mime };
      });
    }
    return new Promise((resolve, reject) => {
      const id = ++nextReqId;
      const timer = setTimeout(() => {
        pendingReqs.delete(id);
        reject(new Error('图片读取超时。'));
      }, 65000);
      pendingReqs.set(id, {
        resolve: (resp) => {
          if (!resp.ok) return reject(new Error(`HTTP ${resp.status}`));
          const mime = (resp.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
          if (!ALLOWED_MIMES.has(mime)) return reject(new Error('不支持的图片 MIME 类型'));
          resp.arrayBuffer().then((bytes) => resolve({ bytes, mime }), reject);
        },
        reject,
        timer,
      });
      postToHost({ type: 'binary', id, path });
    });
  }

  async function studioUploadImage(file) {
    if (!ALLOWED_MIMES.has(file.type)) {
      throw new Error('仅支持 PNG、JPG、WebP 格式图片。');
    }
    if (file.size > MAX_FILE_BYTES) {
      throw new Error('图片超过 19.5 MiB 单文件软上限（服务端总请求体硬上限 20 MiB）。');
    }
    if (!isEmbedded) {
      const fd = new FormData();
      fd.append('file', file, file.name);
      const resp = await fetch('/api/sr/upload', { method: 'POST', body: fd });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || `上传失败 (HTTP ${resp.status})`);
      return data;
    }
    const bytes = await file.arrayBuffer();
    return new Promise((resolve, reject) => {
      const id = ++nextReqId;
      const timer = setTimeout(() => {
        pendingReqs.delete(id);
        reject(new Error('图片上传超时，请重试。'));
      }, 95000);
      pendingReqs.set(id, {
        resolve: async (resp) => {
          const data = await resp.json().catch(() => ({}));
          if (!resp.ok) return reject(new Error(data.error || `上传失败 (HTTP ${resp.status})`));
          resolve(data);
        },
        reject,
        timer,
      });
      postToHost(
        {
          type: 'media-upload',
          id,
          path: '/api/sr/upload',
          filename: file.name || 'upload.png',
          mime: file.type,
          bytes,
        },
        [bytes]
      );
    });
  }

  async function getBlobUrl(path) {
    if (!path || !path.startsWith('/artifacts/')) return null;
    if (state.blobUrls.has(path)) return state.blobUrls.get(path);
    const { bytes, mime } = await studioBinaryFetch(path);
    const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    state.blobUrls.set(path, url);
    return url;
  }

  function formatBytes(n) {
    if (!Number.isFinite(n) || n <= 0) return '--';
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    if (n >= 1024) return `${(n / 1024).toFixed(0)} KB`;
    return `${n} B`;
  }

  function formatSpec(task) {
    const m = task.media || {};
    const fmt = (m.format || task.outputFormat || '').toUpperCase();
    const w = m.width || task.outputWidth;
    const h = m.height || task.outputHeight;
    const sz = m.size_bytes || task.outputSizeBytes;
    const parts = ['kandinsky-imagesr-2.0', 'SR'];
    if (fmt) parts.push(fmt);
    if (w && h) parts.push(`${w}×${h} px`);
    if (sz) parts.push(formatBytes(sz));
    return parts.join(' · ');
  }

  function statusLabel(st) {
    return ({ completed: '已完成', running: '生成中', queued: '排队中', failed: '已失败', canceled: '已取消' }[st] || st || '--');
  }

  function renderHeader() {
    const bc = $('srBreadcrumb');
    const titleRow = $('srTitleRow');
    const app = $('srApp');
    app.classList.toggle('detail-mode', state.page === 'detail');

    if (state.page === 'list') {
      bc.hidden = true;
      bc.innerHTML = '';
      titleRow.hidden = false;
    } else if (state.page === 'new') {
      titleRow.hidden = true;
      if (isEmbedded) {
        bc.hidden = true;
        bc.innerHTML = '';
      } else {
        bc.hidden = false;
        bc.innerHTML = `<button type="button" id="bcHome">ImageSR 2.0</button><span>/</span><span>新建任务</span>`;
        $('bcHome').onclick = () => navigateTo('/sr');
      }
    } else if (state.page === 'detail') {
      titleRow.hidden = true;
      if (isEmbedded) {
        bc.hidden = true;
        bc.innerHTML = '';
      } else {
        const tid = state.activeTask ? state.activeTask.task_id : '';
        bc.hidden = false;
        bc.innerHTML = `<button type="button" id="bcHome">ImageSR 2.0</button><span>/</span><button type="button" id="bcTasks">任务</button><span>/</span><span class="mono">${tid}</span>`;
        $('bcHome').onclick = () => navigateTo('/sr');
        $('bcTasks').onclick = () => navigateTo('/sr');
      }
    }
  }

  function navigateTo(srPath, pushHistory = true) {
    clearTimeout(state.pollTimer);
    if (isEmbedded) {
      postToHost({ type: 'navigate', path: srPath });
    } else if (pushHistory && location.pathname !== srPath) {
      history.pushState({}, '', srPath);
    }
    applyRoute(srPath);
  }

  function applyRoute(srPath) {
    const clean = (srPath || '/sr').split('?')[0].split('#')[0];
    const mTask = /^\/sr\/tasks\/([A-Za-z0-9_-]+)$/.exec(clean);
    if (clean === '/sr/new') {
      state.page = 'new';
      $('pageList').hidden = true;
      $('pageNew').hidden = false;
      $('pageDetail').hidden = true;
      renderHeader();
      updatePreflight();
      notifyResize();
      return;
    }
    if (mTask) {
      state.page = 'detail';
      $('pageList').hidden = true;
      $('pageNew').hidden = true;
      $('pageDetail').hidden = false;
      renderHeader();
      loadTaskDetail(mTask[1]);
      notifyResize();
      return;
    }
    state.page = 'list';
    $('pageList').hidden = false;
    $('pageNew').hidden = true;
    $('pageDetail').hidden = true;
    renderHeader();
    loadStatus();
    loadTasks(false);
  }

  async function loadStatus() {
    try {
      const resp = await studioRequest('/api/sr/status');
      if (!resp.ok) return;
      const data = await resp.json();
      const badge = $('gpuStatusBadge');
      badge.dataset.state = data.state || 'unknown';
      if (data.state === 'running') {
        badge.textContent = `本地 5090 · 运行中 (${data.active_tasks || 1} 项)`;
      } else if (data.state === 'idle') {
        badge.textContent = '本地 5090 · 休眠 0 MiB';
      } else {
        badge.textContent = '本地 5090 · 待命（状态未知）';
      }
    } catch {}
  }

  async function loadTasks(append) {
    if (!append) {
      $('listLoading').hidden = false;
      $('listError').hidden = true;
      $('listEmpty').hidden = true;
      $('galleryGrid').hidden = true;
      $('tableWrap').hidden = true;
    }
    const qs = new URLSearchParams();
    qs.set('limit', '24');
    if (state.q) qs.set('q', state.q);
    if (state.scaleFilter) qs.set('scale', state.scaleFilter);
    if (state.projectFilter) qs.set('project_id', state.projectFilter);
    if (state.statusFilter) qs.set('status', state.statusFilter);
    if (append && state.nextCursor) qs.set('before_cursor', state.nextCursor);

    try {
      const resp = await studioRequest('/api/sr/tasks?' + qs.toString());
      if (!resp.ok) throw new Error(`加载失败 (HTTP ${resp.status})`);
      const data = await resp.json();
      state.tasks = append ? state.tasks.concat(data.tasks || []) : (data.tasks || []);
      state.total = data.total || 0;
      state.hasMore = Boolean(data.has_more);
      state.nextCursor = data.next_cursor || null;

      if (data.counts) {
        state.counts = data.counts;
        document.querySelectorAll('[data-count]').forEach((el) => {
          const key = el.dataset.count;
          el.textContent = String(data.counts[key] ?? 0);
        });
        syncCleanupButton();
      }
      if (Array.isArray(data.projects)) {
        const sel = $('projectFilter');
        const cur = state.projectFilter;
        sel.innerHTML = '<option value="">全部项目</option>' + data.projects.map((p) => `<option value="${p}">${p}</option>`).join('');
        sel.value = cur;
      }

      $('listSummary').textContent = `已加载 ${state.tasks.length} / 共 ${state.total} 项`;
      $('listLoading').hidden = true;
      renderTaskList();
      notifyResize();
    } catch (err) {
      $('listLoading').hidden = true;
      $('listError').textContent = err.message || '加载失败';
      $('listError').hidden = false;
    }
  }

  function renderTaskList() {
    $('loadMoreWrap').hidden = !state.hasMore;
    if (!state.tasks.length) {
      $('listEmpty').hidden = false;
      $('galleryGrid').hidden = true;
      $('tableWrap').hidden = true;
      return;
    }
    $('listEmpty').hidden = true;
    if (state.viewMode === 'gallery') {
      $('tableWrap').hidden = true;
      const grid = $('galleryGrid');
      grid.hidden = false;
      grid.innerHTML = '';
      for (const t of state.tasks) {
        const card = document.createElement('article');
        card.className = 'task-card';
        card.onclick = () => navigateTo(`/sr/tasks/${encodeURIComponent(t.task_id)}`);
        const thumbPath = t.output_thumbnail_path || t.source_media?.thumbnail_path || null;
        card.innerHTML = `
          <div class="card-top">
            <span class="service-pill">kandinsky-imagesr-2.0 × 🖥 本地</span>
            <span class="tag-badge accent">SR · ${t.scale || 2}x</span>
          </div>
          <div class="card-thumb"><span class="sr-muted">${statusLabel(t.status)}</span></div>
          <div class="card-body">
            <div class="card-title">${escapeHtml(t.title || t.task_id)}</div>
            <div class="card-spec">${escapeHtml(formatSpec(t))}</div>
            <div class="card-foot">
              <span class="status-badge ${escapeHtml(t.status)}">${statusLabel(t.status)}</span>
              ${deleteButtonHtml(t)}
            </div>
          </div>`;
        bindDeleteButton(card, t);
        if (thumbPath) {
          getBlobUrl(thumbPath + '?edge=320').then((url) => {
            if (!url) return;
            const holder = card.querySelector('.card-thumb');
            holder.innerHTML = '';
            const img = document.createElement('img');
            img.src = url;
            img.alt = t.title || t.task_id;
            holder.appendChild(img);
          }).catch(() => {});
        }
        grid.appendChild(card);
      }
    } else {
      $('galleryGrid').hidden = true;
      $('tableWrap').hidden = false;
      const body = $('tableBody');
      body.innerHTML = '';
      for (const t of state.tasks) {
        const tr = document.createElement('tr');
        tr.onclick = () => navigateTo(`/sr/tasks/${encodeURIComponent(t.task_id)}`);
        tr.innerHTML = `
          <td><div class="table-thumb"></div></td>
          <td><div><strong>${escapeHtml(t.title || t.task_id)}</strong></div><div class="mono sr-muted">${escapeHtml(t.task_id)}</div></td>
          <td class="mono">${t.scale || 2}x / c=${t.creativity ?? 2}</td>
          <td><span class="status-badge ${escapeHtml(t.status)}">${statusLabel(t.status)}</span></td>
          <td class="mono">${escapeHtml(formatSpec(t))}</td>
          <td class="mono sr-muted">${escapeHtml((t.created_at || '').slice(0, 19).replace('T', ' '))}</td>
          <td class="col-actions">${deleteButtonHtml(t)}</td>`;
        bindDeleteButton(tr, t);
        const thumbPath = t.output_thumbnail_path || t.source_media?.thumbnail_path || null;
        if (thumbPath) {
          getBlobUrl(thumbPath + '?edge=320').then((url) => {
            if (!url) return;
            const img = document.createElement('img');
            img.className = 'table-thumb';
            img.src = url;
            img.alt = '';
            tr.firstElementChild.innerHTML = '';
            tr.firstElementChild.appendChild(img);
          }).catch(() => {});
        }
        body.appendChild(tr);
      }
    }
  }

  const TRASH_ICON_SVG = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path><path d="M10 11v6"></path><path d="M14 11v6"></path><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"></path></svg>';

  function deleteButtonHtml(t) {
    const busy = t.status === 'running';
    const tip = busy ? '任务正在 5090 执行中，完成或失败后才能删除' : '删除该任务';
    return `<button type="button" class="icon-btn-delete" data-action="delete" aria-label="删除任务" title="${tip}"${busy ? ' disabled' : ''}>${TRASH_ICON_SVG}</button>`;
  }

  function syncCleanupButton() {
    const btn = $('btnCleanup');
    if (!btn) return;
    const failed = Number(state.counts?.failed || 0);
    btn.disabled = failed <= 0;
    btn.classList.toggle('has-cleanup', failed > 0);
    btn.title = failed > 0 ? `批量清理 ${failed} 条已失败任务` : '当前没有可清理的已失败任务';
  }

  function syncCleanupDialogState() {
    const failed = Number(state.counts?.failed || 0);
    const chk = $('chkCleanFailed');
    const card = $('cardCheckFailed');
    if (card && chk) card.classList.toggle('checked-danger', chk.checked);
    const badge = $('srCleanupFailedBadge');
    if (badge) badge.textContent = `${failed} 项`;
    const count = chk && chk.checked ? failed : 0;
    const summary = $('srCleanupSummary');
    if (summary) summary.textContent = `共 ${count} 项待清理`;
    const confirmBtn = $('btnConfirmCleanup');
    if (confirmBtn) confirmBtn.disabled = count <= 0;
  }

  let cleanupRunning = false;
  async function openCleanupDialog() {
    const dialog = $('srCleanupDialog');
    if (!dialog || dialog.open || cleanupRunning) return;
    const chk = $('chkCleanFailed');
    if (chk) chk.checked = true;
    syncCleanupDialogState();
    const ok = await new Promise((resolve) => {
      dialog.returnValue = '';
      dialog.addEventListener('close', () => resolve(dialog.returnValue === 'confirm'), { once: true });
      dialog.showModal();
    });
    if (!ok || !chk?.checked) return;
    cleanupRunning = true;
    const btn = $('btnCleanup');
    if (btn) { btn.disabled = true; btn.textContent = '清理中…'; }
    try {
      const resp = await studioRequest('/api/tasks/cleanup', {
        method: 'POST',
        body: { clean_unknown: false, clean_failed: true, engine: 'image-sr' },
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data.ok !== true) {
        throw new Error(data.error || `清理失败 (HTTP ${resp.status})`);
      }
      const n = Number(data.cleaned_failed_count || 0);
      showToast(n > 0 ? `已清理 ${n} 条已失败任务` : '没有需要清理的已失败任务');
      await loadStatus();
      await loadTasks(false);
    } catch (err) {
      showToast(err.message || '清理失败');
    } finally {
      cleanupRunning = false;
      if (btn) btn.textContent = '清理';
      syncCleanupButton();
    }
  }

  function bindDeleteButton(root, t) {
    const btn = root.querySelector('[data-action="delete"]');
    if (!btn) return;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      deleteTask(t, btn);
    });
  }

  function confirmDelete(t) {
    const dialog = $('srDeleteDialog');
    if (dialog.open) return Promise.resolve(false);
    $('srDeleteDialogTarget').textContent = t.title && t.title !== t.task_id ? `${t.title}（${t.task_id}）` : t.task_id;
    return new Promise((resolve) => {
      dialog.returnValue = '';
      dialog.addEventListener('close', () => resolve(dialog.returnValue === 'confirm'), { once: true });
      dialog.showModal();
    });
  }

  const pendingDeletes = new Set();
  async function deleteTask(t, btn) {
    if (!t || !t.task_id || pendingDeletes.has(t.task_id)) return;
    if (!await confirmDelete(t)) return;
    pendingDeletes.add(t.task_id);
    const labelEl = btn ? btn.querySelector('.btn-label') : null;
    const prevLabel = labelEl ? labelEl.textContent : '';
    if (btn) {
      btn.disabled = true;
      btn.classList.add('is-busy');
      if (labelEl) labelEl.textContent = '删除中…';
    }
    try {
      const resp = await studioRequest(`/api/tasks/${encodeURIComponent(t.task_id)}/delete`, { method: 'POST', body: {} });
      const data = await resp.json().catch(() => ({}));
      if (resp.status === 404) {
        showToast('任务已不存在，已刷新列表');
      } else if (resp.status === 409) {
        throw new Error('任务仍在 5090 执行中，完成或失败后再删除。');
      } else if (!resp.ok || data.ok !== true || data.deleted !== true || data.task_id !== t.task_id) {
        throw new Error(data.error || `删除失败 (HTTP ${resp.status})`);
      } else {
        showToast('已删除任务');
      }
      state.tasks = state.tasks.filter((x) => x.task_id !== t.task_id);
      if (state.page === 'detail') {
        state.activeTask = null;
        navigateTo('/sr');
      } else {
        loadStatus();
        loadTasks(false);
      }
    } catch (err) {
      showToast(err.message || '删除失败');
      if (btn) btn.disabled = false;
    } finally {
      pendingDeletes.delete(t.task_id);
      if (btn) btn.classList.remove('is-busy');
      if (labelEl) labelEl.textContent = prevLabel || '删除任务';
    }
  }

  function escapeHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  // Page 2: New task logic
  function handleLocalFile(file) {
    $('uploadNotice').hidden = true;
    if (!file) return;
    if (!ALLOWED_MIMES.has(file.type)) {
      $('uploadNotice').textContent = '仅支持 PNG、JPG、WebP 格式图片。';
      $('uploadNotice').hidden = false;
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      $('uploadNotice').textContent = `图片体积 ${formatBytes(file.size)} 超过 19.5 MiB 单文件软上限。`;
      $('uploadNotice').hidden = false;
      return;
    }
    state.selectedFile = file;
    state.selectedArtifactId = null;
    const url = URL.createObjectURL(file);
    const img = $('sourcePreviewImg');
    img.onload = () => {
      state.selectedWidth = img.naturalWidth;
      state.selectedHeight = img.naturalHeight;
      $('sourceMetaText').textContent = `${file.name} · ${state.selectedWidth}×${state.selectedHeight} px · ${formatBytes(file.size)}`;
      $('dropPlaceholder').hidden = true;
      $('previewWrap').hidden = false;
      updatePreflight();
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      $('uploadNotice').textContent = '无法解码该图片，请更换有效的 PNG / JPG / WebP 文件。';
      $('uploadNotice').hidden = false;
    };
    img.src = url;
  }

  function updatePreflight() {
    const box = $('preflightBox');
    const submitBtn = $('btnSubmitSr');
    const w = state.selectedWidth;
    const h = state.selectedHeight;
    if (!w || !h) {
      box.dataset.status = 'idle';
      $('preflightDims').textContent = '-- × -- px';
      $('preflightMp').textContent = '-- MP';
      $('preflightMsg').textContent = '请选择本地图片进行 40 MP 实时预检。';
      submitBtn.disabled = true;
      document.querySelectorAll('#scaleBtns .scale-btn').forEach((b) => { b.disabled = false; });
      return;
    }
    document.querySelectorAll('#scaleBtns .scale-btn').forEach((b) => {
      const sc = Number(b.dataset.scale);
      b.disabled = (w * h * sc * sc) > MAX_OUTPUT_PIXELS;
    });
    const outW = w * state.selectedScale;
    const outH = h * state.selectedScale;
    const pixels = outW * outH;
    const mp = pixels / 1_000_000;
    $('preflightDims').textContent = `${outW} × ${outH} px`;
    $('preflightMp').textContent = `${mp.toFixed(2)} MP`;
    if (pixels > MAX_OUTPUT_PIXELS) {
      box.dataset.status = 'error';
      $('preflightMsg').textContent = `预计输出 ${mp.toFixed(2)} MP 超过 40.0 MP 硬门槛，请调低倍率或更换图片。`;
      submitBtn.disabled = true;
    } else {
      box.dataset.status = 'ok';
      $('preflightMsg').textContent = '预检通过，提交后将按 :5056 租约冷启 5090 执行超分。';
      submitBtn.disabled = false;
    }
  }

  async function submitNewTask() {
    const errEl = $('submitError');
    errEl.hidden = true;
    const btn = $('btnSubmitSr');
    btn.disabled = true;
    btn.textContent = '正在提交…';
    try {
      let sourceArtifactId = state.selectedArtifactId;
      if (!sourceArtifactId) {
        if (!state.selectedFile) throw new Error('请先选择源图。');
        const uploaded = await studioUploadImage(state.selectedFile);
        sourceArtifactId = uploaded.artifact_id;
        state.selectedArtifactId = sourceArtifactId;
      }
      const payload = {
        source_artifact_id: sourceArtifactId,
        scale: state.selectedScale,
        creativity: state.selectedCreativity,
      };
      const title = $('titleInput').value.trim();
      if (title) payload.title = title;
      const seedRaw = $('seedInput').value.trim();
      if (seedRaw !== '') payload.seed = Number(seedRaw);

      const resp = await studioRequest('/api/sr/tasks', { method: 'POST', body: payload });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || `提交失败 (HTTP ${resp.status})`);
      navigateTo(`/sr/tasks/${encodeURIComponent(data.task_id)}`);
    } catch (err) {
      errEl.textContent = err.message || '提交失败';
      errEl.hidden = false;
      updatePreflight();
    } finally {
      btn.textContent = '开始超分修复';
    }
  }

  // Page 3: Detail & Split Curtain
  function syncNormalizedBox() {
    const stage = $('curtainStage');
    const stageW = stage.clientWidth || 1;
    const stageH = stage.clientHeight || 1;
    const afterImg = $('imgAfter');
    const beforeImg = $('imgBefore');
    const natW = afterImg.naturalWidth || beforeImg.naturalWidth || stageW;
    const natH = afterImg.naturalHeight || beforeImg.naturalHeight || stageH;
    const fitScale = Math.min(stageW / natW, stageH / natH);
    const boxW = Math.max(1, Math.round(natW * fitScale));
    const boxH = Math.max(1, Math.round(natH * fitScale));
    state.boxW = boxW;
    state.boxH = boxH;
    afterImg.style.width = `${boxW}px`;
    afterImg.style.height = `${boxH}px`;
    beforeImg.style.width = `${boxW}px`;
    beforeImg.style.height = `${boxH}px`;
    const clip = $('beforeClip');
    clip.style.width = `${boxW}px`;
    clip.style.height = `${boxH}px`;
  }

  function updateCurtainTransform() {
    const stage = $('curtainStage');
    const stageW = stage.clientWidth || 1;
    if (!state.boxW || !state.boxH) syncNormalizedBox();
    const boxW = state.boxW || stageW;
    $('canvasTransform').style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    $('zoomLabel').textContent = `${Math.round(state.zoom * 100)}%`;
    const pct = state.holdingBefore ? 100 : state.splitPct;
    const p = pct / 100;
    $('beforeClip').style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    const dividerX = stageW / 2 + state.panX + state.zoom * ((p - 0.5) * boxW);
    $('curtainDivider').style.left = `${dividerX}px`;
    $('curtainDivider').setAttribute('aria-valuenow', String(Math.round(pct)));
  }

  async function loadTaskDetail(taskId) {
    clearTimeout(state.pollTimer);
    $('detailProgressView').hidden = false;
    $('detailErrorView').hidden = true;
    $('curtainStage').hidden = true;
    $('btnLightbox').disabled = true;
    $('btnDownloadAfter').disabled = true;
    $('btnDownloadBefore').disabled = true;
    $('btnRerunSame').disabled = true;
    $('btnDeleteTask').disabled = true;
    const delLabel = $('btnDeleteTask').querySelector('.btn-label');
    if (delLabel) delLabel.textContent = '删除任务';

    try {
      const resp = await studioRequest(`/api/sr/tasks/${encodeURIComponent(taskId)}`);
      if (!resp.ok) throw new Error(resp.status === 404 ? '任务不存在或已被隐藏' : `加载失败 (HTTP ${resp.status})`);
      const task = await resp.json();
      state.activeTask = task;
      renderHeader();

      $('detailTitle').textContent = task.title || task.task_id;
      const badge = $('detailStatusBadge');
      badge.textContent = statusLabel(task.status);
      badge.className = `status-badge ${task.status || ''}`;

      const idx = state.tasks.findIndex((x) => x.task_id === task.task_id);
      $('btnPrevTask').disabled = idx <= 0;
      $('btnNextTask').disabled = idx < 0 || idx >= state.tasks.length - 1;

      $('inspSpecLine').textContent = formatSpec(task);
      $('inspSourceLine').textContent = task.source_media
        ? `源图：${task.source_media.width || '?'}×${task.source_media.height || '?'} px · ${formatBytes(task.source_media.size_bytes)}`
        : '源图元数据不可用';
      $('inspScale').textContent = `${task.scale || '--'}x`;
      $('inspCreativity').textContent = String(task.creativity ?? '--');
      $('inspDuration').textContent = task.duration_seconds ? `${Number(task.duration_seconds).toFixed(1)} s` : '--';
      $('inspProject').textContent = task.project_id || 'default';
      $('techTaskId').textContent = task.task_id;
      $('techModel').textContent = task.model || 'kandinsky-imagesr-2.0';
      $('techSeed').textContent = String(task.seed ?? '--');
      $('techSourceId').textContent = task.source_artifact_id || '--';
      $('techSha').textContent = task.outputSha256 || task.media?.sha256 || '--';

      $('btnDeleteTask').disabled = task.status === 'running';
      $('btnDeleteTask').title = task.status === 'running' ? '任务正在 5090 执行中，完成或失败后才能删除' : '删除该任务';

      if (task.source_media) {
        $('btnRerunSame').disabled = false;
        $('btnDownloadBefore').disabled = false;
      }

      if (task.status === 'queued' || task.status === 'running') {
        $('detailProgressView').hidden = false;
        $('progressTitle').textContent = task.status === 'queued' ? '5090 排队等待中…' : '5090 正在执行超分修复…';
        $('progressPhase').textContent = task.phase || task.status;
        $('progressFill').style.width = task.status === 'queued' ? '25%' : '72%';
        state.pollTimer = setTimeout(() => loadTaskDetail(taskId), 2500);
        return;
      }

      if (task.status === 'failed' || task.status === 'canceled') {
        $('detailProgressView').hidden = true;
        $('detailErrorView').hidden = false;
        $('detailErrorText').textContent = task.error || '任务执行失败';
        return;
      }

      // Completed: load both images via controlled binary channel
      const afterPath = task.output_content_path;
      const beforePath = task.source_media?.content_path || null;
      if (!afterPath) throw new Error('超分产物路径缺失');

      const [afterData, beforeData] = await Promise.all([
        studioBinaryFetch(afterPath),
        beforePath ? studioBinaryFetch(beforePath) : Promise.resolve(null),
      ]);
      state.afterBytes = afterData.bytes;
      state.afterMime = afterData.mime;
      state.beforeBytes = beforeData ? beforeData.bytes : null;
      state.beforeMime = beforeData ? beforeData.mime : '';

      const afterUrl = URL.createObjectURL(new Blob([afterData.bytes], { type: afterData.mime }));
      state.blobUrls.set(`detail-after-${task.task_id}`, afterUrl);
      $('imgAfter').onload = () => { syncNormalizedBox(); updateCurtainTransform(); notifyResize(); };
      $('imgAfter').src = afterUrl;

      if (beforeData) {
        const beforeUrl = URL.createObjectURL(new Blob([beforeData.bytes], { type: beforeData.mime }));
        state.blobUrls.set(`detail-before-${task.task_id}`, beforeUrl);
        $('imgBefore').onload = () => { syncNormalizedBox(); updateCurtainTransform(); };
        $('imgBefore').src = beforeUrl;
        $('beforeClip').hidden = false;
        $('curtainDivider').hidden = false;
      } else {
        $('beforeClip').hidden = true;
        $('curtainDivider').hidden = true;
      }

      state.splitPct = 50;
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      state.boxW = 0;
      state.boxH = 0;
      $('detailProgressView').hidden = true;
      $('curtainStage').hidden = false;
      syncNormalizedBox();
      updateCurtainTransform();
      $('btnLightbox').disabled = false;
      $('btnDownloadAfter').disabled = false;
      notifyResize();
    } catch (err) {
      $('detailProgressView').hidden = true;
      $('detailErrorView').hidden = false;
      $('detailErrorText').textContent = err.message || '加载失败';
    }
  }

  function openHostLightbox(index = 0) {
    if (!state.afterBytes || !state.activeTask) return;
    const hasBefore = Boolean(state.beforeBytes);
    const useBefore = hasBefore && Number(index) === 1;
    const srcBytes = useBefore ? state.beforeBytes : state.afterBytes;
    const srcMime = (useBefore ? state.beforeMime : state.afterMime) || 'image/png';
    const baseTitle = state.activeTask.title || state.activeTask.task_id;
    const label = useBefore ? `${baseTitle} · Before 原图` : `${baseTitle} · After 超分图`;
    const copy = srcBytes.slice(0);
    if (isEmbedded) {
      const payload = {
        type: 'media-preview',
        id: ++nextReqId,
        bytes: copy,
        mime: srcMime,
        title: label,
      };
      if (hasBefore) {
        const safeId = `sr_${String(state.activeTask.task_id || 'task').replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 56)}`;
        payload.gallery = { id: safeId, index: useBefore ? 1 : 0, count: 2 };
      }
      postToHost(payload, [copy]);
    } else {
      const url = URL.createObjectURL(new Blob([copy], { type: srcMime }));
      window.open(url, '_blank', 'noopener');
    }
  }

  function downloadBytes(bytes, mime, filename) {
    if (!bytes) return;
    const url = URL.createObjectURL(new Blob([bytes], { type: mime || 'image/png' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Event bindings
  $('btnGoNew').onclick = () => navigateTo('/sr/new');
  $('btnEmptyNew').onclick = () => navigateTo('/sr/new');
  $('btnRefresh').onclick = () => { loadStatus(); loadTasks(false); };
  $('btnLoadMore').onclick = () => loadTasks(true);
  $('searchInput').oninput = () => {
    clearTimeout($('searchInput')._t);
    $('searchInput')._t = setTimeout(() => { state.q = $('searchInput').value.trim(); loadTasks(false); }, 250);
  };
  $('scaleFilter').onchange = () => { state.scaleFilter = $('scaleFilter').value; loadTasks(false); };
  $('projectFilter').onchange = () => { state.projectFilter = $('projectFilter').value; loadTasks(false); };
  $('btnViewGallery').onclick = () => {
    state.viewMode = 'gallery';
    $('btnViewGallery').classList.add('active');
    $('btnViewTable').classList.remove('active');
    renderTaskList();
  };
  $('btnViewTable').onclick = () => {
    state.viewMode = 'table';
    $('btnViewTable').classList.add('active');
    $('btnViewGallery').classList.remove('active');
    renderTaskList();
  };
  $('statusChips').addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    document.querySelectorAll('#statusChips .chip').forEach((c) => c.classList.remove('active'));
    btn.classList.add('active');
    state.statusFilter = btn.dataset.status || '';
    loadTasks(false);
  });

  // Upload events
  const dz = $('dropZone');
  dz.onclick = (e) => { if (!e.target.closest('button')) $('fileInput').click(); };
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('dragover'); };
  dz.ondragleave = () => dz.classList.remove('dragover');
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer?.files?.[0]) handleLocalFile(e.dataTransfer.files[0]);
  };
  $('fileInput').onchange = () => { if ($('fileInput').files?.[0]) handleLocalFile($('fileInput').files[0]); };
  $('btnChangeFile').onclick = () => $('fileInput').click();
  $('btnClearFile').onclick = () => {
    state.selectedFile = null;
    state.selectedArtifactId = null;
    state.selectedWidth = 0;
    state.selectedHeight = 0;
    $('fileInput').value = '';
    $('previewWrap').hidden = true;
    $('dropPlaceholder').hidden = false;
    updatePreflight();
  };

  $('scaleBtns').addEventListener('click', (e) => {
    const btn = e.target.closest('.scale-btn');
    if (!btn || btn.disabled) return;
    document.querySelectorAll('#scaleBtns .scale-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.selectedScale = Number(btn.dataset.scale);
    updatePreflight();
  });
  $('creativityRange').oninput = () => {
    state.selectedCreativity = Number($('creativityRange').value);
    $('creativityVal').textContent = String(state.selectedCreativity);
    document.querySelectorAll('.preset-btn').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.creativity) === state.selectedCreativity);
    });
  };
  document.querySelectorAll('.preset-btn').forEach((b) => {
    b.onclick = () => {
      state.selectedCreativity = Number(b.dataset.creativity);
      $('creativityRange').value = String(state.selectedCreativity);
      $('creativityVal').textContent = String(state.selectedCreativity);
      document.querySelectorAll('.preset-btn').forEach((x) => x.classList.toggle('active', x === b));
    };
  });
  $('btnSubmitSr').onclick = submitNewTask;

  // Detail controls
  $('btnZoomFit').onclick = () => { state.zoom = 1; state.panX = 0; state.panY = 0; updateCurtainTransform(); };
  $('btnZoom100').onclick = () => { state.zoom = 1; updateCurtainTransform(); };
  $('btnZoom200').onclick = () => { state.zoom = 2; updateCurtainTransform(); };
  $('btnZoomIn').onclick = () => { state.zoom = Math.min(4, +(state.zoom + 0.25).toFixed(2)); updateCurtainTransform(); };
  $('btnZoomOut').onclick = () => { state.zoom = Math.max(0.5, +(state.zoom - 0.25).toFixed(2)); updateCurtainTransform(); };
  $('btnSplitCenter').onclick = () => { state.splitPct = 50; updateCurtainTransform(); };
  $('btnHoldBefore').onmousedown = () => { state.holdingBefore = true; updateCurtainTransform(); };
  window.addEventListener('mouseup', () => { if (state.holdingBefore) { state.holdingBefore = false; updateCurtainTransform(); } });
  $('btnLightbox').onclick = () => openHostLightbox(0);
  $('btnDownloadAfter').onclick = () => {
    if (!state.activeTask) return;
    downloadBytes(state.afterBytes, state.afterMime, `${state.activeTask.task_id}-sr-${state.activeTask.scale || 2}x.png`);
  };
  $('btnDownloadBefore').onclick = () => {
    if (!state.activeTask) return;
    downloadBytes(state.beforeBytes, state.beforeMime, `${state.activeTask.task_id}-before.png`);
  };
  $('btnToggleInspector').onclick = () => {
    state.inspectorCollapsed = !state.inspectorCollapsed;
    $('detailWorkspace').classList.toggle('inspector-collapsed', state.inspectorCollapsed);
    $('btnToggleInspector').textContent = state.inspectorCollapsed ? '展开信息栏' : '收起信息栏';
    requestAnimationFrame(() => { syncNormalizedBox(); updateCurtainTransform(); });
  };
  $('btnPrevTask').onclick = () => {
    const idx = state.tasks.findIndex((x) => x.task_id === state.activeTask?.task_id);
    if (idx > 0) navigateTo(`/sr/tasks/${encodeURIComponent(state.tasks[idx - 1].task_id)}`);
  };
  $('btnNextTask').onclick = () => {
    const idx = state.tasks.findIndex((x) => x.task_id === state.activeTask?.task_id);
    if (idx >= 0 && idx < state.tasks.length - 1) navigateTo(`/sr/tasks/${encodeURIComponent(state.tasks[idx + 1].task_id)}`);
  };
  $('btnDeleteTask').onclick = () => deleteTask(state.activeTask, $('btnDeleteTask'));
  $('srDeleteDialog').addEventListener('click', (e) => {
    const b = e.target.closest('[data-close]');
    if (b) $('srDeleteDialog').close(b.dataset.close);
  });
  $('btnCleanup').onclick = () => openCleanupDialog();
  $('chkCleanFailed').onchange = () => syncCleanupDialogState();
  $('srCleanupDialog').addEventListener('click', (e) => {
    const b = e.target.closest('[data-close]');
    if (b) $('srCleanupDialog').close(b.dataset.close);
  });

  $('btnRerunSame').onclick = () => {
    const t = state.activeTask;
    if (!t || !t.source_media) return;
    state.selectedFile = null;
    state.selectedArtifactId = t.source_artifact_id;
    state.selectedWidth = t.source_media.width || 0;
    state.selectedHeight = t.source_media.height || 0;
    $('titleInput').value = t.title || '';
    $('sourceMetaText').textContent = `复用源图 ${t.source_artifact_id} · ${state.selectedWidth}×${state.selectedHeight} px`;
    if (state.beforeBytes) {
      const url = URL.createObjectURL(new Blob([state.beforeBytes], { type: state.beforeMime || 'image/png' }));
      $('sourcePreviewImg').src = url;
    }
    $('dropPlaceholder').hidden = true;
    $('previewWrap').hidden = false;
    navigateTo('/sr/new');
  };

  // Dragging curtain divider & panning canvas
  let draggingDivider = false;
  let panning = false;
  let panStartX = 0;
  let panStartY = 0;
  $('curtainDivider').onpointerdown = (e) => {
    e.stopPropagation();
    draggingDivider = true;
    $('curtainDivider').setPointerCapture(e.pointerId);
  };
  $('curtainStage').onpointerdown = (e) => {
    if (e.target.closest('#curtainDivider')) return;
    panning = true;
    panStartX = e.clientX - state.panX;
    panStartY = e.clientY - state.panY;
  };
  window.addEventListener('pointermove', (e) => {
    if (draggingDivider) {
      const rect = $('curtainStage').getBoundingClientRect();
      const boxW = state.boxW || rect.width || 1;
      const p = 0.5 + ((e.clientX - rect.left) - rect.width / 2 - state.panX) / (state.zoom * boxW);
      state.splitPct = Math.max(0, Math.min(100, p * 100));
      updateCurtainTransform();
    } else if (panning) {
      state.panX = e.clientX - panStartX;
      state.panY = e.clientY - panStartY;
      updateCurtainTransform();
    }
  });
  window.addEventListener('resize', () => {
    if (state.page === 'detail' && !$('curtainStage').hidden) {
      syncNormalizedBox();
      updateCurtainTransform();
    }
  });
  window.addEventListener('pointerup', () => { draggingDivider = false; panning = false; });
  $('curtainStage').addEventListener('wheel', (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.15 : -0.15;
    state.zoom = Math.max(0.5, Math.min(4, +(state.zoom + delta).toFixed(2)));
    updateCurtainTransform();
  }, { passive: false });

  window.addEventListener('keydown', (e) => {
    if (state.page !== 'detail' || $('curtainStage').hidden || $('srDeleteDialog').open || $('srCleanupDialog').open) return;
    if (e.code === 'Space' && !e.repeat) {
      e.preventDefault();
      state.holdingBefore = true;
      updateCurtainTransform();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      state.splitPct = Math.max(0, state.splitPct - (e.shiftKey ? 10 : 2));
      updateCurtainTransform();
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      state.splitPct = Math.min(100, state.splitPct + (e.shiftKey ? 10 : 2));
      updateCurtainTransform();
    }
  });
  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space' && state.holdingBefore) {
      state.holdingBefore = false;
      updateCurtainTransform();
    }
  });

  // Host Studio message bridge
  window.addEventListener('message', (e) => {
    if (!isEmbedded || e.source !== window.parent || (hostOrigin !== '*' && e.origin !== hostOrigin) || e.data?.channel !== 'vf-studio') return;
    const d = e.data;
    if (d.type === 'theme') { applyTheme(d.theme); return; }
    if (d.type === 'media-navigate' && Number.isInteger(d.index)) {
      openHostLightbox(d.index);
      return;
    }
    if (d.type === 'contentPreferences') {
      const next = Boolean(d.includeNsfw);
      if (next !== state.includeNsfw) {
        state.includeNsfw = next;
        revokeAllBlobs();
        if (state.page === 'list') loadTasks(false);
        else if (state.page === 'detail' && state.activeTask) loadTaskDetail(state.activeTask.task_id);
      }
      return;
    }
    if (d.type === 'route' && typeof d.path === 'string') {
      applyRoute(d.path);
      return;
    }
    if (d.type === 'response' && pendingReqs.has(d.id)) {
      const item = pendingReqs.get(d.id);
      pendingReqs.delete(d.id);
      clearTimeout(item.timer);
      item.resolve(new Response(d.body, {
        status: d.status,
        headers: { 'Content-Type': d.contentType || 'application/json' },
      }));
    }
  });

  window.addEventListener('popstate', () => {
    if (!isEmbedded) applyRoute(location.pathname);
  });

  if (isEmbedded) {
    postToHost({ type: 'ready' });
  }
  applyRoute(location.pathname);
})();
