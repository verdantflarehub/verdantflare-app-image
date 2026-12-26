const srPicker = (() => {
  const $ = (id) => document.getElementById(id);
  const preferences = new Map();
  const complete = new Set(),
    works = [],
    uploads = [];
  const status = $('sourceStatus');
  let selected = null,
    requestVersion = 0,
    scanning = false;
  async function request(body) {
    const res = await apiCall('POST', '/api/v1/sources', body);
    if (!res.ok) throw Error('图片暂不可用，请重新选择或重试');
    return res.data;
  }
  const thumbCache = new Map(),
    queue = [];
  let inflight = 0;
  function pump() {
    while (queue.length && inflight < 5) {
      const { img, id } = queue.shift();
      if (!img.isConnected || picker.hidden) continue;
      if (thumbCache.has(id)) {
        img.src = thumbCache.get(id);
        continue;
      }
      inflight++;
      request({ action: 'thumb', id })
        .then(({ url }) => {
          if (!url) throw Error();
          if (thumbCache.size >= 150) thumbCache.delete(thumbCache.keys().next().value);
          thumbCache.set(id, url);
          if (img.isConnected) img.src = url;
        })
        .catch(() => {
          img.alt = '预览不可用';
        })
        .finally(() => {
          inflight--;
          pump();
        });
    }
  }
  async function loadIndex(name) {
    const ticket = ++requestVersion,
      dest = name === 'works' ? works : uploads,
      prior = new Map(dest.map((x) => [x.id, x]));
    let offset = 0;
    const full =
      picker.classList.contains('wide') ||
      val('workSearch') ||
      index('sortLib') ||
      $('stars').ariaPressed === 'true' ||
      !$('filters').hidden;
    const seen = new Set();
    scanning = true;
    try {
      if (!preferences.size) {
        const { preferences: saved } = await request({ action: 'preferences' });
        if (ticket !== requestVersion) return;
        for (const [id, item] of Object.entries(saved || {})) preferences.set(id, item);
      }
      let more = false;
      do {
        const data = await request({ action: name, offset });
        if (ticket !== requestVersion || picker.hidden) return;
        const pos = anchor();
        if (!offset) dest.length = 0;
        for (const item of data.items) {
          if (seen.has(item.id)) continue;
          seen.add(item.id);
          const old = preferences.get(item.id) || prior.get(item.id);
          dest.push({ ...item, star: !!old?.star, used: old?.used || 0 });
        }
        if (name === 'works') {
          const models = new Set([...$('modelLib').options].map((o) => o.value));
          for (const item of data.items)
            if (item.model && !models.has(item.model)) {
              models.add(item.model);
              $('modelLib').add(new Option(item.model, item.model));
            }
        }
        more = data.more && data.next > offset;
        if (!more || (!full && name === 'works')) break;
        offset = data.next;
        if (offset === 60 || offset % 300 === 0) queryLibrary(pos);
      } while (true);
      if (ticket === requestVersion) {
        if (!more) complete.add(name);
        scanning = false;
        queryLibrary(anchor());
        if (
          more &&
          !full &&
          (picker.classList.contains('wide') ||
            val('workSearch') ||
            index('sortLib') ||
            $('stars').ariaPressed === 'true' ||
            !$('filters').hidden)
        )
          ensureIndex();
      }
    } catch {
      if (ticket !== requestVersion) return;
      scanning = false;
      queryLibrary(anchor());
      $('libraryHint').textContent = '加载未完成，点击重试';
      $('libraryHint').onclick = () => loadIndex(library);
    }
  }
  const picker = $('picker'),
    tiles = $('tiles'),
    source = $('dropStage'),
    grid = $('gridCanvas');
  let library = 'uploads',
    pending = 0,
    loading = false,
    rows = [],
    layout = [],
    activePreview,
    cols = 4,
    remembered = {};
  const dayKey = (d) =>
    [d.getFullYear(), String(d.getMonth() + 1).padStart(2, '0'), String(d.getDate()).padStart(2, '0')].join(
      '-',
    );
  function ago(n) {
    const d = new Date();
    d.setDate(d.getDate() - n);
    return dayKey(d);
  }
  const controls = [
    'workSearch',
    'period',
    'fromDate',
    'toDate',
    'modelLib',
    'shapeLib',
    'pixels',
    'sortLib',
  ];
  const val = (id) => $(id).value,
    index = (id) => $(id).selectedIndex;
  function anchor() {
    const line = layout.find((r) => r.y + r.h > tiles.scrollTop);
    return line ? { at: line.at, offset: tiles.scrollTop - line.y, header: !!line.label } : null;
  }
  function saveView() {
    remembered[library] = {
      anchor: anchor(),
      values: controls.map(val),
      favorites: $('stars').ariaPressed === 'true',
      filters: !$('filters').hidden,
    };
  }
  function closePicker(focus = false) {
    if (!picker.hidden) saveView();
    requestVersion++;
    scanning = false;
    queue.length = 0;
    picker.hidden = true;
    source.setAttribute('aria-expanded', 'false');
    if (focus) source.focus();
  }
  function openPicker() {
    if (!picker.hidden) {
      closePicker(true);
      return;
    }
    picker.hidden = false;
    source.setAttribute('aria-expanded', 'true');
    showLibrary(library, true);
    $(library).focus();
  }
  function setFilters(open) {
    $('filters').hidden = !open;
    $('filtersBtn').setAttribute('aria-expanded', String(open));
  }
  function setStars(on) {
    $('stars').ariaPressed = String(on);
    $('stars').textContent = on ? '★ 收藏' : '☆ 收藏';
  }
  function showLibrary(name, opening = false) {
    if (!opening) saveView();
    const interrupted = scanning;
    requestVersion++;
    scanning = false;
    library = name;
    const state = remembered[name],
      isWork = name === 'works';
    for (const id of ['uploads', 'works']) $(id).ariaPressed = String(name === id);
    controls.forEach((id, i) => {
      const el = $(id);
      if (state) el.value = state.values[i];
      else if (el.options) el.selectedIndex = 0;
      else el.value = '';
    });
    $('modelLib').hidden = !isWork;
    $('workSearch').placeholder = isWork ? '搜索作品、文件名或提示词' : '搜索上传文件名';
    setStars(!!state?.favorites);
    setFilters(!!state?.filters);
    queryLibrary(state?.anchor);
    if (interrupted || !complete.has(name)) loadIndex(name);
  }
  let pages = new Map(),
    groups = [];
  function readPage(i) {
    const key = Math.floor(i / 60);
    if (!pages.has(key)) pages.set(key, rows.slice(key * 60, key * 60 + 60));
    return pages.get(key)[i % 60];
  }
  function ensureIndex() {
    if (!complete.has(library) && !scanning) loadIndex(library);
  }
  function queryLibrary(restore = null) {
    const custom = index('period') === 4;
    $('fromDate').hidden = $('toDate').hidden = !custom;
    const start = custom ? val('fromDate') : ['', ago(0), ago(6), ago(29)][index('period')],
      end = custom ? val('toDate') : '';
    $('libraryHint').onclick = null;
    const q = val('workSearch').trim().toLowerCase(),
      fav = $('stars').ariaPressed === 'true';
    rows = (library === 'works' ? works : uploads).filter((x) => {
      const long = Math.max(x.width, x.height);
      return (
        (!fav || x.star) &&
        (!start || x.date >= start) &&
        (!end || x.date <= end) &&
        (!q || [x.name, x.filename, x.prompt].join(' ').toLowerCase().includes(q)) &&
        (!index('modelLib') || x.model === val('modelLib')) &&
        (!index('shapeLib') ||
          index('shapeLib') === (x.width === x.height ? 3 : x.width > x.height ? 1 : 2)) &&
        (!index('pixels') || index('pixels') === (long < 1024 ? 1 : long < 2048 ? 2 : 3))
      );
    });
    const recent = index('sortLib') === 2,
      old = index('sortLib') === 1;
    rows.sort((a, b) => (recent && b.used - a.used) || (old ? 1 : -1) * a.date.localeCompare(b.date));
    const active =
      q || fav || controls.slice(1, -1).some((id) => ($(id).options ? index(id) > 0 : custom && val(id)));
    $('resetLib').hidden = !active;
    $('filtersBtn').textContent = controls.slice(1, -1).some((id) => index(id) > 0) ? '筛选 •' : '筛选';
    $('libraryHint').textContent =
      (library === 'works' ? 'Image MCP' : '最近上传') +
      ' · ' +
      rows.length.toLocaleString() +
      ' 张' +
      (scanning ? ' · 加载中…' : !complete.has(library) && library === 'works' ? ' · 展开查看全部' : '');
    groups = [];
    pages.clear();
    rows.forEach((x, i) => {
      const month = x.date.slice(0, 7),
        label = recent && x.used ? '最近使用' : month.replace('-', ' 年 ') + ' 月';
      if (groups.at(-1)?.label !== label) groups.push({ label, at: i, count: 0 });
      groups.at(-1).count++;
    });
    if (library === 'uploads') {
      if (!groups.length) groups.push({ label: '上传文件', at: 0, count: 0 });
      groups[0].upload = true;
    }
    $('jump').replaceChildren(new Option('跳至月份', ''), ...groups.map((g, i) => new Option(g.label, i)));
    $('jump').hidden = groups.length < 2;
    relayout(restore);
  }
  function relayout(restore) {
    if (picker.hidden) return;
    const width = grid.clientWidth;
    cols = Math.max(
      2,
      Math.min(12, Math.floor((width + 10) / (picker.classList.contains('wide') ? 100 : 137))),
    );
    const h = Math.floor((width + 10) / cols) - 10;
    grid.style.setProperty('--cols', cols);
    layout = [];
    let y = 0;
    for (const g of groups) {
      g.y = y;
      layout.push({ at: g.at, label: g.label, count: g.count, y, h: 36 });
      y += 36;
      for (let i = g.upload ? -1 : 0; i < g.count; i += cols) {
        layout.push({ at: g.at + i, count: Math.min(cols, g.count - i), h, y });
        y += h + 10;
      }
    }
    grid.style.height = y + 'px';
    grid.replaceChildren();
    const line =
      restore &&
      layout.find((r) =>
        restore.header
          ? r.label && r.at === restore.at
          : !r.label && restore.at >= r.at && restore.at < r.at + r.count,
      );
    tiles.scrollTop = line ? line.y + restore.offset : 0;
    paint();
  }
  function tileFor(entry) {
    const wrap = document.createElement('div'),
      btn = document.createElement('button');
    wrap.className = 'libItem';
    btn.className = 'tile';
    wrap.append(btn);
    if (!entry) {
      btn.classList.add('upload');
      btn.innerHTML = source.querySelector('svg').outerHTML + '<strong>上传文件</strong>';
      btn.onclick = () => $('fileInput').click();
      return wrap;
    }
    const img = new Image(),
      caption = document.createElement('span');
    img.loading = 'lazy';
    img.decoding = 'async';
    img.alt = '';
    queue.push({ img, id: entry.id });
    caption.textContent = entry.name;
    btn.title = entry.name + ' · ' + entry.width + ' × ' + entry.height;
    btn.append(img, caption);
    btn.onclick = () => choose(entry);
    const star = document.createElement('button'),
      zoom = document.createElement('button');
    star.className = 'quick';
    zoom.className = 'quick zoom';
    function sync() {
      star.ariaPressed = String(!!entry.star);
      star.textContent = entry.star ? '★' : '☆';
      star.title = entry.star ? '取消收藏' : '收藏';
    }
    sync();
    star.onclick = async () => {
      star.disabled = true;
      try {
        const pref = await request({ action: 'star', id: entry.id, star: !entry.star });
        preferences.set(entry.id, pref);
        Object.assign(entry, pref);
        sync();
        if ($('stars').ariaPressed === 'true') queryLibrary(anchor());
      } catch {
        status.textContent = '收藏保存失败，请重试';
      } finally {
        star.disabled = false;
      }
    };
    zoom.title = '预览大图';
    zoom.innerHTML =
      '<svg width="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2"><circle cx="8" cy="8" r="6"/><path d="m13 13 5 5M5 8h6M8 5v6"/></svg>';
    zoom.onclick = async () => {
      activePreview = entry;
      try {
        const result = await request({ action: 'preview', id: entry.id });
        if (activePreview !== entry || picker.hidden || !wrap.isConnected) return;
        $('inspectImg').src = result.url;
      } catch {
        status.textContent = '图片无法预览，请重试';
        return;
      }
      $('inspectName').textContent = entry.name;
      $('inspectInfo').textContent = [
        entry.date,
        entry.width + ' × ' + entry.height,
        entry.model,
        entry.prompt,
      ]
        .filter(Boolean)
        .join(' · ');
      $('inspect').showModal();
    };
    wrap.append(star, zoom);
    return wrap;
  }
  function paint() {
    if (picker.hidden) return;
    const top = tiles.scrollTop,
      bottom = top + tiles.clientHeight;
    $('toTop').hidden = top < 120;
    if (!layout.length) {
      if (scanning) {
        grid.textContent = '正在读取作品…';
        return;
      }
      grid.innerHTML = '<div class="empty">没有匹配的图片，请调整筛选条件</div>';
      return;
    }
    const needed = new Set(),
      old = new Map([...grid.children].map((n) => [+n.dataset.y, n]));
    for (const r of layout) {
      if (r.y + r.h < top - 210) continue;
      if (r.y > bottom + 210) break;
      if (!r.label) for (let i = 0; i < r.count; i++) needed.add(Math.floor((r.at + i) / 60));
      if (old.delete(r.y)) continue;
      const line = document.createElement('div');
      line.dataset.y = r.y;
      line.style.top = r.y + 'px';
      line.style.height = r.h + 'px';
      if (r.label) {
        line.className = 'monthLine';
        line.textContent = r.label;
        const count = document.createElement('small');
        count.textContent = r.count + ' 张';
        line.append(count);
      } else {
        line.className = 'libRow';
        for (let i = 0; i < r.count; i++) line.append(tileFor(r.at + i < 0 ? null : readPage(r.at + i)));
      }
      grid.append(line);
    }
    old.forEach((n) => n.remove());
    pump();
    for (const page of pages.keys()) if (!needed.has(page)) pages.delete(page);
  }
  tiles.onscroll = paint;
  new ResizeObserver(() => {
    if (!picker.hidden) relayout(anchor());
  }).observe(tiles);
  $('expandLib').onclick = () => {
    const pos = anchor(),
      wide = picker.classList.toggle('wide');
    $('expandLib').setAttribute('aria-expanded', String(wide));
    $('expandLib').querySelector('span').textContent = wide ? '收起' : '展开';
    relayout(pos);
    if (wide) ensureIndex();
  };
  $('backGrid').onclick = () => $('inspect').close();
  $('useImage').onclick = () => {
    $('inspect').close();
    choose(activePreview);
  };
  $('jump').onchange = () => {
    if (val('jump')) tiles.scrollTop = groups[+val('jump')].y;
    $('jump').value = '';
  };
  $('toTop').onclick = () => (tiles.scrollTop = 0);
  $('stars').onclick = () => {
    setStars($('stars').ariaPressed !== 'true');
    queryLibrary();
    ensureIndex();
  };
  $('refreshSources').onclick = () => {
    complete.delete(library);
    thumbCache.clear();
    loadIndex(library);
  };
  $('filtersBtn').onclick = () => {
    setFilters($('filters').hidden);
    ensureIndex();
  };
  $('clearQuery').onclick = $('resetLib').onclick = () => {
    delete remembered[library];
    showLibrary(library, true);
  };
  for (const id of controls)
    $(id).oninput = () => {
      queryLibrary();
      ensureIndex();
    };
  $('uploads').onclick = () => showLibrary('uploads');
  $('works').onclick = () => showLibrary('works');
  $('closePicker').onclick = () => closePicker(true);
  source.onclick = $('replaceFileBtn').onclick = openPicker;
  document.addEventListener('pointerdown', (e) => {
    if (
      !picker.hidden &&
      !picker.contains(e.target) &&
      !source.contains(e.target) &&
      !$('replaceFileBtn').contains(e.target)
    )
      closePicker();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !picker.hidden && !$('inspect').open) closePicker(true);
  });

  let scale = 2;
  const scales = document.querySelectorAll('#srScaleBox [data-scale]');
  const strengths = document.querySelectorAll('#viewStudio [data-strength]');
  for (const btn of scales)
    btn.onclick = () => {
      scale = Number(btn.dataset.scale);
      sync();
    };
  for (const btn of strengths)
    btn.onclick = () => {
      $('srStrength').value = btn.dataset.strength;
      sync();
    };
  $('srStrength').oninput = sync;
  function sync() {
    for (const btn of scales) btn.ariaPressed = String(Number(btn.dataset.scale) === scale);
    for (const btn of strengths) btn.ariaPressed = String(btn.dataset.strength === $('srStrength').value);
    $('srDimensions').textContent = selected?.width
      ? '预计输出 ' + selected.width * scale + ' × ' + selected.height * scale + ' px'
      : '';
    const excess = selected && selected.width * selected.height * scale * scale > 40000000;
    if (excess) status.textContent = '输出超过 40 MP，请降低倍率';
    else if (status.textContent.startsWith('输出超过')) status.textContent = '';
    $('submitStudioBtn').disabled = loading || !selected || !!excess || !!pollTimer;
  }
  function display(entry, preview) {
    selected = entry;
    $('submitErrorBox').hidden = true;
    for (const id of ['sourceThumb', 'sourceName', 'replaceFileBtn', 'clearFileBtn']) $(id).hidden = !entry;
    $('sourceName').textContent = entry
      ? entry.name + (entry.width ? ' · ' + entry.width + ' × ' + entry.height : '')
      : '';
    if (entry) $('sourceThumb').src = entry.url;
    else $('sourceThumb').removeAttribute('src');
    if (preview) {
      activeStageTaskId = '';
      activeStageDetail = null;
      applyStageDisplay();
      $('stageEmptyBox').hidden = !!entry;
      $('stageEmptyBox').textContent = '选择原图，或将图片拖到这里';
      $('stageSingleImg').hidden = !entry;
      if (entry) $('stageSingleImg').src = entry.url;
      else $('stageSingleImg').removeAttribute('src');
    }
    sync();
  }
  async function upload(file, ticket) {
    if (
      !['image/jpeg', 'image/png', 'image/webp'].includes(file.type) ||
      !file.size ||
      file.size > 20 * 1024 * 1024
    )
      throw Error('请选择 20 MB 以内的 PNG、JPG 或 WebP 图片');
    let result = {};
    const step = 192 * 1024;
    for (let start = 0; start < file.size; start += step) {
      const data = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',')[1]);
        reader.onerror = () => reject(Error('读取失败'));
        reader.readAsDataURL(file.slice(start, start + step));
      });
      if (ticket !== pending) return;
      result = await request({
        action: 'upload',
        index: start / step,
        ...(start ? { id: result.id } : {}),
        name: file.name,
        size: file.size,
        data,
      });
      if (ticket !== pending) return;
      status.textContent = '上传中 ' + Math.min(100, Math.round((100 * (start + step)) / file.size)) + '%';
    }
    uploads.unshift(result);
    return result;
  }
  async function choose(entry, file) {
    const ticket = ++pending;
    closePicker(true);
    loading = true;
    sync();
    status.textContent = '正在读取原图…';
    try {
      if (file) entry = await upload(file, ticket);
      if (ticket !== pending) return;
      const result = await request({ action: 'preview', id: entry.id });
      if (ticket !== pending) return;
      if (!result.url) throw Error('图片无法预览，请重新选择');
      entry.used = Date.now();
      status.textContent = '';
      request({ action: 'used', id: entry.id })
        .then((pref) => preferences.set(entry.id, pref))
        .catch(() => {
          if (ticket === pending) status.textContent = '最近使用记录保存失败';
        });
      display({ ...entry, ...result }, true);
    } catch (err) {
      if (ticket === pending) status.textContent = err.message === 'INVALID_BODY'
        ? '图片请求格式异常，请重新选择原图'
        : err.message || '读取失败，请重试';
    } finally {
      if (ticket === pending) {
        loading = false;
        sync();
      }
    }
  }

  $('clearFileBtn').onclick = () => {
    pending++;
    loading = false;
    closePicker();
    status.textContent = '';
    display(null, true);
  };
  $('fileInput').onchange = (e) => {
    const file = e.target.files[0];
    e.target.value = '';
    if (file) choose(null, file);
  };
  for (const area of [source, document.querySelector('.stage-canvas-box'), picker]) {
    area.ondragover = (e) => {
      e.preventDefault();
      area.classList.add('dragover');
    };
    area.ondragleave = () => area.classList.remove('dragover');
    area.ondrop = (e) => {
      e.preventDefault();
      area.classList.remove('dragover');
      if (e.dataTransfer.files.length === 1) choose(null, e.dataTransfer.files[0]);
      else status.textContent = '一次请选择一张图片';
    };
  }
  display(null, true);
  return {
    close: () => closePicker(),
    sync,
    beginRestore() {
      loading = true;
      status.textContent = '';
      display(null, false);
      return ++pending;
    },
    isCurrent: ticket => ticket === pending,
    restoreFailed() {
      loading = false;
      status.textContent = '无法读取历史任务，请重试';
      sync();
    },
    selectOutput(id, url, projectId) {
      if (!projectId) return choose({ id, name: '超分结果' });
      pending++;
      loading = false;
      status.textContent = url ? '' : '成片暂不可用，请重试';
      display(url ? { id, url, projectId, name: '超分结果' } : null, true);
    },
    restore(t, url) {
      pending++;
      loading = false;
      const id = t.sourceArtifactId;
      scale = Number(t.scale || t.params?.scale || 2);
      $('srStrength').value = String(t.params?.creativity ?? 2);
      status.textContent = id && url ? '' : '历史原图暂不可用，请重新选择';
      display(id && url ? { id, url, name: '原图', projectId: t.projectId } : null, false);
    },
    payload() {
      sync();
      if ($('submitStudioBtn').disabled) return null;
      return {
        sourceArtifactId: selected.id,
        ...(selected.projectId ? { projectId: selected.projectId } : {}),
        params: { scale, creativity: Number($('srStrength').value) },
      };
    },
  };
})();
