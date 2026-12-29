// Application-local Wujie panel. All authority and task IDs come from the
// scoped Studio SDK. No URL, account, project or MCP tool is provided by a form.
async function readFixedImage(call, taskId, artifactId, index, sha256) {
  if (!/^vfa1_[a-f0-9]{8}-[a-f0-9]{4}-7[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(artifactId)) throw Error('INVALID_REFERENCE')
  const {url} = await call({action:'imageOriginal',taskId,artifactId,index,sha256})
  if (typeof url !== 'string' || !url.startsWith('blob:'+location.origin+'/')) throw Error('INVALID_REFERENCE')
  try {
    const response = await fetch(url,{mode:'same-origin',redirect:'error',cache:'no-store'})
    if (response.status !== 200) throw Error('REFERENCE_UNAVAILABLE')
    return await response.blob()
  } finally { URL.revokeObjectURL(url) }
}

function mountCreation(root, { call, blob, detail, preview, openVideo }) {
  const video = false
  function setupWriting(input, counter) {
    const hint = input.ownerDocument.createElement('small')
    hint.className = 'vf-writing-hint'
    hint.setAttribute('role', 'status')
    counter.parentElement.after(hint)
    input.classList.add('write-main')
    let saved = input.value, composing = false, rejected = false
    const count = () => Array.from(input.value).length
    const update = (limit = 5000) => {
      const size = count()
      const cap = Math.min(limit, 5000)
      if (!composing && size <= 5000 && saved !== input.value) {
        saved = input.value
        rejected = false
      }
      counter.textContent = size + '/5000'
      hint.textContent = rejected ? '本次输入超过 5000 字，已保留原文。' :
        size > cap ? '当前上限 ' + cap + ' 字，已超出 ' + (size - cap) + ' 字。' :
        cap < 5000 ? '当前模型最多提交 ' + cap + ' 字' : ''
      hint.classList.toggle('is-error', rejected || size > cap)
      return composing || size > cap
    }
    input.addEventListener('compositionstart', () => { composing = true })
    input.addEventListener('compositionend', () => {
      composing = false
      input.dispatchEvent(new Event('input', { bubbles: true }))
    })
    input.addEventListener('input', () => {
      if (composing) return
      rejected = count() > 5000
      if (rejected) input.value = saved
    }, true)
    update()
    return update
  }
  // Keep drag state inside the mounted application; no document listeners.
  function setupSplit(desk, form) {
    desk.classList.add('vf-desk')
    form.classList.add('vf-form')
    const grip = desk.ownerDocument.createElement('div')
    grip.className = 'vf-split'
    grip.tabIndex = 0
    grip.setAttribute('role','separator')
    grip.setAttribute('aria-label','调整设置和预览宽度')
    grip.setAttribute('aria-orientation','vertical')
    grip.setAttribute('aria-valuemin','360')
    grip.title = '左右拖动或用方向键调宽，双击等分，Home 恢复，Esc 撤销'
    form.after(grip)
    let drag
    let preferred = 462
    const width = () => form.offsetWidth
    function size(n) {
      const max = Math.max(360, desk.clientWidth - 481)
      const value = Math.min(max, Math.max(360, Math.round(n)))
      desk.style.setProperty('--vf-width', value + 'px')
      grip.setAttribute('aria-valuemax', max)
      grip.setAttribute('aria-valuenow', value)
      return value
    }
    const restore = () => size(preferred)
    const observer = new ResizeObserver(() => {
      // Wujie shares the host viewport; the navigation rail is outside this grid.
      desk.classList.toggle('vf-stacked', desk.offsetWidth < 841)
      if (desk.clientWidth) restore()
    })
    observer.observe(desk)
    grip.onfocus = restore
    grip.onpointerdown=e=>{
      if(e.button!==0||drag)return;
      e.preventDefault();
      grip.focus({preventScroll:true});
      grip.setPointerCapture(e.pointerId);
      drag={id:e.pointerId,x:e.clientX,start:width()};
    };
    grip.onpointermove=e=>{
      if(drag?.id!==e.pointerId)return;
      if(Math.abs(e.clientX-drag.x)<4&&!drag.moved)return;
      drag.moved=true;
      desk.classList.add('vf-drag');
      size(drag.start+e.clientX-drag.x);
    };
    function finish(commit){
      if(!drag)return;
      if(commit&&drag.moved)preferred=width();
      const id=drag.id;
      drag=null;
      desk.classList.remove('vf-drag');
      if(grip.hasPointerCapture(id))grip.releasePointerCapture(id);
      restore();
    }
    grip.onpointerup=e=>{if(drag?.id===e.pointerId)finish(true)};
    grip.onlostpointercapture=grip.onpointercancel=()=>finish(false);
    grip.ondblclick=()=>{preferred=size((desk.clientWidth-1)/2)};
    grip.onkeydown=e=>{
      if(e.key==='Escape'&&drag){e.preventDefault();finish(false);return}
      const keys={ArrowLeft:width()-16,ArrowRight:width()+16,Home:462,Enter:(desk.clientWidth-1)/2};
      if(drag||!Object.hasOwn(keys,e.key))return;
      e.preventDefault();
      preferred=size(keys[e.key]);
    };
  }

  // Native popover: light dismissal, Escape, and no clipping by the scrolling form.
  function bindModels(trigger, popup, search, render) {
    popup.setAttribute('popover', 'auto')
    trigger.setAttribute('aria-expanded', 'false')
    const close = () => { if (popup.matches(':popover-open')) popup.hidePopover() }
    const start = () => {
      const rect = trigger.getBoundingClientRect()
      const viewport = trigger.ownerDocument.documentElement.clientHeight
      const above = rect.top > viewport - rect.bottom && viewport - rect.bottom < 295
      popup.style.left = rect.left + 'px'
      popup.style.width = rect.width + 'px'
      popup.style.top = above ? 'auto' : rect.bottom + 5 + 'px'
      popup.style.bottom = above ? viewport - rect.top + 5 + 'px' : 'auto'
      popup.style.maxHeight = Math.max(115, (above ? rect.top : viewport - rect.bottom) - 16) + 'px'
    }
    trigger.onclick = () => {
      if (popup.matches(':popover-open')) return close()
      search.value = ''
      render()
      popup.showPopover()
      start()
      search.focus({preventScroll:true})
    }
    popup.ontoggle = () => trigger.setAttribute('aria-expanded', String(popup.matches(':popover-open')))
    search.oninput = render
    search.onkeydown = e => {
      if (e.key === 'Enter' || e.key === 'ArrowDown') {
        e.preventDefault()
        popup.querySelector('button')?.focus()
      }
    }
    trigger.closest('.writing-stack').addEventListener('scroll', close)
    return close
  }
  const noun = video ? '视频' : '图片'
  const $ = selector => root.querySelector(selector)
  const node = (tag, text = '', cls = '') => {
    const el = root.ownerDocument.createElement(tag)
    el.className = cls
    el.textContent = text
    return el
  }
  const btn = (label, run, selected) => {
    const b = node('button', label)
    b.type = 'button'
    if (selected !== undefined) b.setAttribute('aria-pressed', String(selected))
    b.onclick = run
    return b
  }
  const title = (i, label, extra = '') =>
    '<div class="cr-label"><small>0' + i + '</small><b>' + label + '</b><span>' + extra + '</span></div>'
  root.classList.add('cr-studio')
  root.innerHTML = `
   <form class="cr-form">
     <div class="cr-fields writing-stack">
       <div class="cr-mode"></div>
       ` + title(1,'服务商','<button type="button" class="cr-search" hidden>更多 〉</button>') + `<div class="vf-cards cr-providers"></div>
       ` + title(2,'模型') + `
       <button type="button" class="vf-choice" aria-label="选择模型和渠道" disabled>正在读取…</button>
       <div class="vf-menu" popover>
         <input type="search" aria-label="搜索模型" placeholder="搜索服务商、模型或渠道">
         <div class="cr-models"></div>
       </div>
       ` + title(3,'提示词 <em>*</em>') + `
       <textarea aria-label="提示" required></textarea>
       <div class="vf-count"><output>0/5000</output><button type="button" aria-label="清空提示词">×</button></div>
       <div class="cr-reference"></div><div class="cr-options"></div>
       <div class="cr-alert" role="status"></div>
     </div>

     <footer><span role="status"></span>
        <div class="cr-budget" hidden><div role="status"></div><button type="button">取消</button></div>
        <button type="submit" disabled>生成` + noun + `</button></footer>
   </form>
   <div class="cr-right">
     <div class="cr-row"><span>预览区　/</span><strong class="cr-name">创作预览</strong>
       <button type="button" class="cr-refresh" aria-label="刷新历史">↻</button>
     </div>
     <div class="cr-stage" aria-live="polite"></div>
     <div class="cr-bar cr-row"></div><div class="cr-results"></div>
     <div class="cr-caption"></div>
     <div class="cr-row cr-recent"><strong>最近生成</strong>
       <select aria-label="筛选状态"><option value="">全部状态</option><option>进行中</option><option>已完成</option><option>已停止</option></select>
     </div>
     <div class="cr-list"></div>
   </div>`
  const prompt = $('textarea'), submit = $('button[type=submit]'), stage = $('.cr-stage')
  const bar = $('.cr-bar'), outputs = $('.cr-results'), query = $('input[type=search]')
  const providers = $('.cr-providers'), models = $('.cr-models'), alert = $('.cr-alert')
  let active = false, sending = false, menu = [], model, expand = false, draft = {}
  let intent, current, seq = 0, tick, rev = 0, urls = [], original
  let refs = [], editing = false
  let previewName = ''
  const nameOf = m => [family(m),via(m)].join(' · ')
  function heading(text) {
    previewName = text
    $('.cr-name').textContent = text || (model ? nameOf(model) : '创作预览')
  }
  const success = s => ['completed','succeeded','partial'].includes(s)
  const phase = s => success(s) ? '已完成' : ['canceled','cancelled','failed'].includes(s) ? '已停止' : '进行中'
  // Family names are for grouping only. Keep execution keys case-sensitive.
  const via = m => ({
    'h3-fasth3':'本地','h3-singularity':'本地','moss-image':'本地', comfyui:'本地',
    midjourney:'Midjourney',apimart:'APIMart',fal:'fal.ai',higgsfield:'Higgsfield',
    'google-flow':'Google Flow',google:'Google AI Studio',gemini:'Google AI Studio',
    codex:'ChatGPT',grok:'Grok',jimeng:'即梦'
  })[m.path] || m.path
  function family(m) {
    const id = m.model.toLowerCase()
    if (id.startsWith('midjourney-')) return modelDisplayName(id, m.path)
    if (/^minimax[\/_-]h3/.test(id)) return /h3[-_/]max/.test(id) ? 'MiniMax H3 Max' : 'MiniMax H3'
    if (/^seedance|^bytedance\/seedance/.test(id)) return id.replace(/.*seedance[-_]/,'Seedance ').replace(/(\d)_(\d)/,'$1.$2').replace(/-reference-to-video$/,'').replaceAll('_',' ')
    return ({'moss-image':'MOSS Image'})[m.path] ||
      ({'gemini-nano-banana-3':'Nano Banana 3',nano2:'Nano Banana 2',nano21:'Nano Banana 2.1','nano-pro':'Nano Banana Pro',nano3:'Nano Banana 3'})[id] ||
      m.label.split(' · ')[0].replaceAll('_',' ')
  }
  function provider(m) {
    const source = (m.model+' '+family(m)).toLowerCase()
    for (const [rx, brand] of [[/midjourney/,'Midjourney'],[/minimax/,'MiniMax'],[/seedance/,'字节跳动'],
      [/grok/,'Grok'],[/kling/,'可灵'],[/moss/,'MOSS'],[/gemini|veo|nano|omni/,'Google'],[/gpt-image/,'OpenAI'],
      [/happy.wan|wan3/,'万相']]) if (rx.test(source)) return brand
    return m.provider || via(m)
  }
  const identity = m => JSON.stringify([m.path,m.model,m.endpoint,m.capability,m.operation])
  setupSplit(root,$('form'))
  const drafts = new Map()
  let loading = false
  const status = m => m.personalBlockers.length ? m.personalBlockers[0].split(' · ')[0] :
    m.nativeCandidates ? '一次生成 4 张' : m.channel ? '按组织授权与额度' : m.readiness === 'scaled_to_zero' ? '按需唤醒' : '可用'
  const labels = {generate:'文生图',edit:'参考编辑',text_to_video:'文生视频',image_to_video:'图生视频',
    first_last_frame_to_video:'首尾帧',reference_to_video:'参考生视频',lip_sync:'对口型',reference:'参考生视频'}
  const opName = m => ({'h3-fasth3':'FastH3','h3-singularity':'Singularity'})[m.path] ||
    labels[m.operation] || m.label.split(' · ')[1] || m.operation || m.model
  const checkWriting = setupWriting(prompt, $('output'))
  prompt.placeholder = video ? '描述主体动作、运镜和环境变化…' : '描述画面、光线和构图…'
  prompt.oninput = check
  $('.cr-refresh').onclick = () => reload()
  $('.cr-recent select').onchange = () => history()
  const cards={
    MOSS:['本地生成，适合文字与海报排版。','本地','M12 2 2 7l10 5 10-5z M2 12l10 5 10-5 M2 17l10 5 10-5'],
    Midjourney:['探索不同风格与构图。','MJ','M3 18h18l-2 3H5z M5 3q5 6 0 13h7Q12 8 5 3z M9 4q7 4 11 12h-6Q14 9 9 4z'],
    Google:['结合参考图调整画面。','GOOGLE','M19 6a9 9 0 1 0 2 6h-9'],
    OpenAI:['根据文字描述编辑图像。','OPENAI','M12 2a5 5 0 0 1 5 4v8l-5 3-5-3V8z M17 6a5 5 0 0 1 4 8l-7 4 M21 14q0 7-8 7l-7-4 M13 21q-6 3-9-4V9 M4 17q-4-3-1-9l7-4 M3 8Q5 1 12 2 M7 8l5-3 5 3 M12 5v6l5 3 M12 11l-5 3'],
    MiniMax:['用起始图控制镜头与时长。','MINIMAX','M2 10v4m4-9v14m4-16v18m4-14v10m4-12v14m4-9v4'],
    字节跳动:['用参考图编排连续动作。','SEEDANCE','M4 9v10m5-14v14m6-16v16m5-12v12'],
    万相:['用文字或参考素材演绎场景。','WAN','M2 7l5 12 5-12 5 12 5-12'],
    可灵:['用首尾帧控制动作和转场。','KLING','M6 4v16M19 4 9 12l10 8'],
    Higgsfield:['用场景描述设计运动镜头。','MAGI','M3 13q-1-9 6-7t9 12q-4 3-8-1T8 9m5 1q5-7 8-1t-2 5'],
    Grok:['从文字或参考图开始创作。','XAI','M20 10a8 8 0 1 1-6-6 M20 3 9 14h5z']
  };
  const path=d=>`<svg class="cc-icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${d}"/></svg>`;

  const trigger = $('.vf-choice')
  const closeModels = bindModels(trigger, $('.vf-menu'), query, drawRows)
  $('.vf-count button').onclick = () => { prompt.value = ''; prompt.oninput(); prompt.focus() }
  $('.cr-search').onclick = () => { expand = !expand; drawMenu() }
  function icon(brand) {
    const mark = node('i')
    if (['Google','Grok','apimart'].includes(brand) && typeof channelLogo === 'function') {
      mark.innerHTML = channelLogo(brand)
      return mark
    }
    mark.innerHTML = path(Object.hasOwn(cards,brand) ? cards[brand][2] : 'M4 4h16v16H4z M8 8h8v8H8z')
    return mark
  }
  function modelTitle(m) {
    const op = opName(m)
    return family(m) + (op !== m.model && op !== family(m) && op !== '文生图' ? ' · ' + op : '')
  }
  function drawRows() {
    const terms = query.value.trim().toLowerCase().split(/\s+/)
    models.replaceChildren()
    for (const m of menu) {
      const p = provider(m)
      const info = [modelTitle(m),p,m.model,via(m),m.endpoint,m.path].join(' ').toLowerCase()
      if (terms[0] ? !terms.every(t => info.includes(t)) : p !== provider(model)) continue
      const row = btn('', () => {
        closeModels()
        trigger.focus({preventScroll:true})
        switchTo(m)
      }, m === model)
      const desc = node('div',modelTitle(m))
      desc.append(node('small',status(m)))
      row.append(desc, node('code',via(m)))
      row.title = [m.model,m.endpoint,...m.personalBlockers].filter(Boolean).join(' · ')
      models.append(row)
    }
    if (!models.children.length) models.append(node('span','没有匹配的模型或渠道'))
  }
  function drawMenu() {
    const list = [...new Set(menu.map(provider))]
    const selected = provider(model)
    const visible = expand ? list : list.slice(0,4)
    if (!visible.includes(selected)) visible[3] = selected
    const more = $('.cr-search')
    more.hidden = list.length <= 4
    more.textContent = expand ? '收起 ︿' : '更多 〉'
    providers.replaceChildren()
    for (const p of visible) {
      const rows = menu.filter(m => provider(m) === p)
      const first = rows.find(m => !m.personalBlockers.length) || rows[0]
      const card = btn('', () => { if (p !== selected) switchTo(first) }, p === selected)
      const intro = Object.hasOwn(cards,p) ? cards[p] : [first.summary || '查看模型与可用渠道。',via(first)]
      const caption = video && p === 'Google' ? '用文字或参考图规划镜头。' : intro[0]
      card.append(icon(p), node('b',p), node('small',caption), node('code',intro[1]))
      providers.append(card)
    }
    trigger.disabled = false
    trigger.replaceChildren(node('b',modelTitle(model)),node('code',via(model)))
    trigger.title = [modelTitle(model),via(model),status(model)].join(' · ')
    if ($('.vf-menu').matches(':popover-open')) drawRows()
  }

  // Only output specifications can override a default. Never rewrite the prompt.
  function requestedSpecs(text) {
    const clauses = text.normalize('NFKC').toLowerCase()
      .replace(/“[^”]*”|「[^」]*」|"[^"]*"|『[^』]*』|'[^']*'/gu, ' ')
      .split(/[,。;!?\n]/u)
      .filter(part => !/或|还是|任选|二选一|\bor\b/u.test(part))
      .map(part => part.split(/不要|不需要|避免|禁止|不用|而非|不是|无须|无需|写着|写有|字幕|\b(?:not|avoid)\b/u)[0])
      .map(part => part.replace(/(?:时间|时钟|闹钟|早上|上午|下午|晚上)[^,。;!?\n\d]*\d{1,2}:\d{2}/gu, ' '))
    const one = pattern => {
      const values = new Set(clauses.flatMap(part => Array.from(part.matchAll(pattern), m => m[1].replace(/\s/g,''))))
      if (values.size === 1) return [...values][0]
    }
    const ratio = one(/(?<![\d.])(?<!\d:)(\d{1,3}(?:\.\d+)?\s*:\s*\d{1,3}(?:\.\d+)?)(?![\d:]|\s*分)/g)
    const orientation = one(/([横竖])(?:屏|版|幅)/g)
    const resolution = one(/(?<![\w.])(\d{1,2}\s*k|\d{3,4}\s*p)(?!\w|色温|灯光)/g)
    return {ratio, orientation, resolution}
  }

  // Keep unedited defaults apart from user picks, including during a catalog refresh.
  let manual = new Set()
  let defaults = {}
  const renderOptions = new Map()
  function syncSpecs(submitting = false) {
    if (!model || model.personalBlockers.length) return true
    const wanted = requestedSpecs(prompt.value)
    const conflicts = []
    const errors = []
    function apply(key, label, value, choices, limit) {
      const choice = choices.find(item => String(item).toLowerCase() === value)
      if (value && choice === undefined) {
        const available = choices.length ? '可选 ' + choices.join('、') : '无法指定该项'
        errors.push(label + '要求 ' + value + '，当前模型' + (limit || available))
      }
      if (manual.has(key)) {
        if (choice !== undefined && draft[key] !== choice) conflicts.push(label + '要求 ' + value + '，已选 ' + draft[key])
      } else if (key in defaults) {
        const next = choice ?? defaults[key]
        if (draft[key] !== next) {
          draft[key] = next
          renderOptions.get(key)?.()
        }
      }
    }
    const inherited = editing && model.edit?.inheritAspect
    const ratios = inherited ? [] : model.aspectRatios
    let ratio = wanted.ratio
    if (!ratio && wanted.orientation) {
      const landscape = wanted.orientation === '横'
      const matches = value => {
        const [w,h] = String(value).split(':').map(Number)
        return landscape ? w > h : w < h
      }
      const current = manual.has('aspectRatio') ? draft.aspectRatio : defaults.aspectRatio
      const standard = landscape ? '16:9' : '9:16'
      if (matches(current)) ratio = current
      else if (ratios.includes(standard)) ratio = standard
      else ratio = ratios.find(matches) || standard
    }
    apply('aspectRatio','画幅',ratio,ratios,inherited ? '的画幅跟随底图' : '')
    apply('resolution','分辨率',wanted.resolution,model.resolutions)
    if (!submitting) return true
    if (errors.length) {
      prompt.setCustomValidity(errors.join('。') + '。请调整提示词或模型。')
      prompt.reportValidity()
      prompt.setCustomValidity('')
      return false
    }
    return !conflicts.length || confirm(conflicts.join('。') + '。确定按手动选择生成？取消可返回修改。')
  }

  function optionLabel(value) {
    if (/^\d+k$/i.test(value)) return value.toUpperCase()
    return value === 'adaptive' ? '自适应' : value
  }

  const costs = $('.cr-budget')
  let estimate
  function costInput() {
    return {revision:model.revision,model:model.model,path:model.path,
        prompt:prompt.value.trim(),...draft,...(editing?{edit:true}:{}),
        ...(refs.length ? {references:refs.map(r=>r.input)} : {})}
  }
  function discardCost() {
    estimate = undefined
    costs.hidden = true
    $('.cr-budget div').textContent = ''
  }
  $('.cr-budget button').onclick = () => { discardCost(); check() }
  function costLabel() {
    if (sending) return '正在提交…'
    if (model?.path === 'codex') return estimate?.busy ? '正在准备…' : '生成图片'
    if (estimate?.busy) return estimate.prepare ? '正在准备…' : '正在查询…'
    if (estimate?.prepare) return '准备后询价'
    if (estimate?.retry) return '重新查询'
    if (estimate?.project) return estimate.uncertain ? '接受未知费用并生成' : '确认生成'
    return '查看预计消耗'
  }
  async function requestCost() {
    const input = costInput()
    const exempt = input.path === 'codex'
    const entry = {input, key:JSON.stringify(input), busy:true, prepare:exempt || !!estimate?.prepare}
    estimate = entry
    const activeDraft = () => active && estimate === entry && model && JSON.stringify(costInput()) === entry.key
    costs.hidden = false
    const note = $('.cr-budget div')
    note.textContent = entry.prepare ? '正在准备创作空间和素材…' : '正在查询整单消耗…'
    check()
    try {
      const intentId = crypto.randomUUID()
      if (entry.prepare) {
        const prepared = await call({ action:'prepareReferences', intentId, ...input })
        if (!activeDraft()) return
        if (prepared?.status !== 'prepared') throw Error('PREPARATION_FAILED')
        if (exempt) {
          if (!prepared.project) throw Error('PREPARATION_FAILED')
          return {input, project:prepared.project}
        }
        entry.prepare = false
      }
      const reply = await call({ action:'quote', intentId, ...input })
      if (!activeDraft()) return
      if (reply?.status === 'needsSpace' || reply?.status === 'needsReferences') {
        entry.prepare = true
        note.textContent = (reply.status === 'needsSpace' ? '需先准备创作空间。' : '') +
          (input.reference || input.references ? '将上传或导入所选素材，再查询消耗。' : '') + '此步骤不会生成作品。'
        return
      }
      if (reply?.status !== 'quoted' || typeof reply.project !== 'string' || !reply.project.trim() ||
          typeof reply.uncertain !== 'boolean' || !Array.isArray(reply.lines) || !reply.lines.length ||
          reply.lines.some(line => typeof line !== 'string' || !line.trim())) throw Error('INVALID_QUOTE')
      note.textContent = reply.lines.join('\n')
      entry.uncertain = reply.uncertain
      entry.project = reply.project
    } catch (error) {
      if (!activeDraft()) return
      entry.retry = true
      const code = error?.message || error?.code
      note.textContent = code === 'QUOTE_OPTION_UNAVAILABLE'
        ? '当前渠道不支持所选型号或规格。输入已保留，请调整后重新查询。'
        : /CHECK_PREVIOUS_SUBMISSION/.test(code || '')
          ? '请先查回上次未确认的任务。' : exempt ? '准备失败，未提交。请核对创作空间和素材。'
            : '无法取得报价，已保留输入。请核对模型和素材后重查。'
    } finally {
      if (estimate === entry) {
        entry.busy = false
        check()
      }
    }
  }

  function check() {
    syncSpecs()
    const blocked = !model || model.personalBlockers.length || (editing && !refs.length)
    const tooLong = checkWriting(model?.promptLimit || 2000)
    if (estimate && (loading || !model || blocked || tooLong || !active || JSON.stringify(costInput()) !== estimate.key)) discardCost()
    submit.disabled = !!(estimate?.busy || blocked || loading || tooLong || sending || !prompt.value.trim() || intent && !current)
    submit.textContent = costLabel()
    $('footer span').textContent = [optionLabel(draft.aspectRatio), optionLabel(draft.resolution),
      model && !model.personalBlockers.length && (model.nativeCandidates || 1) + ' 张'].filter(Boolean).join(' · ')
  }

  function changeRoute(next) {
    choose(next)
    void reload(false)
  }
  function switchTo(next) {
    if (sending || !next || identity(next) === identity(model)) return
    const allowed = next.personalBlockers.length ? 0 : editing ? next.edit?.max || 0 : next.maxImages || 0
    const incompatible = refs.length > allowed
    if (!incompatible) return changeRoute(next)
    const dialog = node('dialog','','cr-picker')
    dialog.append(node('strong','新渠道不支持当前参考图'),
      node('p','切换将移除参考图，提示词会保留。'),
      btn('取消',()=>dialog.close()),btn('移除并切换',()=>{dialog.close();refs.splice(0).forEach(release);editing=false;changeRoute(next)}))
    root.append(dialog)
    dialog.onclose = () => dialog.remove()
    dialog.showModal()
  }
  function choices(index, label, key, values) {
    const wrap = node('div')
    wrap.innerHTML = title(index,label)
    const row = node('div','','cr-choices')
    let fold
    const ratios = key === 'aspectRatio'
    if (ratios) {
      row.classList.add('cr-ratios')
      const order = ['1:1','16:9','9:16','3:4','4:3']
      values = [...new Set([...order.filter(v => values.includes(v)), ...values])]
      if (values.length > 5) {
        const more = btn('', () => { row.classList.toggle('open'); fold() })
        more.className = 'cr-search'
        wrap.querySelector('.cr-label').append(more)
        fold = () => {
          const open = row.classList.contains('open')
          more.textContent = open ? '收起 ︿' : '更多 〉'
          const selected = values.indexOf(draft[key])
          Array.from(row.children).forEach((b,i) => {
            b.hidden = !open && i >= (selected >= 5 ? 4 : 5) && i !== selected
          })
        }
        row.addEventListener('click',fold)
        queueMicrotask(fold)
      }
    }
    for (const value of values) {
      const label = optionLabel(value)
      const b = btn(label + (key === 'durationSeconds' ? ' 秒' : ''), () => {
        manual.add(key)
        draft[key] = value
        row.querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', String(item === b)))
        check()
      }, draft[key] === value)
      if (key === 'aspectRatio' && /^\d+:\d+$/.test(value)) {
        const ratio = value.split(':').map(Number)
        const icon = node('i')
        icon.style.width = 20 * Math.min(1,ratio[0]/ratio[1]) + 'px'
        icon.style.height = 20 * Math.min(1,ratio[1]/ratio[0]) + 'px'
        b.prepend(icon)
      }
      if (values.length === 1) row.append(node('span', b.textContent,'cr-fixed'))
      else row.append(b)
    }
    renderOptions.set(key, () => {
      row.querySelectorAll('button').forEach((button, i) => button.setAttribute('aria-pressed', String(draft[key] === values[i])))
      fold?.()
    })
    wrap.append(row)
    return wrap
  }
  function limit() {
    return editing ? model.edit?.max || 0 : model.maxImages || 0
  }
  function release(item) {
    if (item.tempURL) URL.revokeObjectURL(item.tempURL)
    if (item.input.source === 'picked') void call({action:'release',handle:item.input.handle}).catch(()=>{})
  }
  function trimRefs() {
    refs.splice(limit()).forEach(release)
  }
  // The style image must never silently become the new edit source.
  function removeAt(items,i,dispose) {
    const base = editing && i === 0 && items.length > 1
    if (base && !confirm('移除底图也会移除附加参考图，继续吗？')) return
    items.splice(i,base ? items.length : 1).forEach(dispose)
  }
  function chip(item, index, remove, select, selected = false) {
    const tile = node('div', '', 'cr-chip')
    const base = editing && index === 0 && !select
    const name = base ? '底图' : '第 ' + (index + 1) + ' 张图片'
    const image = node('img')
    image.alt = name
    image.src = item.thumb
    const face = select ? btn('', select, selected) : tile
    if (select) {
      face.className = 'cr-candidate'
      face.setAttribute('aria-label', '选用' + name)
      tile.append(face)
    }
    face.append(image, node('small', base ? '底图' : String(index + 1).padStart(2, '0')))
    const close = btn('×', remove)
    close.className = 'cr-remove'
    close.setAttribute('aria-label', '移除' + name)
    tile.append(close)
    return tile
  }

  function pickButton(label) {
    const add = btn('', picker)
    add.className = 'cr-add'
    add.title = label
    add.setAttribute('aria-label', label)
    add.setAttribute('aria-haspopup', 'dialog')
    add.innerHTML = path('M12 19H3V4h17v8M3 16l5-5 4 4 3-3 3 3M8 8h1M18 15v7m-3.5-3.5h7')
    return add
  }
  function reference() {
    const wrap = $('.cr-reference')
    const mode = $('.cr-mode')
    mode.replaceChildren(...['创建','编辑'].map((t,i)=>{
      const b = btn(t,()=>{
        if (editing === !!i) return
        const max = i ? model.edit?.max : model.maxImages
        if (refs.length > (max || 0) && !confirm('切换会移除不兼容的图片，继续吗？')) return
        editing = !!i
        choose(model)
      }, !!i === editing)
      b.disabled = i === 1 && (!model.edit || !!model.personalBlockers.length)
      if (b.disabled) b.title = '该模型当前未开放编辑'
      return b
    }))
    const max = limit()
    wrap.innerHTML = title(4,editing ? '底图与参考图 <em>*</em>' : '参考图',max ? refs.length+' / '+max : '')
    if (!max) {
      wrap.append(node('span',model.edit ? '创建仅支持文字，修改已有图片请切换到编辑。' : '该模型当前仅开放文本生成'))
      return
    }
    const row = node('div','','cr-strip')
    refs.forEach((item, i) => row.append(chip(item, i, () => {
      removeAt(refs, i, release)
      reference()
      check()
    })))
    if (refs.length < max || max === 1) {
      const role = editing && max === 1 ? '底图' : '参考图'
      row.append(pickButton((refs.length === max ? '更换' : '添加') + role))
    }
    wrap.append(row)
    if (editing) wrap.append(node('span',model.edit.scene ? '首张为无人场景底图，可另加一张风格参考。' : '首张为编辑底图。'))
  }

  function enableDrop(zone, receive) {
    zone.classList.add('vf-drop')
    zone.ondragover = event => {
      event.preventDefault()
      zone.classList.add('is-over')
    }
    zone.ondragleave = () => zone.classList.remove('is-over')
    zone.ondrop = event => {
      event.preventDefault()
      zone.classList.remove('is-over')
      // Studio captured the trusted drop; no path or bytes in the SDK request.
      receive((zone.dataset.dropTickets || '').split(',').filter(Boolean))
    }
  }

  // Keep the picker inside the app's native dialog; only Studio can read a file.
  function referenceDialog(max, title, apply, selectTab) {
    const labels={upload:'上传',link:'网址',image:'图片历史',video:'视频历史'};
    const paths={
      upload:'M12 16V3m-5 5 5-5 5 5M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5',
      link:'M10 13a5 5 0 0 0 7 .4l4-4a5 5 0 0 0-7-7l-2.5 2.5M14 11a5 5 0 0 0-7-.4l-4 4a5 5 0 0 0 7 7l2.5-2.5',
      image:'M3 11a9 9 0 1 1 .8 5M3 5v6h6m3-4v5l4 2',
      video:'M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2Zm12 5 6-4v12l-6-4',
      close:'M5 5l14 14M5 19 19 5',up:'m6 15 6-6 6 6',
      folder:'M3 19V5q0-2 2-2h5l3 3h6q2 0 2 2v1M3 19l4-10h16l-4 10Z'
    };
    const icon = key => path(paths[key])
    const dialog = node('dialog','','cr-library')
    dialog.setAttribute('aria-label', title)
    dialog.innerHTML = `
      <div class="cr-header">
        <div class="cr-top"><span>${max > 1 ? '允许多张图片' : '选用一张图片'}</span>
          <output aria-live="polite"></output>
          <button type="button" aria-label="关闭" data-do="close">${icon('close')}</button>
        </div>
        <h2>${title}</h2>
        <div class="cr-tabs" role="tablist" aria-label="图片来源"></div>
      </div>
      <div class="cr-scroll">
        <div class="cr-source" role="tabpanel"></div>
        <div class="cr-feedback" role="status"></div>
        <div class="cr-tray" aria-label="已选图片" hidden></div>
      </div>
      <div class="cr-bottom">
        <button type="button" data-do="expand"></button>
        <button type="button" data-do="cancel">取消</button>
        <button type="button" data-do="done">完成</button>
      </div>`
    const get = selector => dialog.querySelector(selector)
    const tabs = get('.cr-tabs'), panel = get('.cr-source'), msg = get('.cr-feedback')
    const strip = get('.cr-tray'), expand = get('[data-do=expand]'), done = get('[data-do=done]')
    get('[data-do=close]').onclick = get('[data-do=cancel]').onclick = () => dialog.close()
    done.onclick = apply
    expand.onclick = () => {
      strip.hidden = !strip.hidden
      expand.setAttribute('aria-expanded', String(!strip.hidden))
      if (!strip.hidden) strip.scrollIntoView({ block:'nearest' })
    }
    Object.entries(labels).forEach(([key, label], i) => {
      const tab = btn('', () => selectTab(i))
      tab.innerHTML = icon(key) + label
      tab.setAttribute('role','tab')
      tab.onkeydown = e => {
        if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return
        e.preventDefault()
        const n = tabs.children.length
        const next = e.key === 'Home' ? 0 : e.key === 'End' ? n-1 : (i+n+(e.key === 'ArrowLeft' ? -1 : 1))%n
        tabs.children[next].focus()
        selectTab(next)
      }
      tabs.append(tab)
    })
    function activate(index) {
      Array.from(tabs.children).forEach((tab,i) => {
        tab.setAttribute('aria-selected',String(i===index))
        tab.tabIndex = i === index ? 0 : -1
      })
      get('.cr-scroll').scrollTop = 0
      panel.setAttribute('aria-label',tabs.children[index].textContent)
      panel.replaceChildren()
      msg.textContent = ''
    }
    function upload(choose, receive) {
      const zone = btn('', choose)
      zone.className = 'cr-drop'
      zone.setAttribute('aria-label','选择文件')
      zone.innerHTML = `
        <span class="cr-glyph">${icon('upload')}</span>
        <strong>将图片拖放到此处</strong><span>或者点击选择文件</span>
        <span class="cr-primary">${icon('folder')}选择文件</span>
        <span class="cr-types"><span>支持格式</span><code>JPG</code><code>JPEG</code><code>PNG</code><code>WEBP</code><span>${max === 1 ? '可一次添加多张，选用 1 张' : '最多 ' + max + ' 张'}</span></span>`
      enableDrop(zone, receive)
      panel.append(zone)
    }
    function count(n, busy, visible = n) {
      get('output').textContent = n + '/' + max
      if (!visible) strip.hidden = true
      expand.disabled = !visible
      expand.setAttribute('aria-expanded', String(!strip.hidden))
      expand.innerHTML = `已选 <b>${n}</b> 张 ${visible ? icon('up') : ''}`
      done.disabled = busy || !n
    }
    dialog.ondragover = dialog.ondrop = e => e.preventDefault()
    root.append(dialog)
    return { dialog, panel, strip, msg, activate, upload, count }
  }

  // One trusted drop ticket per file. Dispose partial results before reporting a failed batch.
  async function readUploads(tickets) {
    if (!tickets) {
      const response = await call({ action: 'pick', multiple: true })
      return Array.isArray(response) ? response : [response]
    }
    const results = await Promise.allSettled(tickets.map(ticket => call({ action: 'drop', ticket })))
    const items = results.filter(result => result.status === 'fulfilled').map(result => result.value)
    if (!items.length || items.length !== tickets.length) {
      for (const item of items) void call({ action: 'release', handle: item.handle }).catch(() => {})
      throw Error('INVALID_REFERENCE')
    }
    return items
  }

  function picker() {
    const selected = refs.slice()
    let candidates = []
    const dispose = item => { if (!refs.includes(item)) release(item) }
    const { dialog, panel, strip, msg, activate, upload, count } =
      referenceDialog(limit(), editing ? '选择编辑原图' : '添加图片引用', commit, selectTab)
    let page = 0, busy = false
    strip.hidden = !selected.length
    function commit() {
      if (busy || !selected.length || selected.length > limit()) return
      refs.filter(item=>!selected.includes(item)).forEach(release)
      refs = selected.slice()
      dialog.close()
      reference()
      check()
    }
    const update = () => {
      const items = candidates.length ? candidates : selected
      count(selected.length, busy, items.length)
      strip.replaceChildren()
      items.forEach((item, i) => {
        function select() {
          selected.splice(0, selected.length, item)
          update()
          strip.children[i].querySelector('.cr-candidate').focus()
        }
        const tile = chip(item, i, () => {
          if (candidates.length) {
            if (selected[0] === item) selected.length = 0
            candidates.splice(i, 1)
            dispose(item)
          } else removeAt(selected, i, dispose)
          msg.textContent = ''
          update()
        }, candidates.length ? select : null, selected[0] === item)
        if (busy) tile.querySelectorAll('button').forEach(button => { button.disabled = true })
        strip.append(tile)
      })
      // Reorder only the staged references. The source in edit mode is pinned.
      const first = editing ? 1 : 0
      if (selected.length - first < 2) return
      for (let i = first; i < selected.length; i++) {
        const order = node('div','','cr-order')
        for (const step of [-1, 1]) {
          const to = i + step
          const move = btn(step < 0 ? '←' : '→', () => {
            selected.splice(to, 0, selected.splice(i, 1)[0])
            update()
            const buttons = strip.children[to].querySelectorAll('.cr-order button')
            const same = buttons[step < 0 ? 0 : 1]
            ;(same.disabled ? buttons[step < 0 ? 1 : 0] : same).focus()
          })
          move.setAttribute('aria-label', (step < 0 ? '前移' : '后移') + '第 ' + (i+1) + ' 张')
          move.disabled = busy || to < first || to >= selected.length
          order.append(move)
        }
        strip.children[i].append(order)
      }
    }
    const take = async read => {
      if (busy) return
      if (limit() > 1 && selected.length >= limit()) { msg.textContent='已达上限，请先移除需要更换的图片。';return }
      const version = page
      busy = true
      msg.textContent = '正在核对原件…'
      update()
      try {
        const items = [await read()].flat()
        if (!dialog.open || !active || version !== page) {
          items.forEach(release)
          return
        }
        const remaining = limit() - selected.length
        if (limit() > 1 && items.length > remaining) {
          items.forEach(release)
          msg.textContent = '还可添加 ' + remaining + ' 张，请重新选择。'
          return
        }
        const hashes = new Set(selected.map(item => item.sha256 || item.input.sha256))
        for (const item of items) {
          const hash = item.sha256 || item.input.sha256
          if (hash && hashes.has(hash)) {
            items.forEach(release)
            msg.textContent = '图片重复，本次未添加。'
            return
          }
          hashes.add(hash)
        }
        if (limit() === 1) {
          const prior = candidates.length ? candidates : selected
          prior.forEach(dispose)
          selected.length = 0
          candidates = items.length > 1 ? items : []
        }
        if (!candidates.length) selected.push(...items)
        strip.hidden = false
        msg.textContent = ''
      } catch (error) {
        if (version !== page) return
        msg.textContent = error.message === 'REFERENCE_LIMIT' ? '暂存空间不足，请减少图片后重试。'
          : '未添加图片。请检查是否已取消、图片可读且不超过 20 MiB，或重新选择。'
      } finally {
        busy = false
        if (dialog.open) {
          update()
          if (version === page && !strip.hidden) strip.scrollIntoView({ block: 'nearest' })
        }
      }
    }
    const picked = ({handle, thumbnail, sha256}) => ({input:{source:'picked', handle}, thumb:thumbnail, sha256})
    const pick = ({taskId, index}) => {
      if (busy) return
      if (selected.some(({videoSource}) => videoSource && videoSource.taskId === taskId && videoSource.index === index)) {
        msg.textContent = '图片重复，本次未添加。'
        return
      }
      return take(async () => {
        const item = picked(await call({action:'pick', taskId, index}))
        return {...item, videoSource:{taskId, index}}
      })
    }
    const uploadFiles = tickets => take(async () => (await readUploads(tickets)).map(picked))
    const addHistory = (taskId,o)=>take(async()=>{
      const file = await verifiedFile(o)
      const tempURL = URL.createObjectURL(file)
      return {input:{source:'history',taskId,index:o.index,sha256:o.sha256},thumb:tempURL,tempURL}
    })
    const showTask = async (id,version,position) => {
      const data = await call({action:'imageResult',taskId:id})
      if (page !== version || !dialog.open) return
      for (const o of data.outputs) {
        if (position != null && o.index !== position) continue
        const b = btn(id.slice(-6)+' · #'+(o.index+1),()=>addHistory(id,o))
        b.className='cr-thumb'
        panel.append(b)
        if (preview) preview(id).then(t=>t.cover(o.artifactId)).then(file=>{
          if (page !== version || !dialog.open) return
          const img = node('img')
          img.alt=''
          img.src = URL.createObjectURL(file)
          thumbs.push(img.src)
          b.prepend(img)
        }).catch(()=>{})
      }
    }
    const thumbs=[]
    function flush() { thumbs.splice(0).forEach(url=>URL.revokeObjectURL(url)) }
    async function selectTab(index,offset=0) {
      const version = ++page
      flush()
      activate(index)
      if (!index) {
        upload(() => uploadFiles(), uploadFiles)
        return
      }
      if (index === 1) {
        const field=node('input')
        field.type='url'
        field.placeholder='粘贴 Studio 图片作品详情链接'
        const open = btn('读取图片',async()=>{
          try {
            const link=new URL(field.value.trim())
            const match=/^#\/apps\/image-mcp\/tasks\/(imgtask-[a-f0-9]{16})(?:\?index=(\d+))?$/.exec(link.hash)
            if (!match || link.origin !== location.origin || link.username || link.password || link.search) throw Error()
            panel.replaceChildren(field,open)
            msg.textContent='正在核验本人作品…'
            await showTask(match[1],version,match[2] ? Number(match[2]) : null)
            if (version===page) msg.textContent=panel.children.length>2?'请选择具体原图。':'没有找到对应图片。'
          } catch { if(version===page) msg.textContent='只支持本人空间可读取的 Studio 图片作品详情链接。' }
        })
        panel.append(field,open)
        return
      }
      msg.textContent='正在读取本人作品…'
      try {
        const images=index===2
        const list=await call(images?{action:'history',offset,limit:6}:{action:'videoReferences',offset})
        if(version!==page || !dialog.open)return
        let unavailable=list.unavailable
        if(images) {
          const read = await Promise.allSettled(list.tasks.filter(t=>success(t.status)).map(t=>showTask(t.taskId,version)))
          unavailable=read.some(r=>r.status==='rejected')
        } else {
          for(const {taskId,index:i} of list.items) panel.append(btn('视频 '+taskId.slice(-8)+' · 图片 '+(i+1),
            ()=>pick({taskId,index:i})))
        }
        if(version!==page || !dialog.open)return
        msg.textContent=unavailable?'部分原件不可读，可切换来源。':panel.children.length?'':images?'本页没有可用图片。':'本页视频没有已登记的参考图。'
        if(offset)panel.append(btn('上一页',()=>selectTab(index,offset-6)))
        if(list.total>offset+6)panel.append(btn('下一页',()=>selectTab(index,offset+6)))
      }catch{if(page===version)msg.textContent='历史暂不可用，请重试或上传本地图片。'}
    }
    dialog.onclose=()=>{
      page++
      flush()
      const pending = candidates.length ? candidates : selected
      pending.forEach(dispose)
      dialog.remove()
    }
    dialog.showModal()
    update()
    void selectTab(0)
  }
  function choose(m) {
    const previous = model
    if (previous) {
      const values = {...defaults}
      for (const key of manual) values[key] = draft[key]
      drafts.set(identity(previous), {values, manual})
    }
    const stored = drafts.get(identity(m))
    const saved = stored?.values
    const compatible = manual.has('aspectRatio') ? draft.aspectRatio : defaults.aspectRatio
    const keepRatio = !stored && manual.has('aspectRatio') && m.aspectRatios.includes(compatible)
    manual = stored?.manual ?? new Set(keepRatio ? ['aspectRatio'] : [])
    renderOptions.clear()
    draft = {}
    model = m
    checkWriting(m.promptLimit || 2000)
    if (!previewName) heading('')
    if (!m.edit || m.personalBlockers.length || (previous && identity(previous) !== identity(m) && !refs.length)) editing = false
    trimRefs()
    drawMenu()
    reference()
    const rows = $('.cr-options')
    rows.replaceChildren()
    const option = (n, t, key, values) => {
      const old = saved?.[key] ?? (key === 'aspectRatio' ? compatible : draft[key])
      if (values.length) draft[key] = values.includes(old) ? old : values[0]
      if (values.length) rows.append(choices(n,t,key,values))
    }
    if (editing && m.edit.inheritAspect) rows.append(node('span','宽高比 · 跟随底图','cr-fixed'))
    else option(5,'宽高比','aspectRatio',m.aspectRatios)
    if (video) {
      if(m.resolutions.length) option(6,'分辨率','resolution',m.resolutions)
      option(6,'输出规格','qualityProfile',m.qualityProfiles)
      if (m.seconds) {
        const { minimum:min,maximum:max } = m.seconds
        const durations = m.durations ? [...m.durations] : [...new Set([min,5,10,15,max].filter(v=>v>=min && v<=max))]
        if (!draft.durationSeconds && durations.includes(5)) draft.durationSeconds = 5
        if (!m.durations && saved?.durationSeconds >= min && saved.durationSeconds <= max && !durations.includes(saved.durationSeconds)) durations.push(saved.durationSeconds)
        option(7,'时长','durationSeconds',durations)
        if (!m.durations && max-min+1 > durations.length) {
          const input = node('input')
          Object.assign(input,{type:'range',min,max,step:1,value:draft.durationSeconds})
          input.setAttribute('aria-label','自定义时长（秒）')
          input.oninput = () => {
            draft.durationSeconds = Number(input.value)
            rows.lastChild.previousElementSibling.querySelectorAll('button').forEach(b =>
              b.setAttribute('aria-pressed',String(b.textContent===input.value+' 秒')))
            check()
          }
          rows.lastChild.addEventListener('click', () => { input.value = draft.durationSeconds })
          rows.append(input)
        }
      }
    } else {
      option(6,'分辨率','resolution',m.resolutions)
      if (!m.resolutions.length && m.resolutionHint) rows.append(node('span','分辨率 · '+m.resolutionHint,'cr-fixed'))
    }
    defaults = {...draft}
    if (stage.querySelector('[data-start]')) empty()
    alert.textContent = m.personalBlockers.join(' · ') || (m.channel && !m.nativeCandidates ? '使用组织渠道与额度，提交时核验，可能产生费用。' : '')
    check()
  }
  const states = { queued:'排队中', accepted:'已受理', pending:'等待中', waiting:'等待中', warming:'资源启动中',
    running:'生成中', processing:'处理中', collecting:'正在收集原件', partial:'部分已完成', failed:'生成失败',
    canceled:'已取消', cancelled:'已取消', canceling:'正在取消', cancelling:'正在取消' }
  function message(label, hint, busy = false) {
    stage.classList.toggle('cr-live',busy)
    const text = node('div','','cr-guide')
    text.append(node('i'),node('strong',label),node('span',hint))
    stage.replaceChildren(text)
  }
  function clear() {
    discardCost()
    clearTimeout(tick)
    urls.forEach(url=>URL.revokeObjectURL(url))
    urls = []
    current = null
    intent = null
    original = null
    heading('')
    describe()
    outputs.replaceChildren()
    bar.replaceChildren()
    return ++seq
  }
  function empty() {
    if (model?.personalBlockers.length) {
      message('当前渠道仅供查看', model.personalBlockers.join(' · '))
    } else if (video) {
      message('从一张图片开始', '选择起始图，描述镜头运动，再确认规格和时长。')
    } else {
      message('从一句描述开始', '选择模型，输入提示，确认画幅后生成。')
    }
    stage.firstElementChild.dataset.start = ''
  }
  function missing() {
    message('暂未取得回执','请先查回原任务，不会自动重新提交。')
    bar.replaceChildren(btn('查回原任务',()=>recover(intent)))
    check()
  }

  async function verifiedFile(taskId, output) {
    const {artifactId, index, sha256} = output
    let file
    if (/^art-[a-f0-9]{16}$/.test(artifactId)) {
      file = await blob(artifactId)
    } else {
      file = await readFixedImage(call,taskId,artifactId,index,sha256)
    }
    if (!file.size || file.size !== output.bytes) throw Error('SIZE')
    const digest = await crypto.subtle.digest('SHA-256', await file.arrayBuffer())
    const sha = Array.from(new Uint8Array(digest), b=>b.toString(16).padStart(2,'0')).join('')
    if (output.sha256 !== sha) throw Error('DIGEST')
    const decoded = await createImageBitmap(file)
    decoded.close()
    return file
  }
  async function showResults(serial, entry, expectedSha) {
    const taskId = current.taskId
    const intentId = intent
    const read = async () => {
      const result = await call(intentId ? {action:'result',intentId} : {action:'imageResult',taskId})
      if (result.taskId !== taskId || !Array.isArray(result.outputs)) throw Error('RESULT_MISMATCH')
      return result
    }
    const meta = entry || preview?.(taskId)
    heading('作品 · '+taskId.slice(-8))
    meta?.then(row=>{
      if (serial !== seq || !active) return
      heading(nameOf(row))
      describe(row.prompt,row)
    }).catch(()=>{})
    const data = await read()
    if (serial !== seq || !active) return
    if (expectedSha && (data.outputs.length!==1 || data.outputs[0].sha256!==expectedSha)) throw Error('REFERENCE_CHANGED')
    const files = []
    const missing = new Set()
    let baseline = null
    const number = i => files[i].output.index+1
    async function collect(group) {
      const results = await Promise.allSettled(group.map(o=>verifiedFile(taskId,o)))
      if (serial !== seq || !active) return
      results.forEach((result,i)=>{
        const output = group[i]
        if (result.status !== 'fulfilled') { missing.add(output.index);return }
        missing.delete(output.index)
        const file=result.value
        const url=URL.createObjectURL(file)
        urls.push(url)
        files.push({url,file,output})
      })
      files.sort((a,b)=>a.output.index-b.output.index)
    }
    async function retry() {
      const prior = original
      const button = bar.querySelector('.cr-retry')
      button.disabled=true
      try {
        const latest = await read()
        if (!active || serial !== seq) return
        const pending = latest.outputs.filter(o=>missing.has(o.index) && data.outputs.some(p=>
          p.index === o.index && p.sha256 === o.sha256 && p.artifactId === o.artifactId))
        await collect(pending)
        if (!active || serial !== seq) return
        baseline=null
        render(prior)
      } catch { button.disabled=false; button.textContent='暂不可读 · 重试' }
    }
    await collect(data.outputs)
    if (serial !== seq || !active) return
    if (!files.length) throw Error('EMPTY_RESULT')
    function downloadButton(label, item, dialog) {
      const currentSelection = () => active && serial === seq && original === item &&
        button.isConnected && (!dialog || dialog.open)
      const button = btn(label, async () => {
        if (button.disabled || !currentSelection()) return
        button.disabled = true
        try {
          const latest = await read()
          if (!currentSelection()) return
          const expected = item.output
          const matching = latest.outputs.filter(o => o.index === expected.index || o.artifactId === expected.artifactId)
          const output = matching[0]
          if (matching.length !== 1 || output.index !== expected.index || output.artifactId !== expected.artifactId ||
              output.sha256 !== expected.sha256 || output.bytes !== item.file.size) throw Error('RESULT_CHANGED')
          const link = node('a')
          link.href = item.url
          link.download = output.artifactId + '.' + (item.file.type.split('/')[1] || 'png')
          link.click()
        } catch {
          if (!currentSelection()) return
          dialog?.close()
          clear()
          message('未下载','无法确认原图权限或版本，请重新打开作品。')
          check()
        } finally { button.disabled = false }
      })
      return button
    }
    const select = index => {
      original = files[index]
      const media = node('img')
      media.alt = '第 '+number(index)+' 张生成结果'
      const status = node('span', current.status === 'partial' ? '部分完成' : '已完成')
      media.onload=()=>{ status.textContent+=' · '+media.naturalWidth+' × '+media.naturalHeight }
      media.src = original.url
      stage.replaceChildren(media)
      stage.classList.remove('cr-live')
      const link = downloadButton('下载原图',original)
      bar.replaceChildren(status,link,btn('查看详情',()=>detail(taskId)))
      if (missing.size) {
        const b = btn('重读 #'+Array.from(missing,n=>n+1).join('、#'),retry)
        b.className='cr-retry'
        bar.append(b)
      }
      const use = btn('作为参考',()=>{
        if (!limit() || refs.length>=limit()) { alert.textContent='请先选择支持参考图的模型并留出参考位。';return }
        const o=files[index].output
        if(refs.some(r=>r.input.sha256===o.sha256))return
        const tempURL=URL.createObjectURL(files[index].file)
        refs.push({input:{source:'history',taskId,index:o.index,sha256:o.sha256},tempURL,thumb:tempURL})
        reference()
        check()
      })
      const toVideo = btn('用作视频参考',async()=>{
        const item=files[index]
        if (toVideo.disabled || item!==original || !active || serial!==seq) return
        toVideo.disabled=true
        const info=await meta?.catch(()=>null)
        if (info?.path==='moss-image' && data.outputs.length===1 && openVideo && active && serial===seq && item===original) {
          let offer
          try {
            offer=await call({action:'offerVideo',taskId,index:item.output.index,sha256:item.output.sha256,filter:$('.cr-recent select').value})
            if (!active || serial!==seq || item!==original || !offer?.id) throw Error('REFERENCE_CHANGED')
            await openVideo()
            return
          } catch {
            if (offer?.id) await call({action:'dismissImage',id:offer.id}).catch(()=>{})
          } finally { toVideo.disabled=false }
        }
        toVideo.disabled=false
        if (!active || serial!==seq || item!==original || root.querySelector('dialog[open]')) return
        const dialog=node('dialog','','cr-picker')
        const thumb=node('img','','cr-transfer')
        thumb.src=item.url
        thumb.alt='已选原图 #'+number(index)
        dialog.append(node('strong',thumb.alt+' · '+taskId.slice(-8)),thumb)
        if (info?.path==='moss-image' && data.outputs.length===1) {
          dialog.append(node('p','在 Video MCP 添加参考图时，打开「图片历史」，选择「图片 · '+taskId.slice(-8)+'」。历史仅显示最近的 MOSS 单图。'))
        }
        const download=downloadButton('下载原图 #'+number(index),item,dialog)
        const row=node('div','','cr-row')
        row.append(download,btn('返回',()=>dialog.close()))
        dialog.append(node('p','当前不能自动带图。也可下载这张原图，在 Video MCP 的「添加参考图 → 本地上传」中使用。'),row)
        root.append(dialog)
        dialog.onclose=()=>dialog.remove()
        dialog.showModal()
      })
      bar.append(use,toVideo)
      if (files.length > 1) {
        const comparing = baseline !== null && baseline !== index
        bar.append(btn(comparing ? '退出对比' : '对比候选', () => {
          baseline = comparing ? null : index
          select(comparing ? index : (index + 1) % files.length)
        }, comparing))
        if (comparing) {
          const before = node('img')
          before.alt = '对比基准 · 第 ' + number(baseline) + ' 张'
          before.src = files[baseline].url
          const range = node('input')
          Object.assign(range, {type:'range',min:0,max:100,value:50})
          range.setAttribute('aria-label','对比两张候选')
          range.oninput = () => { before.style.clipPath = 'inset(0 ' + (100 - Number(range.value)) + '% 0 0)' }
          range.oninput()
          stage.append(before)
          const compare = node('label','','cr-row cr-compare')
          compare.append(node('span','#'+number(baseline)),range,node('span','#'+number(index)))
          bar.append(compare)
          link.textContent = '下载 #' + number(index)
        }
      }
      Array.from(outputs.children).forEach((el,n)=>el.setAttribute('aria-pressed',String(index===n)))
    }

    function render(previous) {
      outputs.replaceChildren()
      if (data.outputs.length>1) files.forEach(({url},i)=>{
        const b = btn('',()=>{
          if (baseline === i) baseline = null
          select(i)
        })
        const img = node('img')
        img.src = url
        img.alt = '候选 ' + number(i)
        b.append(img,node('small','#'+number(i)))
        outputs.append(b)
      })
      select(Math.max(0,files.indexOf(previous)))
    }
    render()
  }
  async function update(row,serial) {
    if (!active || serial!==seq) return
    const finished = phase(row.status) !== '进行中'
    current = row
    if (finished && !sending) void history()
    check()
    if (success(row.status)) {
      message('正在核对原件','校验输出文件和任务回执',true)
      try { await showResults(serial) } catch {
        if (serial!==seq) return
        message('原件暂不可用','尚未通过完整性检查，请重新读取或查看详情。')
        bar.replaceChildren(btn('重新读取',()=>recover(intent)),btn('查看详情',()=>detail(row.taskId)))
      }
      return
    }
    const busy = phase(row.status)==='进行中'
    const cancelling = row.cancelPending || ['canceling','cancelling'].includes(row.status)
    message(cancelling && busy ? '正在取消' : states[row.status] || '处理中',
      busy ? '任务在后台运行，离开后可在「我的作品」查看。' : '可调整参数后重新生成。',busy)
    bar.replaceChildren(node('span','任务 · '+row.taskId.slice(-8)),btn('查看详情',()=>detail(row.taskId)))
    if (!busy) return
    if (!cancelling) bar.append(btn('取消任务', async () => {
      clearTimeout(tick)
      const v = ++seq
      try { await update(await call({action:'cancel', intentId:intent}),v) }
      catch { if(v===seq) missing() }
    }))
    tick = setTimeout(async () => {
      if (!active || serial!==seq) return
      try { await update(await call({action:'status',intentId:intent}),serial) }
      catch { if (serial===seq) missing() }
    },5000)
  }
  async function recover(key) {
    if (!key || sending) return
    const serial=clear()
    intent=key
    check()
    message('正在查回任务','仅查询原提交',true)
    try { await update(await call({action:'recover',intentId:key}),serial) }
    catch { if(serial===seq) missing() }
  }
  // Historical tasks may predate intent receipts. Use only the dashboard's
  // authenticated reads; never recover by guessing an intent or resubmitting.
  const covers = new Set()
  function releaseCovers() {
    for (const url of covers) URL.revokeObjectURL(url)
    covers.clear()
  }
  function describe(text,source) {
    const box = $('.cr-caption')
    box.replaceChildren()
    if (!text) return
    const row = node('div','','cr-row')
    const copy = btn('复制提示词', async () => {
      try { await navigator.clipboard.writeText(text); copy.textContent = '已复制' }
      catch { copy.textContent = '请选中文字复制' }
    })
    const spec = [source?.aspectRatio, source?.resolution].filter(Boolean).join(' · ')
    row.append(node('span',spec ? '提示详情 · 原请求 '+spec : '提示详情'),copy)
    if (source) row.append(btn('复用参数',()=>{
      const match=menu.find(m=>m.model===source.model && m.path===source.path && !m.personalBlockers.length)
      if (!match) { alert.textContent='原模型或渠道不可用。';return }
      if ((prompt.value || refs.length || model) && !confirm('用这张作品的模型、提示词和可用规格替换草稿？不会复制参考图或自动提交。')) return
      refs.splice(0).forEach(release)
      editing=false
      choose(match)
      for (const [key,list] of [['aspectRatio',match.aspectRatios],['resolution',match.resolutions]]) {
        if (list.includes(source[key])) {
          manual.add(key)
          draft[key] = source[key]
        }
      }
      prompt.value=text
      choose(match)
    }))
    box.append(row,node('p',text))
  }
  async function showPreview(task, entry, button, expectedSha) {
    if (sending || intent && (!current || phase(current.status) === '进行中')) return detail(task.taskId)
    const serial = clear()
    current=task
    check()
    for (const item of $('.cr-list').children) item.setAttribute('aria-pressed',String(item === button))
    message('正在读取预览','核验作品原图',true)
    try { await showResults(serial,entry,expectedSha) }
    catch {
      if (!active || serial!==seq) return
      message('原件暂不可用','请重新读取或查看详情。')
      bar.replaceChildren(btn('重新读取',()=>showPreview(task,entry,button,expectedSha)),btn('查看详情',()=>detail(task.taskId)))
    }
  }
  async function history(resume=false) {
    const version=++rev
    const list=$('.cr-list')
    releaseCovers()
    list.replaceChildren(node('span','正在读取作品…'))
    try {
      const page=await call({action:'history',limit:12,offset:0})
      if(!active || version!==rev) return
      // Only a live history view may consume the one-shot return selection.
      const restored=resume ? await call({action:'resumeImage'}).catch(()=>null) : null
      if(!active || version!==rev) return
      list.replaceChildren()
      for(const item of page.intents.filter(r=>!r.taskId)) {
        list.append(btn('查回未确认任务',()=>recover(item.intentId)))
      }
      let firstPreview, returnPreview
      if (restored && !sending && !current && !intent) $('.cr-recent select').value=restored.filter
      for(const task of page.tasks) {
        if ($('.cr-recent select').value && phase(task.status)!==$('.cr-recent select').value) continue
        const link=page.intents.find(r=>r.taskId===task.taskId)
        const entry = success(task.status) && preview ? preview(task.taskId) : null
        const b = btn(states[task.status] || phase(task.status), () => {
          if (link) void recover(link.intentId)
          else if (entry) void showPreview(task,entry,b)
          else detail(task.taskId)
        }, task.taskId === current?.taskId)
        b.append(node('span',task.taskId.slice(-8)))
        list.append(b)
        if (!entry) continue
        if (restored?.taskId===task.taskId) returnPreview=()=>showPreview(task,entry,b,restored.sha256)
        firstPreview ??= () => showPreview(task,entry,b)
        entry.then(async data => {
          if (!active || version !== rev) return
          const file = await data.cover()
          if (!active || version !== rev || !file.size) return
          const cover = node('img')
          cover.alt = data.prompt || '作品 ' + task.taskId.slice(-8)
          cover.src = URL.createObjectURL(file)
          covers.add(cover.src)
          b.replaceChildren(cover)
          b.classList.add('cr-covered')
        }).catch(() => { /* The task button remains usable without a cover. */ })
      }
      if(!list.children.length) list.append(node('span',page.total?'没有匹配的作品':'暂无作品'))
      if(resume && !sending && !current) {
        if (restored && !intent) {
          if (returnPreview) return void returnPreview()
          return message('原作品不在最近列表','请在「我的作品」中查找原任务。')
        }
        const key=intent || page.intents[0]?.intentId
        if(key) void recover(key)
        else if (stage.querySelector('[data-start]')) void firstPreview?.()
      }
    } catch {
      if(version===rev) list.replaceChildren(node('span','无法读取历史，请稍后重试。'))
    }
  }
  $('form').onsubmit=async event=>{
    event.preventDefault()
    if (sending || submit.disabled || !active || !syncSpecs(true)) return
    let confirmed = estimate
    if (model.path === 'codex') {
      confirmed = await requestCost()
      if (!confirmed || estimate?.input !== confirmed.input || !active || submit.disabled) return
    } else if (!estimate?.project || estimate.key !== JSON.stringify(costInput())) return requestCost()
    const serial=clear()
    intent=crypto.randomUUID()
    sending=true
    check()
    heading(nameOf(model))
    message('正在准备任务',refs.length?'核对参考图与生成规格':'核对模型与生成规格',true)
    try {
      const row=await call({action:'submit',intentId:intent,...confirmed.input,expectedProject:confirmed.project})
      await update(row,serial)
    } catch (error) {
      if (serial!==seq) return
      if (error?.message==='CHANNEL_UNAVAILABLE') {
        intent=null
        message('渠道未受理','请检查渠道状态或选择其他模型，草稿已保留。')
        return
      }
      // Only a matching journal entry can justify recovering an uncertain dispatch.
      try {
        const page=await call({action:'history',limit:1,offset:0})
        if (serial!==seq) return
        if (page.intents.some(r=>r.intentId===intent)) missing()
        else {
          intent=null
          message('未取得提交回执','请检查参考图、模型和提示，或前往「我的作品」核对。')
        }
      } catch { if(serial===seq) missing() }
    } finally {
      sending=false
      check()
      if(active) void history()
    }
  }
  async function reload(refreshHistory = true) {
    const version=++catalogVersion
    discardCost()
    loading = true
    check()
    if (refreshHistory) void history(true)
    try {
      const items=await call({action:'catalog'})
      if (!active || version!==catalogVersion) return
      if(!items.length) throw Error('NO_OPTIONS')
      const unique = new Map()
      for (const row of items) {
        if (!video && ((row.path === 'google-flow' && row.model !== 'nano3') ||
          (['gemini','google'].includes(row.path) && row.model !== 'gemini-nano-banana-3'))) continue
        const modes = row.personalBlockers.length && row.operations?.length && (video || !row.operations.includes('generate')) ? row.operations : [row.mode]
        for (const operation of modes) {
          const m = {...row, operation}
          unique.set(identity(m),m)
        }
      }
      if (!unique.size) throw Error("NO_OPTIONS")
      menu = [...unique.values()].sort((a,b) => Number(!!a.personalBlockers.length)-Number(!!b.personalBlockers.length))
      loading = false
      const next = model && menu.find(m => identity(m) === identity(model))
      if (model && !next) {
        model.personalBlockers = ['此渠道已下线，请手动选择其他渠道']
        model.acceptsUpload = false
        if (['google-flow','google','gemini'].includes(model.path)) {
          model.personalBlockers = ['原模型不可用，请手动选择 Nano Banana 3']
        } else {
          menu.push(model)
        }
      }
      choose(next || model || menu.find(m=>!m.personalBlockers.length) || menu[0])
    } catch (error) {
      if(version!==catalogVersion) return
      loading=true
      submit.disabled=true
      for (const el of [providers,models,$('.cr-options'),$('.cr-reference'),$('.cr-mode')]) el.replaceChildren()
      const code = error?.code || error?.message
      if (code === 'CAPABILITY_DENIED') alert.textContent = '当前应用未获创作授权，请联系管理员检查应用配置。'
      else if (code === 'SESSION_EXPIRED' || code === 'SESSION_REVOKED') alert.textContent = '应用会话已失效，请重新打开应用。'
      else alert.textContent = code === 'NO_OPTIONS' ? '暂时没有可用的创作模型。' : '创作服务暂不可用，请重新读取。'
      closeModels()
      trigger.disabled = true
      trigger.textContent = '暂无模型'
      $('.cr-search').hidden = true
      menu=[]
      providers.append(btn('重新读取',reload))
    }
  }
  let catalogVersion=0
  return {
    start(trigger, open) {
      if (!(prompt.value || manual.size || editing || refs.length)) return open()
      const dialog = trigger.ownerDocument.createElement('dialog')
      dialog.className = 'media-draft'
      dialog.setAttribute('aria-label', '创建/编辑图片')
      dialog.innerHTML = `<form method="dialog">
        <strong>创建/编辑图片</strong><button value="cancel" aria-label="关闭">×</button>
        <p>新建会替换当前草稿，已有作品会保留。</p>
        <footer><button value="new">确认新建</button><button value="resume" autofocus>继续草稿</button></footer>
      </form>`
      dialog.onclose = () => {
        dialog.remove()
        if (dialog.returnValue === 'new') {
          refs.splice(0).forEach(release)
          prompt.value = ''
          checkWriting()
          editing = false
          model = undefined
          draft = {}
          defaults = {}
          drafts.clear()
          manual.clear()
        } else if (dialog.returnValue !== 'resume') return
        open()
      }
      trigger.after(dialog)
      dialog.showModal()
    },
    show() {
      if(active) return
      active=true
      empty()
      if (!model) providers.replaceChildren(node('span','正在读取生成能力…'))
      void reload()
    },
    hide(leavingApp = false) {
      closeModels()
      $('.cr-list').replaceChildren()
      releaseCovers()
      discardCost()
      active=false
      ++rev
      ++catalogVersion
      const key=intent
      clear()
      if (leavingApp) refs.splice(0).forEach(release)
      intent=key
      $('dialog')?.close()
      stage.replaceChildren()
    }
  }
}
