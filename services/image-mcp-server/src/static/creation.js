// Application-local Wujie panel. All authority and task IDs come from the
// scoped Studio SDK. No URL, account, project or MCP tool is provided by a form.
function mountCreation(root, { call, blob, detail }) {
  const video = false
  // CSS allocates spare height. The handle adds a minimum only; it never pins
  // the rest of the form or prevents a larger viewport from filling the panel.
  function fitWritingArea(input) {
    const grip = input.ownerDocument.createElement('button')
    grip.type = 'button'
    grip.className = 'write-grip'
    grip.title = '拖动或用上下键调整高度，双击或按 Home 恢复自适应'
    grip.setAttribute('aria-label', grip.title)
    input.classList.add('write-main')
    input.after(grip)
    let drag
    const resize = height => {
      const value = Math.min(3000, Math.round(height))
      if (value <= 96) input.style.removeProperty('--write-min')
      else input.style.setProperty('--write-min', value + 'px')
      grip.textContent = value > 96 ? '恢复自适应' : ''
    }
    grip.onpointerdown = event => {
      if (event.button !== 0) return
      drag = { start: event.clientY, height: input.offsetHeight }
      grip.setPointerCapture(event.pointerId)
    }
    grip.onpointermove = event => {
      if (drag && Math.abs(event.clientY - drag.start) > 3) {
        drag.moved = true
        resize(drag.height + event.clientY - drag.start)
      }
    }
    grip.onlostpointercapture = () => { drag = null }
    grip.onpointerup = () => { if (drag && !drag.moved) resize(0) }
    grip.ondblclick = () => resize(0)
    grip.onkeydown = e => {
      if (['ArrowDown','ArrowUp','Home','Enter',' '].includes(e.key)) {
        e.preventDefault()
        resize(e.key === 'ArrowDown' ? input.offsetHeight + 48 : e.key === 'ArrowUp' ? input.offsetHeight - 48 : 0)
      }
    }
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
       <div class="cr-row"><strong>` + noun + `生成</strong><span class="cr-space">个人创作空间</span></div>
       <div class="cr-mode"></div>
       ` + title(1,'服务商') + `<div class="cr-choices cr-providers"></div>
       ` + title(2,'模型','<button type="button" class="cr-search">搜索</button>') + `
       <input type="search" aria-label="搜索模型" placeholder="搜索服务商、模型或渠道" hidden>
       <div class="cr-models"></div>
       ` + title(3,'渠道') + `<div class="cr-choices cr-channels"></div><div class="cr-operations"></div>` + title(4,'提示','<output>0 / 2000</output>') + `
       <textarea aria-label="提示" maxlength="2000" required></textarea>
       <div class="cr-reference"></div><div class="cr-options"></div>
       <div class="cr-alert" role="status"></div>
     </div>

     <footer class="cr-row"><span></span><button type="submit" disabled>生成` + noun + `</button></footer>
   </form>
   <div class="cr-right">
     <div class="cr-row"><strong class="cr-name">创作预览</strong>
       <button type="button" class="cr-refresh" aria-label="刷新历史">↻</button>
     </div>
     <div class="cr-stage" aria-live="polite"></div>
     <div class="cr-bar cr-row"></div><div class="cr-results"></div>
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
  let ref = null, editing = false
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
    if (/^midjourney-/.test(id)) return id.replace('midjourney-','').replace('niji-','Niji ').replace(/^v/,'MJ V')
    if (/^minimax[\/_-]h3/.test(id)) return /h3[-_/]max/.test(id) ? 'MiniMax H3 Max' : 'MiniMax H3'
    if (/^seedance|^bytedance\/seedance/.test(id)) return id.replace(/.*seedance[-_]/,'Seedance ').replace(/(\d)_(\d)/,'$1.$2').replace(/-reference-to-video$/,'').replaceAll('_',' ')
    return ({'moss-image':'MOSS Image'})[m.path] ||
      ({nano2:'Nano Banana 2',nano21:'Nano Banana 2.1','nano-pro':'Nano Banana Pro',nano3:'Nano Banana 3'})[id] ||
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
  const adapters = $('.cr-channels'), operations = $('.cr-operations')
  const drafts = new Map()
  let loading = false
  const status = m => m.personalBlockers.length ? m.personalBlockers[0].split(' · ')[0] :
    m.nativeCandidates ? '一次生成 4 张' : m.readiness === 'scaled_to_zero' ? '按需唤醒' : '可用'
  const labels = {generate:'文生图',edit:'参考编辑',text_to_video:'文生视频',image_to_video:'图生视频',
    first_last_frame_to_video:'首尾帧',reference_to_video:'参考生视频',lip_sync:'对口型',reference:'参考生视频'}
  const opName = m => ({'h3-fasth3':'FastH3','h3-singularity':'Singularity'})[m.path] ||
    labels[m.operation] || m.label.split(' · ')[1] || m.operation || m.model
  fitWritingArea(prompt)
  prompt.placeholder = video ? '描述主体动作、运镜和环境变化…' : '描述画面、光线和构图…'
  prompt.oninput = () => { $('output').textContent = prompt.value.length + ' / ' + prompt.maxLength; check() }
  $('.cr-refresh').onclick = () => reload()
  $('.cr-recent select').onchange = () => history()
  $('.cr-search').onclick = () => {
    query.hidden = !query.hidden
    if (!query.hidden) query.focus()
    else { query.value = ''; drawMenu() }
  }
  query.oninput = () => drawMenu()

  function check() {
    const blocked = !model || model.personalBlockers.length || ((video || editing) && !ref)
    submit.disabled = !!(blocked || loading || prompt.value.length > prompt.maxLength || sending || !prompt.value.trim() || intent && !current ||
      model?.budgetUnit && !(Number(draft.budgetLimit) > 0))
    submit.textContent = sending ? '正在提交…' : '生成' + noun
    $('footer span').textContent = [draft.aspectRatio, draft.resolution || draft.qualityProfile,
      video ? (draft.durationSeconds && draft.durationSeconds + ' 秒') : model && !model.personalBlockers.length && (model.nativeCandidates || 1) + ' 张'].filter(Boolean).join(' · ')
  }

  function drawMenu() {
    if (!model || !menu.length) return
    const list = [...new Set(menu.map(provider))]
    providers.replaceChildren()
    const visible = expand ? list : [...new Set([...list.slice(0, 3), provider(model)])]
    const best = list => list.find(m => !m.personalBlockers.length && !m.budgetUnit) ||
      list.find(m => !m.personalBlockers.length) || list[0]
    for (const p of visible) providers.append(btn(p, () => {
      query.value = ''
      if (provider(model) !== p) switchTo(best(menu.filter(m => provider(m) === p)))
      else drawMenu()
    }, provider(model) === p))
    if (list.length > 3) providers.append(btn(expand ? '收起' : '更多', () => { expand = !expand; drawMenu() }))
    const term = query.value.trim().toLowerCase()
    const subset = menu.filter(m => term ? [family(m),provider(m),m.model,via(m),opName(m),m.endpoint,m.path]
      .join(' ').toLowerCase().includes(term) : provider(m) === provider(model))
    models.replaceChildren()
    const grouped = new Map()
    for (const row of subset) {
      const key = [provider(row),family(row)].join(':')
      if (!grouped.has(key)) grouped.set(key,[])
      grouped.get(key).push(row)
    }
    for (const group of grouped.values()) {
      const m = best(group)
      const linked = new Set(group.map(via))
      const b = btn(family(m), () => {
        query.value = ''
        if (group.includes(model)) drawMenu()
        else switchTo(m)
      }, group.includes(model))
      b.append(node('span',linked.size > 1 ? linked.size + ' 个渠道' : status(m)))
      b.title = [...linked].join(' · ')
      models.append(b)
    }
    if (!models.children.length) models.append(node('span','没有匹配的模型或渠道'))
    const siblings = menu.filter(m => provider(m) === provider(model) && family(m) === family(model))
    const paths = [...new Set(siblings.map(via))]
    adapters.replaceChildren()
    for (const path of paths) {
      const rows = siblings.filter(m => via(m) === path)
      const b = paths.length === 1 ? node('span',path,'cr-fixed') : btn(path, () => {
        if (!rows.includes(model)) switchTo(best(rows))
      },via(model) === path)
      b.title = status(best(rows))
      adapters.append(b)
    }
    operations.replaceChildren()
    const modes = siblings.filter(m => via(m) === via(model))
    if (modes.length > 1) {
      const select = node('select')
      select.setAttribute('aria-label',via(model) === '本地' ? '执行引擎' : '操作')
      for (const m of modes) {
        const option = node('option',opName(m) + ' · ' + status(m))
        option.selected = m === model
        option.value = identity(m)
        select.append(option)
      }
      select.onchange = () => {
        const next = modes[select.selectedIndex]
        select.value = identity(model)
        switchTo(next)
      }
      operations.append(select)
    }
  }
  function changeRoute(next) {
    choose(next)
    void reload(false)
  }
  function switchTo(next) {
    if (sending || !next || identity(next) === identity(model)) return
    const incompatible = ref && (!next.acceptsUpload || next.personalBlockers.length)
    if (!incompatible) return changeRoute(next)
    const dialog = node('dialog','','cr-picker')
    dialog.append(node('strong','新渠道不支持当前参考图'),
      node('p','切换将移除参考图，提示词会保留。'),
      btn('取消',()=>dialog.close()),btn('移除并切换',()=>{dialog.close();ref=null;editing=false;changeRoute(next)}))
    root.append(dialog)
    dialog.onclose = () => dialog.remove()
    dialog.showModal()
  }
  function choices(index, label, key, values) {
    const wrap = node('div')
    wrap.innerHTML = title(index,label)
    const row = node('div','','cr-choices')
    for (const value of values) {
      const label = ({adaptive:'自适应','fasth3-nvfp4':'FastH3 · NVFP4','du-0':'Singularity · DU-0'})[value] || String(value)
      const b = btn(label + (key === 'durationSeconds' ? ' 秒' : ''), () => {
        draft[key] = value
        row.querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', String(item === b)))
        check()
      }, draft[key] === value)
      if (key === 'aspectRatio' && /^\d+:\d+$/.test(value)) {
        const ratio = value.split(':').map(Number)
        const icon = node('i')
        icon.style.width = 12 * Math.min(1,ratio[0]/ratio[1]) + 'px'
        icon.style.height = 12 * Math.min(1,ratio[1]/ratio[0]) + 'px'
        b.prepend(icon)
      }
      if (values.length === 1) row.append(node('span', b.textContent,'cr-fixed'))
      else row.append(b)
    }
    wrap.append(row)
    return wrap
  }
  function reference() {
    const wrap = $('.cr-reference')
    wrap.replaceChildren()
    $('.cr-mode').replaceChildren()
    if (model.personalBlockers.length) {
      wrap.append(node('span', [model.summary,model.endpoint].filter(Boolean).join(' · ') || model.model))
      return
    }
    wrap.innerHTML = title(5,video ? '起始图' : '参考图',video || editing ? '需要 1 张' : '可选 · 1 张')
    if (!video) {
      const mode = $('.cr-mode')
      mode.replaceChildren(...['创建','参考编辑'].map((t,i) => {
        const button = btn(t, () => { editing = !!i; reference(); check() }, !!i === editing)
        button.disabled = i === 1 && !model.acceptsUpload
        return button
      }))
    }
    if (!model.acceptsUpload && !video) {
      wrap.append(node('span','该模型当前仅开放文本生成'))
      return
    }
    const row = node('div','','cr-choices')
    row.append(btn(ref ? (ref.source === 'moss' ? '已选择 MOSS 作品' : '提交时选择本地文件') : '＋ 添加参考图', picker))
    if (ref) row.append(btn('移除',() => { ref = null; reference(); check() }))
    wrap.append(row)
  }

  function picker() {
    const dialog = node('dialog','','cr-picker')
    const panel = node('div','','cr-pop')
    const tabs = node('div','','cr-choices')
    const select = source => { ref = source; dialog.close(); reference(); check() }
    const items = ['本地上传','网址','图片历史','视频历史']
    const selectTab = async index => {
      for (const [i,button] of Array.from(tabs.children).entries()) button.setAttribute('aria-pressed',String(index===i))
      panel.replaceChildren()
      const msg = node('span')
      if (index === 0 && model.acceptsUpload) {
        msg.textContent = '为保护本地文件，提交时由 Studio 打开文件选择器。支持 PNG、JPEG、WebP。'
        panel.append(msg,btn('使用本地图片',() => select({source:'upload'})))
      } else if (index === 2 && video) {
        panel.append(msg)
        msg.textContent = '读取个人 MOSS 图片…'
        try {
          const photos = await call({action:'references'})
          if (!panel.contains(msg)) return
          msg.textContent = photos.length ? '选择已完成的 MOSS 图片' : '个人空间暂无可用的 MOSS 图片'
          for (const item of photos) panel.append(btn('图片 · ' + item.taskId.slice(-8), () =>
            select({source:'moss', taskId:item.taskId, sha256:item.sha256})))
        } catch { msg.textContent = '当前无法读取个人图片，请稍后重试。' }
      } else {
        msg.textContent = ['当前模型未开放文件上传','该应用未开放网址导入，请使用本地文件。',
          '当前模型未开放历史引用，请先下载原件。','当前未开放视频抽帧，请使用本地图片。'][index]
        panel.append(msg)
      }
    }
    items.forEach((t,i) => tabs.append(btn(t,()=>selectTab(i))))
    dialog.append(node('strong','添加图片引用'),tabs,panel,btn('取消',()=>dialog.close()))
    root.append(dialog)
    dialog.onclose = () => dialog.remove()
    dialog.showModal()
    selectTab(model.acceptsUpload ? 0 : 2)
  }
  function choose(m) {
    const previous = model
    if (previous) drafts.set(identity(previous), draft)
    const saved = drafts.get(identity(m))
    const compatible = draft.aspectRatio
    draft = {}
    model = m
    prompt.maxLength = m.promptLimit || 2000
    $('output').textContent = prompt.value.length + ' / ' + prompt.maxLength
    $('.cr-name').textContent = [family(m), via(m), opName(m) !== m.model && opName(m) !== '文生图' && opName(m)].filter(Boolean).join(' · ')
    drawMenu()
    reference()
    const rows = $('.cr-options')
    rows.replaceChildren()
    const option = (n, t, key, values) => {
      const old = saved?.[key] ?? (key === 'aspectRatio' ? compatible : draft[key])
      if (values.length) draft[key] = values.includes(old) ? old : values[0]
      if (values.length) rows.append(choices(n,t,key,values))
    }
    option(6,'宽高比','aspectRatio',m.aspectRatios)
    if (video) {
      if(m.resolutions.length) option(7,'分辨率','resolution',m.resolutions)
      option(7,'输出规格','qualityProfile',m.qualityProfiles)
      if (m.seconds) {
        const { minimum:min,maximum:max } = m.seconds
        const durations = [...new Set([min,5,10,15,max].filter(v=>v>=min && v<=max))]
        if (!draft.durationSeconds && durations.includes(5)) draft.durationSeconds = 5
        if (saved?.durationSeconds >= min && saved.durationSeconds <= max && !durations.includes(saved.durationSeconds)) durations.push(saved.durationSeconds)
        option(8,'时长','durationSeconds',durations)
        if (max-min+1 > durations.length) {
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
    } else if (m.budgetUnit) {
      if (saved?.budgetLimit) draft.budgetLimit = saved.budgetLimit
      const label = node('label','GPU 分钟上限 · Relax · 4 张候选')
      const input = node('input')
      Object.assign(input,{type:'number',step:0.0001,min:0.0001,max:99999,placeholder:'需要显式设置预算',value:draft.budgetLimit || ''})
      input.oninput = () => { draft.budgetLimit = input.value; check() }
      label.append(input)
      rows.append(label)
    } else {
      option(7,'分辨率','resolution',m.resolutions)
    }
    if (previous && (!m.acceptsUpload || m.personalBlockers.length) && ref) {
      ref = null
      editing = false
      reference()
    }
    if (stage.querySelector('[data-start]')) empty()
    alert.textContent = m.personalBlockers.join(' · ')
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
    clearTimeout(tick)
    urls.forEach(url=>URL.revokeObjectURL(url))
    urls = []
    current = null
    intent = null
    original = null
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

  async function showResults(serial) {
    const data = await call({action:'result',intentId:intent})
    if (serial !== seq || !active) return
    const files = []
    for (const output of data.outputs) {
      const file = await blob(output.artifactId)
      if (output.bytes && file.size !== output.bytes) throw Error('SIZE')
      const digest = await crypto.subtle.digest('SHA-256',await file.arrayBuffer())
      const sha = Array.from(new Uint8Array(digest), b=>b.toString(16).padStart(2,'0')).join('')
      if (output.sha256 !== sha) throw Error('DIGEST')
      if (serial !== seq || !active) return
      const url = URL.createObjectURL(file)
      urls.push(url)
      files.push({url, file, output})
    }
    if (!files.length) throw Error('EMPTY_RESULT')
    let baseline = null
    const select = index => {
      original = files[index]
      const media = node(video ? 'video' : 'img')
      if (video) { media.controls = true; media.playsInline = true }
      else media.alt = '第 ' + (index+1) + ' 张生成结果'
      media.src = original.url
      stage.replaceChildren(media)
      stage.classList.remove('cr-live')
      const link = node('a','下载原件')
      link.href = original.url
      link.download = original.output.artifactId + '.' + (video ? 'mp4' : original.file.type.split('/')[1] || 'png')
      bar.replaceChildren(node('span',current.status === 'partial' ? '部分完成' : '已完成'),link,
        btn('查看详情',()=>detail(current.taskId)))
      if (files.length > 1) {
        const comparing = baseline !== null && baseline !== index
        bar.append(btn(comparing ? '退出对比' : '对比候选', () => {
          baseline = comparing ? null : index
          select(comparing ? index : (index + 1) % files.length)
        }, comparing))
        if (comparing) {
          const before = node('img')
          before.alt = '对比基准 · 第 ' + (baseline+1) + ' 张'
          before.src = files[baseline].url
          const range = node('input')
          Object.assign(range, {type:'range',min:0,max:100,value:50})
          range.setAttribute('aria-label','对比两张候选')
          range.oninput = () => { before.style.clipPath = 'inset(0 ' + (100 - Number(range.value)) + '% 0 0)' }
          range.oninput()
          stage.append(before)
          const compare = node('label','','cr-row cr-compare')
          compare.append(node('span','#'+(baseline+1)),range,node('span','#'+(index+1)))
          bar.append(compare)
          link.textContent = '下载 #' + (index+1)
        }
      }
      Array.from(outputs.children).forEach((el,n)=>el.setAttribute('aria-pressed',String(index===n)))
    }

    if (files.length>1) files.forEach(({url},i)=>{
      const b = btn('',()=>{
        if (baseline === i) baseline = null
        select(i)
      })
      const img = node('img')
      img.src = url
      img.alt = '候选 ' + (i+1)
      b.append(img)
      outputs.append(b)
    })
    select(0)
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
  async function history(resume=false) {
    const version=++rev
    const list=$('.cr-list')
    list.replaceChildren(node('span','正在读取作品…'))
    try {
      const page=await call({action:'history',limit:12,offset:0})
      if(!active || version!==rev) return
      list.replaceChildren()
      for(const item of page.intents.filter(r=>!r.taskId)) {
        list.append(btn('查回未确认任务',()=>recover(item.intentId)))
      }
      for(const task of page.tasks) {
        if ($('.cr-recent select').value && phase(task.status)!==$('.cr-recent select').value) continue
        const link=page.intents.find(r=>r.taskId===task.taskId)
        const b=btn(states[task.status] || phase(task.status),()=>link?recover(link.intentId):detail(task.taskId),task.taskId===current?.taskId)
        b.append(node('span',task.taskId.slice(-8)))
        list.append(b)
      }
      if(!list.children.length) list.append(node('span',page.total?'没有匹配的作品':'生成后的作品会保存在个人创作空间。'))
      if(resume && !sending && !current) {
        const key=intent || page.intents[0]?.intentId
        if(key) void recover(key)
      }
    } catch {
      if(version===rev) list.replaceChildren(node('span','无法读取历史，请稍后重试。'))
    }
  }
  $('form').onsubmit=async event=>{
    event.preventDefault()
    if (sending || submit.disabled || !active) return
    const serial=clear()
    intent=crypto.randomUUID()
    sending=true
    check()
    message('正在准备任务',ref?'核对参考图与生成规格':'核对模型与生成规格',true)
    try {
      const row=await call({action:'submit',intentId:intent,revision:model.revision,model:model.model,path:model.path,
        prompt:prompt.value.trim(),...draft,...(ref?{reference:ref}:{})})
      await update(row,serial)
    } catch {
      if (serial!==seq) return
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
    loading = true
    check()
    if (refreshHistory) void history(true)
    try {
      const items=await call({action:'catalog'})
      if (!active || version!==catalogVersion) return
      if(!items.length) throw Error('NO_OPTIONS')
      const unique = new Map()
      for (const row of items) {
        const modes = row.personalBlockers.length && row.operations?.length && (video || !row.operations.includes('generate')) ? row.operations : [row.mode]
        for (const operation of modes) {
          const m = {...row, operation}
          unique.set(identity(m),m)
        }
      }
      menu = [...unique.values()].sort((a,b) => Number(!!a.personalBlockers.length)-Number(!!b.personalBlockers.length))
      loading = false
      const next = model && menu.find(m => identity(m) === identity(model))
      if (model && !next) {
        model.personalBlockers = ['此渠道已下线，请手动选择其他渠道']
        model.acceptsUpload = false
        menu.push(model)
      }
      choose(next || model || menu.find(m=>!m.personalBlockers.length && !m.budgetUnit) || menu[0])
    } catch (error) {
      if(version!==catalogVersion) return
      loading=true
      submit.disabled=true
      for (const el of [providers,models,adapters,operations,$('.cr-options'),$('.cr-reference'),$('.cr-mode')]) el.replaceChildren()
      alert.textContent=error?.message==='NO_OPTIONS'?'暂时没有支持个人创作的模型。':'当前安装未开放创作或服务暂不可用。'
      menu=[]
      providers.append(btn('重新读取',reload))
    }
  }
  let catalogVersion=0
  return {
    show() {
      if(active) return
      active=true
      empty()
      if (!model) providers.replaceChildren(node('span','正在读取生成能力…'))
      void reload()
    },
    hide() {
      active=false
      ++rev
      ++catalogVersion
      const key=intent
      clear()
      intent=key
      $('dialog')?.close()
      stage.replaceChildren()
    }
  }
}
