import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'

const html = readFileSync(new URL('../src/static/index.html', import.meta.url), 'utf8')
test('cached Image route waits for SDK activation before restoring the original', () => {
  const calls = []
  const view = {
    id:'view-studio',
    classList:{toggle(_, value) { view.active = value }, contains() { return view.active }}
  }
  let notify
  const ctx = vm.createContext({
    wujieHidden:false, detailEpoch:0, pendingDetailId:'', activeTask:null, location:{hash:''}, isEmbedded:true,
    window:{}, document:{
      body:{ classList:{contains:()=>false} },
      getElementById:id=>id===view.id ? view : null,
      querySelectorAll:selector=>selector==='.tab-view' ? [view] : []
    },
    creator:{show:()=>calls.push('show'), hide:()=>calls.push('hide')},
    syncLiveDurationTimer(){}, closeHostPreview(){}, syncBackendTasks(){},
    wujieSDK:{lifecycle:{subscribe(fn){ notify=fn }}}
  })
  const start = html.indexOf('    function switchView(')
  vm.runInContext(html.slice(start,html.indexOf("\n    document.querySelectorAll('.tab-item')",start)),ctx)
  const lifecycle = html.indexOf('      stopWujieLife = wujieSDK.lifecycle')
  vm.runInContext(html.slice(lifecycle,html.indexOf('\n    }',lifecycle)),ctx)
  ctx.switchView('studio',false)
  notify('hidden')
  ctx.switchView('studio',false)
  assert.deepEqual(calls,['show','hide'])
  notify('active')
  assert.deepEqual(calls,['show','hide','show'])
})
