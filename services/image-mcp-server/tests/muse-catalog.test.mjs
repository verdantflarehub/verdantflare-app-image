import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html = readFileSync(new URL('../src/static/index.html', import.meta.url), 'utf8');
const renderer = html.slice(html.indexOf('function renderChannelCatalog()'), html.indexOf('// Render initial channel catalog'));

function catalog() {
  const nodes = {
    catalogRetry: {hidden: true, querySelector: () => ({})},
    modelDeck: { querySelector: () => null },
    modelChannelTabs: { insertAdjacentHTML() {}, querySelectorAll: () => [] },
    modelMoreButton: {}, modelSummaryBadge: {},
  };
  const ctx = vm.createContext({
    document: { getElementById: key => nodes[key] },
    modelSearch: { value: '' }, modelMore: { hidden: true }, modelChannelFilter: 'muse',
    normalizeModelCode: String, channelDisplayName: String, channelLogo: String,
    modelDisplayName: String, escapeHtml: String, resolveImageOperatorAppId: () => '',
    MODEL_DISPLAY_MAP: {}, showMuseImage: true,
  });
  vm.runInContext(renderer, ctx);
  const snapshot = () => ({ body: nodes.modelDeck.innerHTML, tabs: nodes.modelChannelTabs.innerHTML,
    count: nodes.modelSummaryBadge.textContent, selected: ctx.modelChannelFilter });
  const render = (engine, notice = true) => {
    const notices = notice ? [{channel_id: 'muse', media: 'image', state: 'website_only'}] : [];
    const engines = engine ? [{engine: 'muse', ...engine}] : [];
    ctx.loadCapabilities({engines}, notices);
    return snapshot();
  };
  render.fail = (error, append) => {
    ctx.catalogLoadFailed(error, append);
    return snapshot();
  };
  return render;
}

test('Studio session loss clears image notices and registered models even during pagination', () => {
  for (const error of [new Error('SESSION_EXPIRED'), new Error('DASHBOARD_DENIED'),
    {status: 410, code: 'DASHBOARD_SESSION_EXPIRED'}, {code: 'UNAUTHENTICATED'}, {status: 403},
    new Error('APP_STOPPED'), new Error('INVALID_DASHBOARD_BINDING'), new Error('DASHBOARD_UNSUPPORTED')]) {
    for (const engine of [undefined, {model:'fixture-photo'}]) {
      const render = catalog();
      const before = render(engine);
      assert.match(before.tabs, /data-model-channel="muse"/);
      assert.equal(render.fail({status:503}, false).body, before.body);
      const revoked = render.fail(error, true);
      assert.doesNotMatch(revoked.body + revoked.tabs, /muse|fixture-photo/i);
      assert.equal(revoked.selected, 'all');
      assert.match(render(engine).tabs, /data-model-channel="muse"/);
    }
  }
});

test('a Muse channel without models cannot displace the website notice', () => {
  const render = catalog();
  for (const engine of [{}, {supported_models: []}, {model: '   '}]) {
    const {body, count, tabs} = render(engine);
    assert.match(body, /Muse Image · 只读说明/);
    assert.doesNotMatch(body, /data-model-id|data-open-operator/);
    assert.match(count, /0 张模型卡.*1 张只读说明/);
    assert.equal(tabs.match(/data-model-channel="muse"/g).length, 1);
  }
  const revoked = render({}, false);
  assert.equal(revoked.selected, 'all');
  assert.doesNotMatch(revoked.body + revoked.tabs, /muse/i);
});

test('registered Muse image uses only declared specifications and replaces the notice', () => {
  const render = catalog();
  const model = {model_id: 'fixture-photo', display_name: 'Test Photo', available: false};
  const {body, count} = render({model_catalog: [model]});
  assert.match(body, /data-model-id="fixture-photo"/);
  assert.match(body, /不可用/);
  assert.doesNotMatch(body, /只读说明|10MB|2K|PNG|图生图|文生图|摘要未知|data-open-operator/);
  assert.equal(count, '1 渠道 / 1 张模型卡');
  const ready = render({supported_models: ['fixture-photo'], model_catalog: [
    {...model, available: true, operations: ['image.edit'], output_format: 'WebP', res: '1K'},
  ]});
  assert.match(ready.body, /WebP/);
  assert.match(ready.body, /图生图/);
  assert.match(ready.body, /1K/);
  assert.doesNotMatch(ready.body, /文生图|只读说明/);
  assert.equal(ready.selected, 'muse');
});

test('verified discovery alone never enables Muse', () => {
  const render = catalog();
  const engine = {model: 'fixture-photo', configured: true, verification_status: 'verified'};
  assert.match(render(engine).body, /仅目录/);
  assert.doesNotMatch(render(engine).body, /已验证|data-open-operator/);
  assert.match(render({...engine, enabled: false}).body, /未启用/);
});

test('Muse model IDs stay separate when the first display name is another model ID', () => {
  const render = catalog();
  const first = {model_id:'muse-image-a',display_name:'muse-image-b',operations:['image.edit']};
  const second = {model_id:'muse-image-b',display_name:'Second',available:false,operations:['image.create']};
  for (const models of [[first,second],[second,first]]) {
    const {body,count} = render({model_catalog:models});
    assert.equal(count,'1 渠道 / 2 张模型卡');
    assert.equal(body.match(/data-model-id="muse-image-[ab]"/g).length,2);
    const cards = body.split('data-model-id=').slice(1);
    const a = cards.find(x => x.startsWith('"muse-image-a"'));
    const b = cards.find(x => x.startsWith('"muse-image-b"'));
    assert.match(a,/仅目录/);
    assert.doesNotMatch(a,/暂不可用|文生图/);
    assert.match(b,/暂不可用/);
    assert.doesNotMatch(b,/图生图/);
  }
  const remaining = render({model_catalog:[second]});
  assert.equal(remaining.count,'1 渠道 / 1 张模型卡');
  assert.doesNotMatch(remaining.body,/muse-image-a|图生图/);
});
