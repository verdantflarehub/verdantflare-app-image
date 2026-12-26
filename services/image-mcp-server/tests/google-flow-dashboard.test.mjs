import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html = readFileSync(new URL('../src/static/index.html', import.meta.url), 'utf8');
const context = vm.createContext({});
vm.runInContext(html.slice(html.indexOf('    // BEGIN shared channel brands'), html.indexOf('    const MODEL_CODE_ALIASES')), context);
vm.runInContext(html.slice(html.indexOf('    function getModelQuotas('), html.indexOf('    function isZombieTask(')), context);

test('Google Flow has its own task filter label, icon and reference quota', () => {
  for (const label of ['google-flow', 'Google Flow']) {
    assert.equal(context.channelDisplayName(label), 'Google Flow');
    assert.equal(context.channelLogo(label), context.channelLogo('google'));
    assert.match(context.channelLogo(label), /<svg/);
  }
  assert.equal(context.channelDisplayName('gemini'), 'Google');
  assert.equal(context.getModelQuotas('nano21', 'edit', 'google-flow').maxImages, 3);
});

test('Google titles retain the actual model for old tasks and use brand icons', () => {
  vm.runInContext(html.slice(html.indexOf('    const MODEL_CODE_ALIASES'), html.indexOf('    function actionModeCode')), context);
  for (const [id, title] of Object.entries({nano3:'Nano Banana 3', nano2:'Nano Banana 2', nano21:'Nano Banana 2.1', 'nano-pro':'Nano Banana Pro'})) {
    assert.equal(context.modelDisplayName(id, 'google-flow'), title);
  }
  const logos = vm.createContext({});
  vm.runInContext(html.slice(html.indexOf('    // BEGIN shared channel brands'), html.indexOf('    const MODEL_CODE_ALIASES')), logos);
  assert.equal(logos.channelLogo('google-flow'), logos.channelLogo('google'));
  for (const channel of ['grok', 'apimart']) {
    assert.match(logos.channelLogo(channel), /data:image\/png;base64,/);
  }
});

test('model names use text only, including when a logo is provided', () => {
  const header = html.slice(html.indexOf('<div class="resource-card-head">'), html.indexOf('<div class="model-cap-row"'));
  assert.match(header, /model-display-name/);
  assert.doesNotMatch(header, /<img|<svg|resource-mark|modelLogo/);
  const creation = readFileSync(new URL('../src/static/creation.js', import.meta.url), 'utf8');
  assert.doesNotMatch(creation, /(?:row[.]append|trigger[.]replaceChildren)[(]icon[(]/);
  assert.match(creation, /card[.]append[(]icon[(]p[)]/);
});

test('only registered aliases get a brand and website-only notices stay outside capabilities', () => {
  assert.equal(context.channelDisplayName('moss-image'), '本地');
  assert.equal(context.channelDisplayName('unregistered'), 'unregistered');
  assert.equal(context.channelLogo('unregistered'), '');
  assert.equal(context.channelLogo('__proto__'), '');
  assert.notEqual(context.channelLogo('muse'), context.channelLogo('local'));
  assert.match(context.channelLogo('muse'), /image\/svg/);
  const deck = {};
  const sandbox = vm.createContext({
    document: {getElementById: id => id === 'modelDeck' ? deck : null},
    modelSearch:null, modelChannelFilter:'all', latestRuntimeEngines:[], showMuseImage:false
  });
  vm.runInContext(html.slice(html.indexOf('    // BEGIN shared channel brands'), html.indexOf('    const MODEL_CODE_ALIASES')), sandbox);
  vm.runInContext(html.slice(html.indexOf('    function renderChannelCatalog()'), html.indexOf('    // Render initial channel catalog')), sandbox);
  const data = {engines:[]};
  sandbox.loadCapabilities(data, [{media:'image',channel_id:'muse',state:'website_only'}]);
  assert.match(deck.innerHTML, /Muse Image/);
  assert.doesNotMatch(deck.innerHTML, /data-model-id|data-open-operator/);
  assert.equal(data.engines.length,0);
  sandbox.loadCapabilities(data, []);
  assert.doesNotMatch(deck.innerHTML, /Muse Image/);
});

test('all dashboard transports preserve access denial without retrying an unfiltered task query', async () => {
  const source = html.slice(html.indexOf('    async function requestApi('), html.indexOf('    // BEGIN shared channel brands'));
  for (const transport of ['standalone','legacy','wujie']) {
    const calls = [];
    const denied = async () => { calls.push(transport); return {ok:false,status:403}; };
    const sandbox = vm.createContext({isWujie:transport==='wujie',isLegacyIframe:transport==='legacy',
      URLSearchParams,location:{search:''},localStorage:{getItem:()=>''},window:{studioRequest:denied},
      fetch:denied,wujieAppRequest:async () => {await denied(); throw Object.assign(new Error(),{status:403});}});
    vm.runInContext(source, sandbox);
    await assert.rejects(sandbox.requestApi('/api/tasks?limit=20'), {status:403});
    assert.deepEqual(calls,[transport]);
  }
});
