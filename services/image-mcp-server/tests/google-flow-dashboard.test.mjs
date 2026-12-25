import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html = readFileSync(new URL('../src/static/index.html', import.meta.url), 'utf8');
const context = vm.createContext({ googleChannelLogo: 'google', localChannelLogo: 'local' });
vm.runInContext(html.slice(html.indexOf('    function channelLogo('), html.indexOf('    const MODEL_CODE_ALIASES')), context);
vm.runInContext(html.slice(html.indexOf('    function getModelQuotas('), html.indexOf('    function isZombieTask(')), context);

test('Google Flow has its own task filter label, icon and reference quota', () => {
  for (const label of ['google-flow', 'Google Flow']) {
    assert.equal(context.channelDisplayName(label), 'Google Flow');
    assert.equal(context.channelLogo(label), 'google');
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
  vm.runInContext(html.slice(html.indexOf('    const localChannelLogo'), html.indexOf('    const MODEL_CODE_ALIASES')), logos);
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
