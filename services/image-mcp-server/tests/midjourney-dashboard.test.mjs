import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html = readFileSync(new URL('../src/static/index.html', import.meta.url), 'utf8');

test('Midjourney and APIMart cards keep shared titles and separate model IDs', () => {
  const titles = {
    'midjourney-v9': 'Midjourney v9',
    'midjourney-v8.2': 'Midjourney v8.2',
    'midjourney-niji-8': 'Midjourney Niji 8',
  };
  const deck = {};
  const context = vm.createContext({
    document: { getElementById: id => id === 'modelDeck' ? deck : null },
    modelChannelFilter: 'all', escapeHtml: String, channelLogo: () => '',
    resolveImageOperatorAppId: () => null,
    latestRuntimeEngines: ['apimart', 'midjourney', 'midjourney'].map(engine => ({
      engine, supported_models: Object.keys(titles),
      model_catalog: Object.entries(titles).map(([model_id, title]) => ({
        model_id, display_name: engine === 'apimart' ? title : model_id,
      })),
    })),
  });
  vm.runInContext(html.slice(html.indexOf('    function channelDisplayName('), html.indexOf('    function actionModeCode')), context);
  vm.runInContext(html.slice(html.indexOf('    function renderChannelCatalog('), html.indexOf('    function loadCapabilities(')), context);
  context.renderChannelCatalog();
  const cards = [...deck.innerHTML.matchAll(/class="model-display-name"[^>]*>([^<]+)<\/strong>\s*<code class="model-id-sub"[^>]*>([^<]+)</g)];
  assert.deepEqual(cards.map(([, title, id]) => [id, title]), [...Object.entries(titles), ...Object.entries(titles)]);
  for (const [id, title] of Object.entries(titles)) {
    assert.equal(context.modelDisplayName(id, 'midjourney'), title);
  }
});
