import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

function fixture() {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      hidden: true, textContent: '', value: '', setAttribute() {}, removeAttribute() {}, focus() {},
    });
    return elements.get(id);
  }
  const requests = [];
  const picker = runInNewContext(readFileSync(new URL('./picker.js', import.meta.url), 'utf8') + '\nsrPicker', {
    document: { getElementById: element, querySelector: element, querySelectorAll: () => [], addEventListener() {} },
    ResizeObserver: class { observe() {} },
    FileReader: class {
      readAsDataURL() { this.result = 'data:image/png;base64,AA=='; this.onload(); }
    },
    pollTimer: null,
    applyStageDisplay() {},
    async apiCall(method, path, body) {
      requests.push(body);
      if (Object.values(body).includes(undefined)) throw Error('INVALID_BODY');
      return { ok: true, data: { id: 'up-test', url: 'preview' } };
    },
  });
  return { picker, element, requests };
}

test('restore retains legacy scope only for the selected history item', () => {
  const { picker, element } = fixture();
  element('sourceStatus').textContent = 'INVALID_BODY';
  const older = picker.beginRestore();
  picker.beginRestore();
  assert.equal(picker.isCurrent(older), false);
  picker.restore({ sourceArtifactId: 'original', projectId: 'legacy' }, 'preview');
  assert.equal(element('sourceStatus').textContent, '');
  assert.equal(picker.payload().sourceArtifactId, 'original');
  assert.equal(picker.payload().projectId, 'legacy');
  picker.selectOutput('result', 'output', 'legacy');
  assert.equal(picker.payload().sourceArtifactId, 'result');
  assert.equal(picker.payload().projectId, 'legacy');
  picker.restore({ sourceArtifactId: 'im-private' }, 'preview');
  assert.equal(Object.hasOwn(picker.payload(), 'projectId'), false);
  picker.restore({ sourceArtifactId: 'missing' }, '');
  assert.equal(picker.payload(), null);
});

test('upload omits id on the first chunk and uses the server id thereafter', async () => {
  const { picker, element, requests } = fixture();
  picker.restore({ sourceArtifactId: 'original', projectId: 'legacy' }, 'preview');
  const file = new Blob([new Uint8Array(200000)], { type: 'image/png' });
  file.name = 'input.png';
  element('fileInput').onchange({ target: { files: [file] } });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(Object.hasOwn(requests[0], 'id'), false);
  assert.equal(requests[1].id, 'up-test');
  assert.equal(picker.payload().sourceArtifactId, 'up-test');
  assert.equal(Object.hasOwn(picker.payload(), 'projectId'), false);
});
