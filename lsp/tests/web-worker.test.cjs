/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {Worker} = require('node:worker_threads');
const {test} = require('node:test');

/** Run the actual bundled browser transport and WASM with a minimal Worker shim. */
async function server(t, projects = [], beforeRead) {
  const worker = new Worker(`
    const {parentPort, workerData} = require('node:worker_threads');
    globalThis.self = globalThis;
    globalThis.addEventListener = (name, listener) => {
      if (name === 'message') parentPort.on('message', data => listener({data}));
    };
    globalThis.postMessage = message => parentPort.postMessage(message);
    parentPort.on('message', data => globalThis.onmessage?.({data}));
    require('node:vm').runInThisContext(require('node:fs').readFileSync(workerData, 'utf8'));
  `, {eval: true, workerData: path.resolve(__dirname, '../dist/web/dist/pyrefly-web-worker.js')});
  t.after(() => worker.terminate());
  let nextId = 1;
  const pending = new Map();
  const disk = new Map();
  for (const {uri, files} of projects) {
    for (const [name, text] of Object.entries(files)) { disk.set(uri + '/' + name, text); }
  }
  const diagnostics = new Map();
  const messages = [];
  const reads = [];
  worker.on('message', async message => {
    if (message.method === 'pyrefly/readWorkspaceFile') {
      reads.push(message.params);
      if (beforeRead) { await beforeRead(message.params); }
      let result = null;
      for (const filename of message.params.filenames) {
        const uri = message.params.rootUri.replace(/\/$/, '') + '/' +
          filename.split('/').map(encodeURIComponent).join('/');
        if (disk.has(uri)) {
          result = {filename, uri, content: disk.get(uri)};
          break;
        }
      }
      if (result?.content instanceof Error) {
        worker.postMessage({jsonrpc: '2.0', id: message.id,
          error: {code: -32603, message: result.content.message}});
      } else {
        worker.postMessage({jsonrpc: '2.0', id: message.id, result});
      }
    } else if (message.method === 'window/showMessage') {
      messages.push(message.params);
    } else if (message.method === 'textDocument/publishDiagnostics') {
      diagnostics.set(message.params.uri, message.params.diagnostics);
    } else if (!message.method && pending.has(message.id)) {
      const {resolve, reject} = pending.get(message.id);
      pending.delete(message.id);
      message.error ? reject(new Error(message.error.message)) : resolve(message.result);
    }
  });
  worker.on('error', error => {
    for (const {reject} of pending.values()) { reject(error); }
    pending.clear();
  });
  function request(method, params) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, {resolve, reject});
      worker.postMessage({jsonrpc: '2.0', id, method, params});
    });
  }
  function notify(method, params) {
    worker.postMessage({jsonrpc: '2.0', method, params});
  }
  const {capabilities} = await request('initialize', {
    capabilities: {}, initializationOptions: {
      projects: projects.map(({uri, pythonVersion}) => ({uri, pythonVersion})), pythonVersion: '3.12',
      wasmBytes: fs.readFileSync(path.resolve(__dirname, '../dist/web/dist/pyrefly_wasm_bg.wasm')),
    },
  });
  return {
    request, notify, disk, diagnostics, reads, capabilities, messages,
    open(uri, text) {
      notify('textDocument/didOpen', {textDocument: {uri, text, languageId: 'python', version: 1}});
    },
    async hover(uri, line, character) {
      return request('textDocument/hover', {textDocument: {uri}, position: {line, character}});
    },
    async change(uri, text) {
      notify('textDocument/didChange', {
        textDocument: {uri, version: 2}, contentChanges: [{text}],
      });
      await this.hover(uri, 0, 0);
    },
  };
}

const project = (uri, pythonVersion = '3.12', files = {}) => ({uri, pythonVersion, files});

test('independent imports overlap without starting all reads at once', async t => {
  let active = 0;
  let peak = 0;
  const root = 'file:///project';
  const s = await server(t, [project(root)], async ({filenames}) => {
    if (!filenames.some(name => /^missing\d+\.py$/.test(name))) { return; }
    peak = Math.max(peak, ++active);
    await new Promise(resolve => setTimeout(resolve, 20));
    active--;
  });
  const uri = root + '/main.py';
  s.open(uri, Array.from({length: 20}, (_, i) => 'import missing' + i).join('\n'));
  await s.hover(uri, 0, 0);
  assert.ok(peak > 1 && peak <= 8, 'Concurrent imports: ' + peak);
  assert.equal(s.diagnostics.get(uri).filter(item => item.code === 'missing-import').length, 20);
});

test('namespace parents exist only while their children exist', async t => {
  const root = 'file:///project';
  const s = await server(t, [project(root)]);
  const uri = root + '/main.py';
  const child = root + '/ns/mod.py';
  s.disk.set(child, 'value: int = 42');
  s.open(uri, 'from ns import mod\nmod.value');
  assert.match(JSON.stringify(await s.hover(uri, 1, 5)), /int/);
  assert.deepEqual(s.diagnostics.get(uri), []);
  const init = root + '/ns/__init__.py';
  s.disk.set(init, 'label: str = "ok"');
  s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: init, type: 1}]});
  await s.change(uri, 'from ns import label\nlabel');
  assert.match(JSON.stringify(await s.hover(uri, 1, 1)), /str/);
  for (const file of [init, child]) { s.disk.delete(file); }
  s.notify('workspace/didChangeWatchedFiles', {changes: [init, child].map(uri => ({uri, type: 3}))});
  await s.change(uri, 'from ns import mod\nmod.value');
  assert.ok(s.diagnostics.get(uri).some(item => item.code === 'missing-import'));
});

test('root configuration changes use the CLI migration order and fallback', async t => {
  const root = 'file:///project';
  const s = await server(t, [project(root)]);
  const uri = root + '/main.py';
  s.open(uri, 'from helper import value\nvalue\nbad: str = 1');
  for (const [folder, type] of [['one', 'int'], ['two', 'str'], ['three', 'bytes']]) {
    s.disk.set(root + '/' + folder + '/helper.pyi', 'value: ' + type);
  }
  for (const [name, text, type] of [
    ['pyproject.toml', '[tool.mypy]\nmypy_path = "one"', /int/],
    ['pyrightconfig.json', '{"extraPaths":["two"]}', /str/],
    ['mypy.ini', '[mypy]\nmypy_path = three', /bytes/],
    ['pyrefly.toml', 'search-path = ["one"]', /int/],
    ['pyrefly.toml', null, /bytes/],
    ['mypy.ini', null, /str/],
    ['pyrightconfig.json', null, /int/],
  ]) {
    const config = root + '/' + name;
    if (text === null) { s.disk.delete(config); } else { s.disk.set(config, text); }
    s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: config, type: text === null ? 3 : 1}]});
    assert.match(JSON.stringify(await s.hover(uri, 1, 1)), type, name);
    assert.deepEqual(s.diagnostics.get(uri).map(item => item.code), ['bad-assignment'], name);
  }
  s.disk.set(root + '/mypy.ini', '[unclosed');
  s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: root + '/mypy.ini', type: 1}]});
  await s.hover(uri, 1, 1);
  assert.deepEqual(s.diagnostics.get(uri).map(item => item.code), ['missing-import']);
});

test('oversized documents warn once, clear stale results and recover after edits', async t => {
  const s = await server(t);
  const uri = 'untitled:Large';
  const large = '#'.repeat(1024 * 1024 + 1);
  s.open(uri, large);
  assert.equal(await s.hover(uri, 0, 0), null);
  await s.change(uri, large + '#');
  assert.equal(s.messages.length, 1);
  assert.match(s.messages[0].message, /1 MiB/);
  await s.change(uri, 'value = 1\nunknown_xyz');
  assert.ok(await s.hover(uri, 0, 1));
  assert.ok(s.diagnostics.get(uri).length);
  await s.change(uri, large);
  assert.equal(await s.hover(uri, 0, 1), null);
  assert.deepEqual(s.diagnostics.get(uri), []);
  assert.equal(s.messages.length, 2);
});

test('original URIs and module state stay separate across roots and untitled documents', {timeout: 30000}, async t => {
  const s = await server(t, [project('file:///A'), project('file:///B')]);
  s.disk.set('file:///A/utils.py', 'value: int = 1\n');
  s.disk.set('file:///B/utils.py', 'value: str = "x"\n');
  s.open('file:///A/main.py', 'from utils import value\nvalue\n');
  s.open('file:///B/main.py', 'from utils import value\nvalue\n');
  assert.match(JSON.stringify(await s.hover('file:///A/main.py', 1, 2)), /int/);
  assert.match(JSON.stringify(await s.hover('file:///B/main.py', 1, 2)), /str/);
  for (const root of ['A', 'B']) {
    const definitions = await s.request('textDocument/definition', {
      textDocument: {uri: 'file:///' + root + '/main.py'}, position: {line: 1, character: 2},
    });
    assert.equal(definitions[0].uri, 'file:///' + root + '/utils.py');
  }
  for (const uri of ['untitled:Untitled-1', 'file:///outside.py', 'file:///AB/main.py']) {
    s.open(uri, 'target: int = "bad"\nunknown_xyz\n');
    assert.ok(await s.hover(uri, 0, 2));
    assert.deepEqual(s.diagnostics.get(uri).map(item => item.code), ['unknown-name']);
  }
  assert.equal(await s.hover('file:///not-open.py', 0, 0), null);
  assert.equal(await s.hover('vscode-notebook-cell:/cell.py', 0, 0), null);
});

test('UTF-16 positions and LSP completion edit shapes survive the worker boundary', {timeout: 30000}, async t => {
  const s = await server(t, [project('file:///workspace%20name', '3.12', {'pyrefly.toml': ''})]);
  const uri = 'file:///workspace%20name/a%20b.py';
  const text = 's = "😀"; target: int = "bad"; count = len(s); tar\ntarget\nreveal_type';
  s.open(uri, text);
  assert.ok(await s.hover(uri, 0, text.indexOf('target') + 2));
  const diagnostic = s.diagnostics.get(uri).find(item => item.code === 'bad-assignment');
  assert.ok(diagnostic);
  assert.ok(diagnostic.range.start.character >= text.indexOf('target'));
  const definitions = await s.request('textDocument/definition', {
    textDocument: {uri}, position: {line: 1, character: 2},
  });
  assert.equal(definitions[0].uri, uri);
  assert.equal(definitions[0].range.start.character, text.indexOf('target'));
  const items = await s.request('textDocument/completion', {
    textDocument: {uri}, position: {line: 2, character: 11},
  });
  const item = items.find(item => item.label === 'reveal_type');
  assert.equal(item.kind, 3); // LSP Function, not Monaco Function.
  assert.equal(item.additionalTextEdits[0].newText, 'from typing import reveal_type\n');
  assert.deepEqual(item.additionalTextEdits[0].range.start, {line: 0, character: 0});
  const localItems = await s.request('textDocument/completion', {
    textDocument: {uri}, position: {line: 0, character: text.split('\n')[0].length},
  });
  assert.ok(localItems.some(item => item.label === 'target'));
  const hints = await s.request('textDocument/inlayHint', {
    textDocument: {uri}, range: {start: {line: 0, character: 0}, end: {line: 3, character: 0}},
  });
  assert.ok(hints.some(hint => hint.position.line === 0 &&
    hint.position.character === text.indexOf('count') + 'count'.length), JSON.stringify(hints));
});

test('suppressed imports load and filesystem events invalidate positive and negative caches', {timeout: 30000}, async t => {
  const s = await server(t, [project('file:///workspace')]);
  const uri = 'file:///workspace/main.py';
  const source = 'from utils import value  # pyrefly: ignore[missing-import]\nvalue\n';
  s.open(uri, source);
  await s.hover(uri, 1, 2);
  const firstReads = s.reads.length;
  s.notify('workspace/didChangeWatchedFiles', {changes: [{uri, type: 2}]});
  s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: 'file:///workspace/other.py', type: 2}]});
  for (let i = 0; i < 3; i++) { await s.change(uri, source + '# edit ' + i); }
  assert.equal(s.reads.length, firstReads);
  const dependency = 'file:///workspace/utils.py';
  for (const [type, text] of [[1, 'value: int = 1'], [2, 'value: str = "x"'], [3, null]]) {
    text === null ? s.disk.delete(dependency) : s.disk.set(dependency, text);
    s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: dependency, type}]});
    const hover = JSON.stringify(await s.hover(uri, 1, 2));
    if (type === 1) { assert.match(hover, /int/); }
    if (type === 2) { assert.match(hover, /str/); }
    if (type === 3) { assert.doesNotMatch(hover, /str/); }
  }
});

test('session and TOML Python versions survive document updates', {timeout: 30000}, async t => {
  const source = 'import sys\nif sys.version_info >= (3, 12):\n    unknown_xyz\nelse:\n    value: int = 1\n';
  const s = await server(t, [
    project('file:///setting', '3.11'),
    project('file:///toml', '3.11', {'pyrefly.toml': 'python-version = "3.12"'}),
    project('file:///fallback'),
  ]);
  for (const root of ['setting', 'toml', 'fallback']) {
    const uri = 'file:///' + root + '/main.py';
    s.open(uri, source);
    await s.change(uri, source + '# changed\n');
    const hasError = s.diagnostics.get(uri).some(item => item.code === 'unknown-name');
    assert.equal(hasError, root !== 'setting', root);
  }
});

test('invalid editor versions report configuration errors', {timeout: 30000}, async t => {
  await assert.rejects(server(t, [project('file:///invalid', 'invalid-version')]),
    /Invalid Pyrefly Python version/);
});

test('workspace TOML controls diagnostics and reloads without opening the config', {timeout: 30000}, async t => {
  const root = 'file:///workspace';
  const configUri = root + '/pyrefly.toml';
  const pyproject = '[tool.pyrefly.errors]\nbad-assignment = "error"\n';
  const s = await server(t, [project(root, '3.12', {
    'pyrefly.toml': '[errors]\nbad-assignment = "ignore"\n',
    'pyproject.toml': pyproject,
  })]);
  const uri = root + '/main.py';
  const source = 'value: int = "bad"\ndef f() -> int:\n    return "bad"\n';
  s.open(uri, source);
  await s.hover(uri, 0, 1);
  assert.ok(s.diagnostics.get(uri).some(item => item.code === 'bad-return'));
  assert.ok(!s.diagnostics.get(uri).some(item => item.code === 'bad-assignment'));
  for (const [type, content, severity] of [
    [2, '[errors]\nbad-assignment = "warn"\n', 2],
    [3, null, 1],
    [1, '[errors]\nbad-assignment = "ignore"\n', undefined],
  ]) {
    content === null ? s.disk.delete(configUri) : s.disk.set(configUri, content);
    s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: configUri, type}]});
    await s.change(uri, source + '# edited\n');
    const error = s.diagnostics.get(uri).find(item => item.code === 'bad-assignment');
    assert.equal(error?.severity, severity);
  }
  s.disk.set(configUri, 'python-version = [');
  s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: configUri, type: 2}]});
  await s.hover(uri, 0, 1);
  assert.ok(s.diagnostics.get(configUri).some(item => item.code === 'parse-error'));
});

test('LSP completion kinds identify classes, functions, and methods', {timeout: 30000}, async t => {
  const s = await server(t);
  assert.deepEqual(s.capabilities.completionProvider.triggerCharacters, ['.', "'", '"']);
  const uri = 'untitled:Kinds';
  const prefix = 'class Widget:\n    def method(self) -> int: return 1\n\ndef function() -> int: return 1\n\n';
  s.open(uri, prefix + 'Wid');
  const complete = (line, character) => s.request('textDocument/completion', {
    textDocument: {uri}, position: {line, character},
  });
  assert.equal((await complete(5, 3)).find(item => item.label === 'Widget').kind, 7);
  await s.change(uri, prefix + 'func');
  const functions = (await complete(5, 4)).filter(item => item.label === 'function');
  assert.ok(functions.some(item => item.kind === 3), JSON.stringify(functions));
  await s.change(uri, prefix + 'obj = Widget()\nobj.');
  assert.equal((await complete(6, 4)).find(item => item.label === 'method').kind, 2);
});

test('absolute imports use the root and relative imports use the importer package', {timeout: 30000}, async t => {
  const s = await server(t, [project('file:///workspace')]);
  s.disk.set('file:///workspace/utils.py', 'value: int = 1');
  s.disk.set('file:///workspace/pkg/__init__.py', '');
  s.disk.set('file:///workspace/pkg/utils.py', 'value: str = "x"');
  const uri = 'file:///workspace/pkg/main.py';
  s.open(uri, 'from utils import value\nvalue');
  assert.match(JSON.stringify(await s.hover(uri, 1, 2)), /int/);
  await s.change(uri, 'from .utils import value\nvalue');
  assert.match(JSON.stringify(await s.hover(uri, 1, 2)), /str/);
});

test('workspace import roots and the unconfigured preset agree with the CLI', {timeout: 30000}, async t => {
  const root = 'file:///project';
  const s = await server(t, [project(root)]);
  const uri = root + '/main.py';
  const source = 'from helper import value\nvalue\ntarget: int = "bad"\nunknown_xyz\n';
  s.disk.set(root + '/src/helper.py', 'value: int = 1');
  s.disk.set(root + '/other/helper.py', 'value: str = "ok"');
  s.open(uri, source);
  assert.match(JSON.stringify(await s.hover(uri, 1, 1)), /int/);
  assert.deepEqual(s.diagnostics.get(uri).map(item => item.code), ['unknown-name']);
  const config = root + '/pyrefly.toml';
  s.disk.set(config, 'search-path = ["other"]');
  s.notify('workspace/didChangeWatchedFiles', {changes: [{uri: config, type: 1}]});
  assert.match(JSON.stringify(await s.hover(uri, 1, 1)), /str/);
  assert.deepEqual(s.diagnostics.get(uri).map(item => item.code), ['bad-assignment', 'unknown-name']);
});

test('workspace packages resolve through src, local stubs and site-packages', {timeout: 30000}, async t => {
  const root = 'file:///project';
  const s = await server(t, [project(root)]);
  const uri = root + '/src/pkg/main.py';
  s.disk.set(root + '/src/pkg/__init__.py', '');
  s.disk.set(root + '/src/pkg/helper.py', 'value: int = 1');
  s.disk.set(root + '/typings/third.pyi', 'name: str');
  s.disk.set(root + '/.venv/lib/python3.12/site-packages/library/__init__.py', 'data: bytes = b""');
  s.open(uri, 'from .helper import value\nfrom third import name\nfrom library import data\nvalue, name, data');
  for (const [offset, type] of [[1, /int/], [8, /str/], [14, /bytes/]]) {
    assert.match(JSON.stringify(await s.hover(uri, 3, offset)), type);
  }
  assert.deepEqual(s.diagnostics.get(uri), []);
});

test('failed and oversized reads do not block diagnostics or poison retries', {timeout: 30000}, async t => {
  const root = 'file:///project';
  const s = await server(t, [project(root)]);
  const uri = root + '/main.py';
  const dep = root + '/helper.py';
  const source = 'from helper import value\nvalue\nunknown_xyz';
  s.disk.set(dep, new Error('temporary failure'));
  s.open(uri, source);
  await s.hover(uri, 1, 1);
  assert.ok(s.diagnostics.get(uri).some(item => item.code === 'unknown-name'));
  s.disk.set(dep, ' '.repeat(1024 * 1024 + 1));
  await s.change(uri, source + '2');
  assert.ok(s.diagnostics.get(uri).some(item => item.message.includes('unknown_xyz2')));
  s.disk.set(dep, 'value: int = 1');
  await s.change(uri, source + '3');
  assert.match(JSON.stringify(await s.hover(uri, 1, 1)), /int/);
  assert.deepEqual(s.diagnostics.get(uri).map(item => item.code), ['unknown-name']);
});

test('a long import chain reads each dependency once', {timeout: 30000}, async t => {
  const root = 'file:///project';
  const s = await server(t, [project(root)]);
  const depth = 100;
  for (let i = 1; i <= depth; i++) {
    s.disk.set(root + '/m' + i + '.py', i === depth ? 'value: int = 1' :
      'from m' + (i + 1) + ' import value as value');
  }
  const uri = root + '/main.py';
  s.open(uri, 'from m1 import value\nvalue');
  assert.match(JSON.stringify(await s.hover(uri, 1, 1)), /int/);
  assert.equal(s.reads.filter(read => read.filenames.includes('m1.py')).length, 1);
  assert.equal(s.reads.filter(read => read.filenames.some(f => /^m[0-9]+\.py$/.test(f))).length, depth);
});
