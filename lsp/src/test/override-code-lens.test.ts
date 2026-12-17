/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

import * as assert from 'assert';
import * as vscode from 'vscode';
import {LanguageClient, LSPErrorCodes, ResponseError} from 'vscode-languageclient/node';
import {OverrideCodeLensProvider} from '../overrideCodeLens';

type NamedLocation = vscode.Location & {name?: string};
type Targets = {parents: NamedLocation[]; implementations: NamedLocation[]};
type Batch = {textDocument: {version: number}; ranges: vscode.Range[]; refreshSupport: boolean};

suite('OverrideCodeLensProvider', () => {
  let symbols: vscode.DocumentSymbol[];
  let document: vscode.TextDocument;
  let provider: OverrideCodeLensProvider;
  let registrations: vscode.Disposable[];
  let requests: Batch[];
  let symbolQueries: number;
  let notifications: Map<string, () => void>;
  let client: LanguageClient;
  let respond: (batch: Batch, token: vscode.CancellationToken) => Promise<Targets[]>;
  let content: string;
  let contentChanged: vscode.EventEmitter<vscode.Uri>;

  function symbol(name: string, kind: vscode.SymbolKind, line: number) {
    const range = new vscode.Range(line, 0, line, name.length);
    return new vscode.DocumentSymbol(
      name, '', kind,
      kind === vscode.SymbolKind.Method ? range : new vscode.Range(line, 0, 209, 80),
      range,
    );
  }

  async function updateContent(next: string): Promise<void> {
    const changed = new Promise<void>(resolve => {
      const subscription = vscode.workspace.onDidChangeTextDocument(event => {
        if (event.document === document) {
          subscription.dispose(); resolve();
        }
      });
    });
    content = next;
    contentChanged.fire(document.uri);
    await changed;
  }

  setup(async () => {
    symbols = [];
    requests = [];
    symbolQueries = 0;
    notifications = new Map();
    respond = async batch => batch.ranges.map(() => ({parents: [], implementations: []}));
    content = ' '.repeat(80).concat('\n').repeat(210);
    contentChanged = new vscode.EventEmitter<vscode.Uri>();
    const scheme = 'override-code-lens-test';
    registrations = [
      contentChanged,
      vscode.workspace.registerTextDocumentContentProvider(scheme, {
        onDidChange: contentChanged.event,
        provideTextDocumentContent: () => content,
      }),
      vscode.languages.registerDocumentSymbolProvider({scheme}, {
        provideDocumentSymbols: () => { symbolQueries += 1; return symbols; },
      }),
    ];
    document = await vscode.languages.setTextDocumentLanguage(
      await vscode.workspace.openTextDocument(vscode.Uri.parse(`${scheme}:/methods.py`)),
      'python',
    );
    client = {
      onNotification: (method: string, handler: () => void) => {
        notifications.set(method, handler);
        return new vscode.Disposable(() => notifications.delete(method));
      },
      code2ProtocolConverter: {
        asVersionedTextDocumentIdentifier: (doc: vscode.TextDocument) => ({
          uri: doc.uri.toString(), version: doc.version,
        }),
        asRange: (range: vscode.Range) => range,
      },
      protocol2CodeConverter: {asLocation: (location: vscode.Location) => location},
      sendRequest: async (method: string, batch: Batch, token: vscode.CancellationToken) => {
        assert.strictEqual(method, 'pyrefly/textDocument/overrideCodeLens');
        requests.push(batch);
        return respond(batch, token);
      },
    } as unknown as LanguageClient;
    provider = new OverrideCodeLensProvider(() => client);
    provider.connectClient(client);
  });

  teardown(() => {
    provider.dispose();
    registrations.forEach(registration => registration.dispose());
  });

  test('finds methods inside comment sections and class sections', async () => {
    const method = symbol('f', vscode.SymbolKind.Method, 3);
    const cls = symbol('Child', vscode.SymbolKind.Class, 1);
    const section = symbol('Models', vscode.SymbolKind.String, 0);
    const classSection = symbol('Methods', vscode.SymbolKind.String, 2);
    classSection.children = [method];
    cls.children = [classSection];
    section.children = [cls];
    respond = async () => [{
      parents: [new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1))],
      implementations: [],
    }];
    const token = new vscode.CancellationTokenSource();
    try {
      for (const root of [cls, section]) {
        symbols = [root];
        const lenses = await provider.provideCodeLenses(document, token.token);
        assert.strictEqual(lenses.length, 1);
        assert.deepStrictEqual(lenses[0].range, method.selectionRange);
      }
    } finally {
      token.dispose();
    }
  });

  test('sends one cancellable batch for 200 methods without overrides', async () => {
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    cls.children = Array.from({length: 200}, (_, i) =>
      symbol(`method_${i}`, vscode.SymbolKind.Method, i + 1),
    );
    symbols = [cls];
    const token = new vscode.CancellationTokenSource();
    try {
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), []);
      assert.strictEqual(requests.length, 1);
      assert.strictEqual(requests[0].ranges.length, 200);
      assert.strictEqual(requests[0].textDocument.version, document.version);
      assert.strictEqual(requests[0].refreshSupport, true);
    } finally {
      token.dispose();
    }
  });

  test('uses batch names without requesting symbols for 500 targets', async () => {
    const cls = symbol('Base', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    respond = async () => [{parents: [], implementations: Array.from({length: 500}, (_, i) =>
      Object.assign(new vscode.Location(
        vscode.Uri.parse(`override-code-lens-test:/child_${i}.py`), new vscode.Range(0, 0, 0, 1),
      ), {name: `Child${i}.f`}),
    )}];
    const token = new vscode.CancellationTokenSource();
    try {
      const lenses = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(lenses.length, 1);
      assert.strictEqual(lenses[0].command?.title, '$(arrow-down) 500 implementations');
      assert.strictEqual(lenses[0].command?.arguments?.[0][499].name, 'Child499.f');
      assert.strictEqual(requests.length, 1);
      assert.strictEqual(symbolQueries, 1);
      token.cancel();
    } finally {
      token.dispose();
    }
  });

  test('retries server cancellation in place without returning empty lenses', async () => {
    const cls = symbol('Child', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    const target = Object.assign(
      new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1)), {name: 'Base.f'},
    );
    const success = async () => [{parents: [target], implementations: []}];
    const token = new vscode.CancellationTokenSource();
    try {
      for (const error of [
        new ResponseError(LSPErrorCodes.RequestCancelled, 'Analysis changed'),
        new ResponseError(LSPErrorCodes.ServerCancelled, 'Analysis changed'),
        new ResponseError(LSPErrorCodes.ContentModified, 'Analysis changed'),
        new vscode.CancellationError(),
      ]) {
        let failedOnce = false;
        respond = async () => {
          if (!failedOnce) {
            failedOnce = true;
            throw error;
          }
          return success();
        };
        const lenses = await provider.provideCodeLenses(document, token.token);
        assert.strictEqual(lenses.length, 1);
        assert.strictEqual(lenses[0].command?.title, '$(arrow-up) Overrides Base.f');
      }
    } finally {
      token.dispose();
    }
  });

  test('limits retries when the server continues to cancel', async () => {
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    respond = async () => { throw new ResponseError(LSPErrorCodes.ServerCancelled, 'Rechecking'); };
    const token = new vscode.CancellationTokenSource();
    let refreshCount = 0;
    let subscription: vscode.Disposable | undefined;
    try {
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), []);
      subscription = provider.onDidChangeCodeLenses(() => { refreshCount += 1; });
      await new Promise(resolve => setTimeout(resolve, 200));
      assert.strictEqual(requests.length, 4);
      assert.strictEqual(refreshCount, 0);
    } finally {
      subscription?.dispose();
      token.dispose();
    }
  });

  test('retains lenses when a pending batch is canceled', async () => {
    const cls = symbol('Child', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    const target = Object.assign(
      new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1)), {name: 'Base.f'},
    );
    const success = async () => [{parents: [target], implementations: [target]}];
    const token = new vscode.CancellationTokenSource();
    try {
      respond = success;
      const lenses = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(lenses.length, 2);
      for (const reject of [false, true]) {
        const requestSource = new vscode.CancellationTokenSource();
        let started!: () => void;
        const entered = new Promise<void>(resolve => { started = resolve; });
        respond = async (_, requestToken) => {
          started();
          return new Promise((resolve, fail) => requestToken.onCancellationRequested(() => {
            if (reject) {
              fail(new ResponseError(LSPErrorCodes.RequestCancelled, 'Rechecking'));
            } else {
              resolve([]);
            }
          }));
        };
        const pending = provider.provideCodeLenses(document, requestSource.token);
        await entered;
        requestSource.cancel();
        assert.deepStrictEqual(await pending, lenses);
        requestSource.dispose();
      }
      token.cancel();
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), lenses);
    } finally {
      token.dispose();
    }
  });

  test('retains cached lenses after an unrelated edit and server cancellation', async () => {
    const cls = symbol('Child', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    respond = async () => [{
      parents: [new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1))],
      implementations: [],
    }];
    const token = new vscode.CancellationTokenSource();
    try {
      const lenses = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(lenses.length, 1);
      const version = document.version;
      await updateContent(content + '\n');
      assert.notStrictEqual(document.version, version);
      respond = async () => { throw new ResponseError(LSPErrorCodes.ServerCancelled, 'Rechecking'); };
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), lenses);
    } finally {
      token.dispose();
    }
  });

  test('moves cached lenses through multiple edits before a method', async () => {
    await updateContent('class C:\n    def f(self):\n        pass\n');
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    const method = symbol('f', vscode.SymbolKind.Method, 1);
    method.selectionRange = new vscode.Range(1, 8, 1, 9);
    cls.children = [method];
    symbols = [cls];
    respond = async () => [{
      parents: [Object.assign(new vscode.Location(
        vscode.Uri.parse('file:///base.py'), new vscode.Range(0, 0, 0, 1),
      ), {name: 'Base.f'})],
      implementations: [],
    }];
    const token = new vscode.CancellationTokenSource();
    try {
      const lenses = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(lenses.length, 1);
      respond = async () => { throw new ResponseError(LSPErrorCodes.ServerCancelled, 'Rechecking'); };
      await updateContent('# heading\r\nclass C:\n      def f(self):\n        pass\n');
      let cached = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(cached.length, 1);
      assert.deepStrictEqual(cached[0].range, new vscode.Range(2, 10, 2, 11));
      assert.deepStrictEqual(cached[0].command, lenses[0].command);

      await updateContent('class C:\n    def f(self):\n        pass\n');
      cached = await provider.provideCodeLenses(document, token.token);
      assert.deepStrictEqual(cached, lenses);
    } finally {
      token.dispose();
    }
  });

  test('does not reinstate obsolete commands after an overlapping full-document edit', async () => {
    const editable = await vscode.workspace.openTextDocument({
      language: 'python',
      content: 'class Base:\n    def f(self): pass\nclass Child(Base):\n    def f(self): pass\n',
    });
    const base = symbol('Base', vscode.SymbolKind.Class, 0);
    const baseMethod = symbol('f', vscode.SymbolKind.Method, 1);
    baseMethod.selectionRange = new vscode.Range(1, 8, 1, 9);
    base.children = [baseMethod];
    const child = symbol('Child', vscode.SymbolKind.Class, 2);
    const childMethod = symbol('f', vscode.SymbolKind.Method, 3);
    childMethod.selectionRange = new vscode.Range(3, 8, 3, 9);
    child.children = [childMethod];
    const editableSymbols = [base, child];
    const symbolRegistration = vscode.languages.registerDocumentSymbolProvider(
      {scheme: editable.uri.scheme, language: 'python'},
      {provideDocumentSymbols: () => editableSymbols},
    );
    respond = async () => [
      {parents: [], implementations: []},
      {
        parents: [Object.assign(
          new vscode.Location(editable.uri, new vscode.Range(1, 8, 1, 9)),
          {name: 'Base.f'},
        )],
        implementations: [],
      },
    ];
    const token = new vscode.CancellationTokenSource();
    try {
      const lenses = await provider.provideCodeLenses(editable, token.token);
      assert.strictEqual(lenses.length, 1);
      // Apply a single full-buffer replacement like format-on-save; when the server
      // cannot supply a fresh batch, do not reinstate the stale same-file target command.
      const edit = new vscode.WorkspaceEdit();
      edit.replace(
        editable.uri,
        new vscode.Range(editable.positionAt(0), editable.positionAt(editable.getText().length)),
        '"""doc"""\n\nclass Base:\n    def f(self): pass\nclass Child(Base):\n    def f(self): pass\n',
      );
      await vscode.workspace.applyEdit(edit);
      baseMethod.selectionRange = new vscode.Range(3, 8, 3, 9);
      childMethod.selectionRange = new vscode.Range(5, 8, 5, 9);
      respond = async () => { throw new ResponseError(LSPErrorCodes.ServerCancelled, 'Rechecking'); };
      assert.deepStrictEqual(await provider.provideCodeLenses(editable, token.token), []);
    } finally {
      symbolRegistration.dispose();
      token.dispose();
    }
  });

  test('keeps editor CodeLenses populated across server cancellation and refresh', async () => {
    const cls = symbol('Child', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    const target = Object.assign(
      new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1)), {name: 'Base.f'},
    );
    const registration = vscode.languages.registerCodeLensProvider(
      {scheme: document.uri.scheme},
      provider,
    );
    let attempts = 0;
    respond = async () => {
      attempts += 1;
      if (attempts === 1) {
        notifications.get('pyrefly/overrideCodeLens/refresh')!();
        throw new ResponseError(LSPErrorCodes.RequestCancelled, 'Rechecking');
      }
      return [{parents: [target], implementations: []}];
    };
    try {
      const lenses = await vscode.commands.executeCommand<vscode.CodeLens[]>(
        'vscode.executeCodeLensProvider',
        document.uri,
      );
      assert.strictEqual(lenses?.length, 1);
      assert.strictEqual(lenses?.[0].command?.title, '$(arrow-up) Overrides Base.f');
      assert.strictEqual(attempts, 2);
    } finally {
      registration.dispose();
    }
  });

  test('discards a renamed method lens and retains an unaffected method lens', async () => {
    await updateContent('class C:\n    def f(self): pass\n    def g(self): pass\n');
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    cls.children = [1, 2].map(line => {
      const method = symbol(line === 1 ? 'f' : 'g', vscode.SymbolKind.Method, line);
      method.selectionRange = new vscode.Range(line, 8, line, 9);
      return method;
    });
    symbols = [cls];
    respond = async batch => batch.ranges.map(() => ({
      parents: [new vscode.Location(document.uri, new vscode.Range(0, 0, 0, 1))],
      implementations: [],
    }));
    const token = new vscode.CancellationTokenSource();
    try {
      const lenses = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(lenses.length, 2);
      await updateContent(content.replace('def f(', 'def renamed('));
      respond = async () => { throw new ResponseError(LSPErrorCodes.ContentModified, 'Rechecking'); };
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), [lenses[1]]);
    } finally {
      token.dispose();
    }
  });

  test('returns updated cached ranges when an edit cancels a pending batch', async () => {
    await updateContent('class C:\n    def f(self): pass\n');
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    respond = async () => [{
      parents: [new vscode.Location(document.uri, new vscode.Range(0, 0, 0, 1))],
      implementations: [],
    }];
    const token = new vscode.CancellationTokenSource();
    try {
      const lenses = await provider.provideCodeLenses(document, token.token);
      assert.strictEqual(lenses.length, 1);
      let started!: () => void;
      const entered = new Promise<void>(resolve => { started = resolve; });
      respond = async (_, requestToken) => {
        started();
        return new Promise(resolve => requestToken.onCancellationRequested(() => resolve([])));
      };
      const pending = provider.provideCodeLenses(document, token.token);
      await entered;
      await updateContent('# heading\n' + content);
      token.cancel();
      assert.deepStrictEqual(await pending, [new vscode.CodeLens(
        new vscode.Range(2, 0, 2, 1), lenses[0].command,
      )]);
    } finally {
      token.dispose();
    }
  });

  test('re-fetches for the new version when an edit lands mid-request', async () => {
    await updateContent('class C:\n    def f(self): pass\n');
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    const method = symbol('f', vscode.SymbolKind.Method, 1);
    method.selectionRange = new vscode.Range(1, 8, 1, 9);
    cls.children = [method];
    symbols = [cls];
    const target = Object.assign(
      new vscode.Location(vscode.Uri.parse('file:///base.py'), new vscode.Range(0, 0, 0, 1)),
      {name: 'Base.f'},
    );
    let started!: () => void;
    let finishFirst!: () => void;
    const entered = new Promise<void>(resolve => { started = resolve; });
    let callCount = 0;
    respond = async () => {
      callCount += 1;
      if (callCount === 1) {
        started();
        await new Promise<void>(resolve => { finishFirst = resolve; });
        return [];
      }
      return [{parents: [target], implementations: []}];
    };
    const token = new vscode.CancellationTokenSource();
    try {
      const pending = provider.provideCodeLenses(document, token.token);
      await entered;
      await updateContent('# heading\n' + content);
      method.selectionRange = new vscode.Range(2, 8, 2, 9);
      finishFirst();
      const lenses = await pending;
      assert.strictEqual(lenses.length, 1);
      assert.deepStrictEqual(lenses[0].range, new vscode.Range(2, 8, 2, 9));
      assert.strictEqual(requests.length, 2);
      assert.strictEqual(requests[1].textDocument.version, document.version);
    } finally {
      token.dispose();
    }
  });

  test('clears cached lenses when analysis finds no lenses', async () => {
    const cls = symbol('Child', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    respond = async () => [{
      parents: [new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1))],
      implementations: [],
    }];
    const token = new vscode.CancellationTokenSource();
    try {
      assert.strictEqual((await provider.provideCodeLenses(document, token.token)).length, 1);
      respond = async () => [{parents: [], implementations: []}];
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), []);
      respond = async () => { throw new ResponseError(LSPErrorCodes.ServerCancelled, 'Rechecking'); };
      assert.deepStrictEqual(await provider.provideCodeLenses(document, token.token), []);
    } finally {
      token.dispose();
    }
  });

  test('refreshes on server invalidation without prematurely canceling an active batch', async () => {
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    const target = Object.assign(
      new vscode.Location(document.uri, new vscode.Range(5, 0, 5, 1)), {name: 'Base.f'},
    );
    let started!: () => void;
    let finish!: (value: Targets[]) => void;
    const entered = new Promise<void>(resolve => { started = resolve; });
    let requestToken: vscode.CancellationToken | undefined;
    respond = async (_, token) => {
      requestToken = token;
      started();
      return new Promise(resolve => { finish = resolve; });
    };
    provider.connectClient(client);
    assert.strictEqual(notifications.size, 1);
    const token = new vscode.CancellationTokenSource();
    const pending = provider.provideCodeLenses(document, token.token);
    await entered;
    const refreshed = new Promise<void>(resolve => {
      const subscription = provider.onDidChangeCodeLenses(() => {
        subscription.dispose(); resolve();
      });
    });
    notifications.get('pyrefly/overrideCodeLens/refresh')!();
    assert.strictEqual(requestToken?.isCancellationRequested, false);
    finish([{parents: [target], implementations: []}]);
    const lenses = await pending;
    assert.strictEqual(lenses.length, 1);
    await refreshed;
    token.dispose();
  });

  test('propagates cancellation and cancels superseded batches', async () => {
    const cls = symbol('C', vscode.SymbolKind.Class, 0);
    cls.children = [symbol('f', vscode.SymbolKind.Method, 1)];
    symbols = [cls];
    for (const cancel of ['token', 'supersede'] as const) {
      let started!: () => void;
      const entered = new Promise<void>(resolve => { started = resolve; });
      let requestToken: vscode.CancellationToken | undefined;
      respond = async (_, token) => {
        requestToken = token;
        started();
        return new Promise(resolve => token.onCancellationRequested(() => resolve([])));
      };
      const token = new vscode.CancellationTokenSource();
      const pending = provider.provideCodeLenses(document, token.token);
      await entered;
      if (cancel === 'token') {
        token.cancel();
      } else {
        respond = async () => [];
        await provider.provideCodeLenses(document, token.token);
      }
      assert.strictEqual(requestToken?.isCancellationRequested, true);
      assert.deepStrictEqual(await pending, []);
      token.dispose();
    }
  });
});
