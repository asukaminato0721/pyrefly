/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * @format
 */

import * as path from 'path';
import * as vscode from 'vscode';
import {LanguageClient, Location, LSPErrorCodes, ResponseError} from 'vscode-languageclient/node';

const MAX_METHOD_SYMBOLS = 200;
const REFRESH_DELAY_MS = 150;
const MAX_SERVER_RETRIES = 3;
const REFRESH_METHOD = 'pyrefly/overrideCodeLens/refresh';

type NamedLocation = Location & {name?: string};

type NavigationTarget = {
  name: string;
  uri: vscode.Uri;
  range: vscode.Range;
};

function codeLensDisabled(document: vscode.TextDocument): boolean {
  return vscode.workspace
    .getConfiguration('python.pyrefly', document.uri)
    .get<Record<string, boolean>>('disabledLanguageServices', {})
    .codeLens === true;
}

function hasHierarchicalSymbols(
  symbols: vscode.DocumentSymbol[] | vscode.SymbolInformation[] | undefined,
): symbols is vscode.DocumentSymbol[] {
  return symbols !== undefined && (symbols.length === 0 || 'children' in symbols[0]);
}

function collectMethodRanges(
  symbols: readonly vscode.DocumentSymbol[],
  inClass = false,
): vscode.Range[] {
  const methods: vscode.Range[] = [];
  for (const symbol of symbols) {
    if (symbol.kind === vscode.SymbolKind.Method && inClass) {
      methods.push(symbol.selectionRange);
    } else {
      methods.push(
        ...collectMethodRanges(
          symbol.children,
          inClass || symbol.kind === vscode.SymbolKind.Class,
        ),
      );
    }
  }
  return methods;
}

function isRetryableError(error: unknown): boolean {
  return (
    error instanceof vscode.CancellationError ||
    (error instanceof ResponseError &&
      [
        LSPErrorCodes.RequestCancelled,
        LSPErrorCodes.ServerCancelled,
        LSPErrorCodes.ContentModified,
      ].includes(error.code))
  );
}

function waitWithCancellation(
  ms: number,
  token: vscode.CancellationToken,
): Promise<void> {
  if (token.isCancellationRequested) {
    return Promise.resolve();
  }
  return new Promise(resolve => {
    const subscription = token.onCancellationRequested(() => {
      clearTimeout(timer);
      subscription.dispose();
      resolve();
    });
    const timer = setTimeout(() => {
      subscription.dispose();
      resolve();
    }, ms);
  });
}

function singleTargetCommand(target: NavigationTarget): vscode.Command {
  return {
    title: '',
    command: 'pyrefly.navigateToOverrideTarget',
    arguments: [target],
  };
}

function multiTargetCommand(targets: NavigationTarget[]): vscode.Command {
  return {
    title: '',
    command: 'pyrefly.showOverrideTargets',
    arguments: [targets],
  };
}

function overrideLensTitle(targets: readonly NavigationTarget[]): string {
  return targets.length === 1
    ? `$(arrow-up) Overrides ${targets[0].name}`
    : `$(arrow-up) Overrides ${targets.length} parents`;
}

function implementationLensTitle(targets: readonly NavigationTarget[]): string {
  return targets.length === 1
    ? `$(arrow-down) Implemented by ${targets[0].name}`
    : `$(arrow-down) ${targets.length} implementations`;
}

export class OverrideCodeLensProvider implements vscode.CodeLensProvider {
  private readonly requests = new Map<string, vscode.CancellationTokenSource>();
  private cachedLenses = new WeakMap<vscode.TextDocument, {
    version: number;
    lenses: vscode.CodeLens[];
  }>();
  private readonly documentChangeSubscription: vscode.Disposable;
  private refreshTimer: ReturnType<typeof setTimeout> | undefined;
  private refreshSubscription: vscode.Disposable | undefined;

  private readonly onDidChangeEmitter = new vscode.EventEmitter<void>();

  public readonly onDidChangeCodeLenses = this.onDidChangeEmitter.event;

  public constructor(private readonly getClient: () => LanguageClient) {
    this.documentChangeSubscription = vscode.workspace.onDidChangeTextDocument(event => {
      const cached = this.cachedLenses.get(event.document);
      if (cached === undefined) {
        return;
      }
      if (event.contentChanges.length === 0) {
        if (cached.version !== event.document.version) {
          this.cachedLenses.set(event.document, {
            version: event.document.version,
            lenses: cached.lenses,
          });
        }
        return;
      }
      // Each change uses positions from before the edit. Apply later changes first.
      let lenses = cached.lenses;
      const changes = [...event.contentChanges].sort((a, b) => b.rangeOffset - a.rangeOffset);
      for (const change of changes) {
        const lines = change.text.split(/\r\n|\r|\n/);
        const lineDelta = lines.length - 1 - (change.range.end.line - change.range.start.line);
        const characterDelta = (lines.length === 1 ? change.range.start.character : 0)
          + lines[lines.length - 1].length - change.range.end.character;
        lenses = lenses.flatMap(lens => {
          if (change.range.end.isBeforeOrEqual(lens.range.start)) {
            const translate = (position: vscode.Position) => position.translate(
              lineDelta, position.line === change.range.end.line ? characterDelta : 0,
            );
            return [new vscode.CodeLens(
              new vscode.Range(translate(lens.range.start), translate(lens.range.end)),
              lens.command,
            )];
          }
          // An edit inside the method name makes the cached lens unsafe to reuse.
          return lens.range.end.isBeforeOrEqual(change.range.start) ? [lens] : [];
        });
      }
      this.cachedLenses.set(event.document, {version: event.document.version, lenses});
    });
  }

  public connectClient(client: LanguageClient): void {
    this.refreshSubscription?.dispose();
    this.refreshSubscription = client.onNotification(REFRESH_METHOD, () => this.refresh());
    for (const request of this.requests.values()) {
      request.cancel();
    }
    this.cachedLenses = new WeakMap();
    this.refresh();
  }

  public refresh(): void {
    // Do not cancel in-flight requests while VS Code's own token is still active:
    // resolving early while VS Code expects a result would replace displayed lenses
    // with cached (possibly empty) lenses. VS Code cancels the previous token itself
    // once onDidChangeCodeLenses triggers a fresh request.
    this.scheduleRefresh();
  }

  private scheduleRefresh(): void {
    if (this.refreshTimer !== undefined) {
      clearTimeout(this.refreshTimer);
    }
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = undefined;
      this.onDidChangeEmitter.fire();
    }, REFRESH_DELAY_MS);
  }

  public dispose(): void {
    for (const request of this.requests.values()) {
      request.cancel();
      request.dispose();
    }
    this.requests.clear();
    this.documentChangeSubscription.dispose();
    this.cachedLenses = new WeakMap();
    this.refreshSubscription?.dispose();
    if (this.refreshTimer !== undefined) {
      clearTimeout(this.refreshTimer);
    }
    this.onDidChangeEmitter.dispose();
  }

  private getCachedLenses(document: vscode.TextDocument): vscode.CodeLens[] {
    // Cached ranges are valid only for the document version that produced them.
    const cached = this.cachedLenses.get(document);
    return cached?.version === document.version ? cached.lenses : [];
  }

  public async provideCodeLenses(
    document: vscode.TextDocument,
    token: vscode.CancellationToken,
  ): Promise<vscode.CodeLens[]> {
    if (document.languageId !== 'python' || codeLensDisabled(document)) {
      return [];
    }

    const key = document.uri.toString();
    this.requests.get(key)?.cancel();
    const cancellation = new vscode.CancellationTokenSource();
    this.requests.set(key, cancellation);
    const subscription = token.onCancellationRequested(() => cancellation.cancel());
    if (token.isCancellationRequested) {
      cancellation.cancel();
    }
    const requestToken = cancellation.token;
    try {
      for (let attempt = 0; attempt <= MAX_SERVER_RETRIES; attempt += 1) {
        if (requestToken.isCancellationRequested) {
          return this.getCachedLenses(document);
        }
        const version = document.version;
        try {
          const rootSymbolsResult =
            (await vscode.commands.executeCommand<
              vscode.DocumentSymbol[] | vscode.SymbolInformation[]
            >(
              'vscode.executeDocumentSymbolProvider',
              document.uri,
            )) ?? [];
          if (requestToken.isCancellationRequested) {
            return this.getCachedLenses(document);
          }
          if (document.version !== version) {
            continue;
          }
          if (!hasHierarchicalSymbols(rootSymbolsResult) || rootSymbolsResult.length === 0) {
            this.cachedLenses.delete(document);
            return [];
          }

          const methodRanges = collectMethodRanges(rootSymbolsResult);
          if (methodRanges.length === 0 || methodRanges.length > MAX_METHOD_SYMBOLS) {
            this.cachedLenses.delete(document);
            return [];
          }
          const client = this.getClient();
          const result = await client.sendRequest<
            {parents: NamedLocation[]; implementations: NamedLocation[]}[]
          >(
            'pyrefly/textDocument/overrideCodeLens',
            {
              textDocument:
                client.code2ProtocolConverter.asVersionedTextDocumentIdentifier(document),
              refreshSupport: true,
              ranges: methodRanges.map(range =>
                client.code2ProtocolConverter.asRange(range),
              ),
            },
            requestToken,
          );
          if (requestToken.isCancellationRequested) {
            return this.getCachedLenses(document);
          }
          if (document.version !== version) {
            continue;
          }
          const toTarget = (location: NamedLocation): NavigationTarget => {
            const target = client.protocol2CodeConverter.asLocation(location);
            return {
              name: location.name ??
                `${path.basename(target.uri.fsPath)}:${target.range.start.line + 1}`,
              uri: target.uri,
              range: target.range,
            };
          };
          const lenses = result.flatMap((targets, i) => {
            const methodLenses: vscode.CodeLens[] = [];
            for (const [locations, title] of [
              [targets.parents, overrideLensTitle],
              [targets.implementations, implementationLensTitle],
            ] as const) {
              if (locations.length === 0) {
                continue;
              }
              const navigationTargets = locations.map(toTarget);
              const command =
                navigationTargets.length === 1
                  ? singleTargetCommand(navigationTargets[0])
                  : multiTargetCommand(navigationTargets);
              command.title = title(navigationTargets);
              methodLenses.push(new vscode.CodeLens(methodRanges[i], command));
            }
            return methodLenses;
          });
          this.cachedLenses.set(document, {version, lenses});
          return lenses;
        } catch (error) {
          if (requestToken.isCancellationRequested) {
            return this.getCachedLenses(document);
          }
          if (document.version !== version) {
            continue;
          }
          if (isRetryableError(error)) {
            if (attempt < MAX_SERVER_RETRIES) {
              await waitWithCancellation(REFRESH_DELAY_MS, requestToken);
              continue;
            }
            return this.getCachedLenses(document);
          }
          throw error;
        }
      }
      return this.getCachedLenses(document);
    } finally {
      subscription.dispose();
      cancellation.dispose();
      if (this.requests.get(key) === cancellation) {
        this.requests.delete(key);
      }
    }
  }
}

export async function navigateToOverrideTarget(
  target: NavigationTarget,
): Promise<void> {
  const document = await vscode.workspace.openTextDocument(target.uri);
  const editor = await vscode.window.showTextDocument(document);
  editor.selection = new vscode.Selection(target.range.start, target.range.start);
  editor.revealRange(target.range, vscode.TextEditorRevealType.InCenter);
}

export async function showOverrideTargets(
  targets: NavigationTarget[],
): Promise<void> {
  if (targets.length === 0) {
    return;
  }
  if (targets.length === 1) {
    await navigateToOverrideTarget(targets[0]);
    return;
  }

  const pickedTarget = await vscode.window.showQuickPick(
    targets.map(target => ({
      label: target.name,
      description: path.basename(target.uri.fsPath),
      target,
    })),
    {placeHolder: 'Select a parent or implementation to navigate to'},
  );
  if (pickedTarget) {
    await navigateToOverrideTarget(pickedTarget.target);
  }
}
