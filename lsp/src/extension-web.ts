/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * @format
 */

import * as vscode from 'vscode';
import {LanguageClient, LanguageClientOptions} from 'vscode-languageclient/browser';
import {
  CONFIG_FILES, MAX_FILE_BYTES, READ_FILE, SUPPORTED_SCHEMES, ProjectOptions, ReadParams, WorkspaceFile,
} from './web-session';

let client: LanguageClient | undefined;

/** The editor setting applies when the project supplies no Python version. */
function configuredPythonVersion(uri?: vscode.Uri): string {
  return vscode.workspace.getConfiguration('python.pyrefly', uri)
    .get<string>('pythonVersion', '').trim() || '3.12';
}

/** Read only inside the requesting workspace. Never search another root. */
async function readWorkspaceFile(params: ReadParams): Promise<WorkspaceFile | null> {
  const folder = vscode.workspace.workspaceFolders?.find(item =>
    item.uri.toString() === params.rootUri,
  );
  if (!folder) {
    return null;
  }
  const root = folder.uri;
  async function read(filename: string): Promise<WorkspaceFile | null> {
    if (filename.includes('\\') ||
        filename.split('/').some(part => part === '' || part === '..' || part === '.')) {
      throw new Error('Invalid workspace file path: ' + filename);
    }
    const uri = vscode.Uri.joinPath(root, ...filename.split('/'));
    try {
      const data = await vscode.workspace.fs.readFile(uri);
      if (data.byteLength > MAX_FILE_BYTES) {
        throw new Error('Pyrefly web supports files up to 1 MiB: ' + uri.toString());
      }
      return {uri: uri.toString(), filename, content: new TextDecoder().decode(data)};
    } catch (error) {
      if (!(error instanceof vscode.FileSystemError) || !['FileNotFound', 'FileNotADirectory'].includes(error.code)) {
        throw error;
      }
      return null;
    }
  }
  // Probe one group at a time. Lookup order, not response time, selects the file.
  const batchSize = 4;
  for (let i = 0; i < params.filenames.length; i += batchSize) {
    const batch = params.filenames.slice(i, i + batchSize);
    for (const result of await Promise.allSettled(batch.map(read))) {
      if (result.status === 'rejected') { throw result.reason; }
      if (result.value) { return result.value; }
    }
  }
  return null;
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  const outputChannel = vscode.window.createOutputChannel('Pyrefly language server');
  const traceOutputChannel = vscode.window.createOutputChannel('Pyrefly language server trace');
  context.subscriptions.push(outputChannel, traceOutputChannel);
  const wasmUri = vscode.Uri.joinPath(context.extensionUri, 'dist', 'pyrefly_wasm_bg.wasm');
  let wasmBytes: Uint8Array;
  try {
    wasmBytes = await vscode.workspace.fs.readFile(wasmUri);
  } catch (error) {
    const message = 'Cannot read the Pyrefly WASM bundle. Run pyrefly_wasm/build.sh and rebuild the extension.';
    outputChannel.appendLine(message + ' ' + String(error));
    void vscode.window.showErrorMessage(message);
    return;
  }

  const projects: ProjectOptions[] = (vscode.workspace.workspaceFolders ?? []).map(folder => ({
    uri: folder.uri.toString(), pythonVersion: configuredPythonVersion(folder.uri),
  }));

  const watcher = vscode.workspace.createFileSystemWatcher('**/{*.py,*.pyi,' + CONFIG_FILES.join(',') + '}');
  const worker = new Worker(vscode.Uri.joinPath(
    context.extensionUri, 'dist', 'pyrefly-web-worker.js',
  ).toString(true));
  const clientOptions: LanguageClientOptions = {
    documentSelector: Array.from(new Set([
      ...SUPPORTED_SCHEMES, ...projects.map(project => vscode.Uri.parse(project.uri).scheme),
    ])).filter(scheme => scheme !== 'vscode-notebook-cell')
      .map(scheme => ({language: 'python', scheme})),
    outputChannel, traceOutputChannel,
    synchronize: {fileEvents: watcher},
    initializationOptions: {
      wasmBytes, projects, pythonVersion: configuredPythonVersion(),
    },
  };
  client = new LanguageClient('pyrefly', 'Pyrefly language server', clientOptions, worker);
  client.onRequest(READ_FILE, readWorkspaceFile);
  const activeClient = client;
  context.subscriptions.push(watcher, {
    dispose: () => {
      void activeClient.stop().finally(() => worker.terminate());
    },
  });
  await activeClient.start();
}

export async function deactivate(): Promise<void> {
  await client?.stop();
}
