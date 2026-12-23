/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * @format
 */

import {Position, Range} from 'vscode-languageserver-protocol';
import {ScalarPosition, ScalarRange, State} from '../wasm/pyrefly_wasm';

export const READ_FILE = 'pyrefly/readWorkspaceFile';
export const SUPPORTED_SCHEMES = ['file', 'vscode-vfs', 'untitled'];
export const CONFIG_FILES = ['pyrefly.toml', 'pyproject.toml', 'mypy.ini', 'pyrightconfig.json'];
const IMPORT_BATCH_SIZE = 8;
export const MAX_FILE_BYTES = 1024 * 1024;

export interface ProjectOptions {
  uri: string;
  pythonVersion: string;
}
export interface ReadParams {
  rootUri: string;
  filenames: string[];
}
export interface WorkspaceFile {
  uri: string;
  filename: string;
  content: string;
}

/** Convert an LSP UTF-16 position to a one-based Unicode-scalar position. */
export function toScalar(position: Position, text: string): ScalarPosition {
  const line = text.split('\n')[position.line] ?? '';
  return {
    lineNumber: position.line + 1,
    column: Array.from(line.slice(0, position.character)).length + 1,
  };
}

/** Convert a one-based Unicode-scalar position to an LSP UTF-16 position. */
export function toLsp(position: ScalarPosition, text: string): Position {
  const line = text.split('\n')[position.lineNumber - 1] ?? '';
  return {
    line: position.lineNumber - 1,
    character: Array.from(line).slice(0, position.column - 1).join('').length,
  };
}

export function toLspRange(range: ScalarRange, text: string): Range {
  return {
    start: toLsp({lineNumber: range.startLineNumber, column: range.startColumn}, text),
    end: toLsp({lineNumber: range.endLineNumber, column: range.endColumn}, text),
  };
}

/** Match URI authority and directory boundaries before computing relative names. */
export function relativeFilename(root: string, uri: string): string | undefined {
  const base = new URL(root);
  const resource = new URL(uri);
  const prefix = decodeURIComponent(base.pathname).replace(/\/$/, '') + '/';
  const path = decodeURIComponent(resource.pathname);
  if (base.protocol !== resource.protocol || base.host !== resource.host ||
      !path.startsWith(prefix)) {
    return undefined;
  }
  const name = path.slice(prefix.length);
  return name && !name.split('/').includes('..') ? name : undefined;
}

export function fileUri(root: string, filename: string): string {
  return root.replace(/\/$/, '') + '/' +
    filename.split('/').map(encodeURIComponent).join('/');
}

/** One WASM state and import cache belong to exactly one workspace. */
export class WebSession {
  readonly files = new Map<string, string>();
  readonly uris = new Map<string, string>();
  readonly opened = new Set<string>();
  private readonly reads = new Map<string, {filenames: string[]; loaded?: string}>();
  private readonly configs = new Set(CONFIG_FILES);
  private readonly changes = new Map<string, string | null>();
  private readonly sizes = new Map<string, number>();
  private total = 0;
  private revision = 0;

  constructor(
    readonly options: ProjectOptions,
    readonly state: State,
    private readonly read: (params: ReadParams) => Promise<WorkspaceFile | null>,
    private readonly warn: (message: string) => void,
  ) {}

  setFile(name: string, text: string, uri: string): void {
    const size = new TextEncoder().encode(text).length;
    const total = this.total - (this.sizes.get(name) ?? 0) + size;
    if (size > MAX_FILE_BYTES) {
      throw new Error('Pyrefly web supports files up to 1 MiB: ' + name);
    }
    if ((!this.files.has(name) && this.files.size >= 1000) || total > 10 * 1024 * 1024) {
      throw new Error('Pyrefly web supports at most 1000 files and 10 MiB per workspace.');
    }
    this.sizes.set(name, size);
    this.total = total;
    this.files.set(name, text);
    this.uris.set(name, uri);
    this.changes.set(name, text);
  }

  remove(name: string): void {
    if (this.files.delete(name)) {
      this.total -= this.sizes.get(name)!;
      this.sizes.delete(name);
      this.uris.delete(name);
      this.changes.set(name, null);
    }
  }

  /** Rust supplies the ordered paths. A read failure must not block diagnostics. */
  async rebuild(): Promise<void> {
    const revision = this.revision;
    if (this.options.uri) {
      await Promise.all(Array.from(this.configs, async name => {
        try {
          const file = await this.read({rootUri: this.options.uri, filenames: [name]});
          if (revision !== this.revision) { return; }
          if (file) {
            this.setFile(name, file.content, file.uri);
          } else {
            this.remove(name);
          }
          this.configs.delete(name);
        } catch (error) {
          // Keep the last valid input and retry on the next edit.
          this.warn(String(error));
        }
      }));
      if (revision !== this.revision) { return; }
    }
    const attempted = new Set<string>();
    for (;;) {
      if (this.changes.size) {
        this.state.updateWebFiles(Object.fromEntries(this.changes));
        this.changes.clear();
      }
      if (!this.options.uri) { return; }
      const requests = this.state.pendingImports().filter(([key]) =>
        key && !this.reads.has(key) && !attempted.has(key),
      );
      for (let i = 0; i < requests.length; i += IMPORT_BATCH_SIZE) {
        const batch = requests.slice(i, i + IMPORT_BATCH_SIZE);
        await Promise.all(batch.map(async filenames => {
          const key = filenames[0];
          attempted.add(key);
          try {
            const file = await this.read({rootUri: this.options.uri, filenames});
            if (revision !== this.revision) { return; }
            if (file && !this.opened.has(file.filename)) {
              this.setFile(file.filename, file.content, file.uri);
            }
            this.reads.set(key, {filenames, loaded: file?.filename});
          } catch (error) {
            this.warn(String(error));
          }
        }));
        if (revision !== this.revision) { return; }
      }
      if (!this.changes.size) { return; }
    }
  }

  /** Only a configuration change can change all the lookup paths at once. */
  invalidate(filename: string): void {
    if (this.opened.has(filename)) { return; }
    this.revision++;
    const config = CONFIG_FILES.includes(filename);
    if (config) {
      this.configs.add(filename);
    } else {
      this.remove(filename);
    }
    for (const [key, entry] of this.reads) {
      if (config || entry.filenames.includes(filename)) {
        this.reads.delete(key);
        if (entry.loaded && !this.opened.has(entry.loaded)) { this.remove(entry.loaded); }
      }
    }
  }
}
