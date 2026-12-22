/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

const esbuild = require('esbuild');
const fs = require('fs');
const path = require('path');
const {createHash} = require('crypto');

const production = process.argv.includes('--production');
const watch = process.argv.includes('--watch');
const webOnly = process.argv.includes('--web-only');
const webRoot = path.resolve(__dirname, 'dist/web');
const webDist = path.join(webRoot, 'dist');

async function main() {
  const nodeEntryPoints = production
    ? ['src/extension.ts']
    : ['src/test/**/*.test.ts', 'src/extension.ts'];
  const webEntryPoints = production
    ? ['src/extension-web.ts']
    : ['src/extension-web.ts', 'src/web-test/suite.ts'];
  if (webOnly) {
    // Stage a browser-only manifest so vsce needs neither a desktop entry point
    // nor the desktop prepublish hook. Native packages exclude this directory.
    const manifest = require('./package.json');
    delete manifest.main;
    delete manifest.scripts;
    delete manifest.extensionKind;
    delete manifest.enabledApiProposals;
    manifest.browser = './dist/extension-web';
    fs.mkdirSync(webRoot, {recursive: true});
    fs.writeFileSync(path.join(webRoot, 'package.json'), JSON.stringify(manifest, null, 2));
    fs.writeFileSync(path.join(webRoot, '.vscodeignore'), '**/*.map\ndist/web-test/**\n');
    for (const name of ['README.md', 'LICENSE', 'images']) {
      fs.cpSync(name, path.join(webRoot, name), {recursive: true});
    }
  }

  const common = {
    bundle: true,
    minify: production,
    sourcemap: !production,
    sourcesContent: false,
    external: ['vscode'],
    logLevel: 'warning',
    plugins: [esbuildProblemMatcherPlugin],
  };
  const builds = webOnly ? [{
    ...common,
    entryPoints: webEntryPoints,
    format: 'cjs',
    platform: 'browser',
    outdir: webDist,
  }, {
    ...common,
    entryPoints: ['src/pyrefly-web-worker.ts'],
    format: 'iife',
    platform: 'browser',
    define: {'import.meta.url': 'self.location.href'},
    outfile: path.join(webDist, 'pyrefly-web-worker.js'),
    plugins: [wasmInputsPlugin, esbuildProblemMatcherPlugin],
  }] : [{
    ...common,
    entryPoints: nodeEntryPoints,
    format: 'cjs',
    platform: 'node',
    outdir: 'dist',
  }];

  await Promise.all(builds.map(async options => {
    if (watch) {
      const ctx = await esbuild.context(options);
      await ctx.watch();
    } else {
      await esbuild.build(options);
    }
  }));
}

/**
 * @type {import('esbuild').Plugin}
 */
const esbuildProblemMatcherPlugin = {
  name: 'esbuild-problem-matcher',

  setup(build) {
    build.onStart(() => {
      console.log('[watch] build started');
    });
    build.onEnd(result => {
      result.errors.forEach(({ text, location }) => {
        console.error(`✘ [ERROR] ${text}`);
        if (location == null) return;
        console.error(`    ${location.file}:${location.line}:${location.column}:`);
      });
      console.log('[watch] build finished');
    });
  }
};

const wasmInputsPlugin = {
  name: 'wasm-inputs',
  setup(build) {
    const inputDir = path.resolve(__dirname, '../pyrefly_wasm/target');
    const js = path.join(inputDir, 'pyrefly_wasm.js');
    const wasm = path.join(inputDir, 'pyrefly_wasm_bg.wasm');
    const manifestPath = path.join(inputDir, 'web-manifest.json');
    let glue;
    build.onStart(() => {
      for (const file of [js, wasm, manifestPath]) {
        if (!fs.existsSync(file)) {
          throw new Error('Missing WASM build input: ' + file +
            '. Run bash pyrefly_wasm/build.sh before building the extension.');
        }
      }
      const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
      const inputs = new Map([js, wasm].map(file => [file, fs.readFileSync(file)]));
      for (const file of [js, wasm]) {
        const hash = createHash('sha256').update(inputs.get(file)).digest('hex');
        if (hash !== manifest[path.basename(file)]) {
          throw new Error('WASM inputs do not match. Wait for pyrefly_wasm/build.sh to finish.');
        }
      }
      glue = inputs.get(js).toString('utf8');
      fs.mkdirSync(webDist, {recursive: true});
      fs.writeFileSync(path.join(webDist, 'pyrefly_wasm_bg.wasm'), inputs.get(wasm));
    });
    build.onResolve({filter: /wasm\/pyrefly_wasm$/}, () => ({path: js}));
    build.onLoad({filter: /pyrefly_wasm\.js$/}, () => {
      if (glue === undefined) {
        throw new Error('WASM inputs must pass validation before bundling.');
      }
      return {contents: glue, loader: 'js', watchFiles: [js, wasm, manifestPath]};
    });
    build.onEnd(result => {
      if (result.errors.length) { return; }
      const manifest = {};
      for (const name of ['pyrefly-web-worker.js', 'pyrefly_wasm_bg.wasm']) {
        manifest[name] = createHash('sha256')
          .update(fs.readFileSync(path.join(webDist, name))).digest('hex');
      }
      fs.writeFileSync(path.join(webDist, 'web-manifest.json'), JSON.stringify(manifest));
    });
  },
};

main().catch(e => {
  console.error(e);
  process.exit(1);
});
