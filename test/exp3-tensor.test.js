'use strict';
// EXP3 (wave18, 18 Nov 2026): Tensor Viewer wiring of the CONV6 pattern (shared license module). PRO and lock marks in
// the Pro tools row and the status bar / title bar tool pick; the local count of opened files on each viewer open;
// the Pro panel's buttons (tag _panel_tensor) and maker note. No network, no VS Code.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const root = path.join(__dirname, '..');
const IDX = require(path.join(root, 'src/license', 'index.js'));
const R = require(path.join(root, 'src/license', 'reach1.js'));
const host = require(path.join(root, 'src/reach1Host.js'));
const P = require(path.join(root, 'src/pro/index.js'));
const src = (f) => fs.readFileSync(path.join(root, f), 'utf8');
// The panel buttons in the order the module gives them (first ones), and the button that opens the card link.
const PANEL_FIRST = ['Pay USD 19 by card', 'Pay with GitHub Sponsors (USD 19 once)', 'See details'];
const PRODUCT = 'NumPy Viewer';
const PREFIX = 'tensorViewer';
const SPONSORS_BUTTON = 'Pay with GitHub Sponsors (USD 19 once)';
const CARD_BUTTON = 'Pay USD 19 by card';

class EventEmitter { constructor() { this.fns = []; this.event = (fn) => { this.fns.push(fn); return { dispose() {} }; }; } fire(v) { this.fns.forEach((f) => f(v)); } dispose() {} }
function fakeEnv(answer) {
  const store = new Map();
  const log = { opened: [], modal: [] };
  const context = { subscriptions: [], globalState: { get: (k) => store.get(k), update: async (k, v) => { store.set(k, v); } }, secrets: { get: async () => undefined, store: async () => {}, delete: async () => {}, onDidChange: () => ({ dispose() {} }) } };
  const vscode = {
    EventEmitter,
    Uri: { parse: (s) => ({ s, toString: () => s }) },
    env: { language: 'en', openExternal: async (u) => { log.opened.push(u.s); return true; } },
    window: {
      state: { focused: true }, onDidChangeWindowState: () => ({ dispose() {} }), setStatusBarMessage() {},
      showInformationMessage: async (msg, o, ...b) => { if (o && o.modal) { log.modal.push({ msg, detail: o.detail, b }); return answer; } return undefined; },
      showWarningMessage: async () => undefined, showErrorMessage: async () => undefined,
    },
    workspace: { getConfiguration: () => ({ get: (k, d) => d }) },
    commands: { registerCommand: () => ({ dispose() {} }), executeCommand: async () => undefined },
  };
  return { store, context, vscode, log };
}
const stubRail = () => ({ id: 'github-sponsors', ready: Promise.resolve(), isPro: () => false, unlock: async () => ({ pro: false }), refresh: async () => false, remove: async () => {}, state: () => null, onDidChange: () => ({ dispose() {} }) });

test('EXP3 tensor: the row style carries the PRO and lock marks', () => {
  assert.match(IDX.MODULE_VERSION, /^2026-11-(1[789]|2[01])\./);
  const css = host.style('n');
  assert.ok(css.includes('.zovo-reach1-pro') && css.includes('.zovo-reach1-lock'));
  const html = R.renderToolbarRow({ tools: [{ id: 'scan', title: 'Scan Tensors for NaN, Inf and Zeros', command: 'tensorViewer.zovoPro.scan' }, { id: 'compare', title: 'Compare Two Checkpoints', command: 'tensorViewer.zovoPro.compare' }], tries: { scan: 0, compare: 1 }, commandPrefix: 'tensorViewer' });
  assert.strictEqual((html.match(/zovo-reach1-pro/g) || []).length, 2);
  assert.strictEqual((html.match(/class="zovo-reach1-lock"/g) || []).length, 1);
});

test('EXP3 tensor: the viewer counts each opened file (local count, nothing shown); the tool pick marks the rows', () => {
  const e = src('src/extension.js');
  const at = e.indexOf('async resolveCustomEditor(document, panel)');
  const body = e.slice(at, e.indexOf('panel.webview.html = buildHtml(', at));
  assert.match(body, /proHost\.pro\.license\.noteOpen\(uri\)/);
  assert.match(src('src/pro/index.js'), /productName = 'NumPy Viewer'/);
  assert.match(src('src/reach1Host.js'), /reach1\.pickItem\(\{ label: t\.title, description: pro \? '' : reach1\.triesLabel\(triesOf\(t\)\), tool: t \}, pro \? undefined : triesOf\(t\)\)/);
});

test('EXP3 tensor: the real Pro panel: buttons, _panel_tensor card link, maker note and the open count', async () => {
  const f = fakeEnv(CARD_BUTTON);
  const lic = IDX.createLicense({ vscode: f.vscode, context: f.context, sku: P.SKU, name: 'Zovo', product: 'NumPy Viewer', commandPrefix: 'tensorViewer', cardBuyUrl: 'https://license.zovo.one/buy/zovo-pro', listing: 'tensor', rails: [stubRail()], sharedFile: '' });
  const pro = P.createPro({ vscode: f.vscode, context: f.context, license: lic });
  lic.noteOpen('file:///w/a.npy'); lic.noteOpen('file:///w/b.safetensors'); lic.noteOpen('file:///w/a.npy');
  assert.strictEqual(f.log.modal.length + f.log.opened.length, 0, 'nothing on open');
  assert.strictEqual(await pro.allowed('scan'), true, 'the free try runs with no panel');
  assert.strictEqual(f.log.modal.length, 0);
  f.store.set(P.TRIAL_KEY, { scan: 1 });
  assert.strictEqual(await pro.allowed('scan'), false);
  assert.strictEqual(f.log.modal.length, 1);
  assert.deepStrictEqual(f.log.modal[0].b.slice(0, PANEL_FIRST.length), PANEL_FIRST);
  assert.match(f.log.modal[0].detail, /Free features stay free\. USD 19 once funds the Pro tools\. You opened 2 files with NumPy Viewer\. Only this computer keeps that count\./);
  assert.strictEqual(f.log.opened.length, 1);
  assert.match(f.log.opened[0], /^https:\/\/license\.zovo\.one\/pay\/zovo-pro\?client_reference_id=[0-9a-f-]{36}_panel_tensor_vscode$/);
  // SPON1: the first button, Pay with GitHub Sponsors, opens the license Worker /gh/ link with the panel tag
  const h = fakeEnv(SPONSORS_BUTTON);
  const lic3 = IDX.createLicense({ vscode: h.vscode, context: h.context, sku: P.SKU, name: 'Zovo', product: PRODUCT, commandPrefix: PREFIX, cardBuyUrl: 'https://license.zovo.one/buy/zovo-pro', listing: 'tensor', rails: [stubRail()], sharedFile: '' });
  const pro3 = P.createPro({ vscode: h.vscode, context: h.context, license: lic3 });
  h.store.set(P.TRIAL_KEY, { scan: 1 });
  await pro3.allowed('scan');
  assert.strictEqual(h.log.opened.length, 1);
  assert.match(h.log.opened[0], /^https:\/\/license\.zovo\.one\/gh\/zovo-pro\?client_reference_id=[0-9a-f-]{36}_panel_tensor_vscode(&lang=en)?$/);
  assert.doesNotMatch(h.log.opened[0], /stripe\.com|github\.com/);
  const g = fakeEnv('See details');
  const lic2 = IDX.createLicense({ vscode: g.vscode, context: g.context, sku: P.SKU, name: 'Zovo', product: 'NumPy Viewer', commandPrefix: 'tensorViewer', cardBuyUrl: 'https://license.zovo.one/buy/zovo-pro', listing: 'tensor', rails: [stubRail()], sharedFile: '' });
  const pro2 = P.createPro({ vscode: g.vscode, context: g.context, license: lic2 });
  g.store.set(P.TRIAL_KEY, { scan: 1 });
  await pro2.allowed('scan');
  assert.match(g.log.opened[0], /^https:\/\/license\.zovo\.one\/buy\/zovo-pro\?client_reference_id=[0-9a-f-]{36}_panel_tensor_vscode&lang=en$/);
});
