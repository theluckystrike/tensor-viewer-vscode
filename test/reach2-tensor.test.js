'use strict';
// REACH2 (0.6.17): each Pro tool where the user acts. The Pro tools row (toolbar), the Explorer right-click entry
// "Zovo Pro: <tool>", one Command Palette entry "<tool> (Pro, 1 free try)", and the quiet "Also: <tool> (1 free try)"
// line in the row right after a related free action. Every place runs the same tool command. Nothing on open.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');

const root = path.join(__dirname, '..');
const host = require(path.join(root, 'src', 'reach1Host.js'));
const { PREFIX, TOOLS } = require(path.join(root, 'src', 'reach1Tools.js'));
const pkg = require(path.join(root, 'package.json'));
const EXT = fs.readFileSync(path.join(root, 'src', 'extension.js'), 'utf8');

function setup({ left = () => 1, pro = false } = {}) {
  const log = [];
  const registry = new Map();
  const vscode = {
    Uri: { parse: (s) => ({ scheme: s.split(':')[0], path: s.replace(/^[a-z]+:\/\/[^/]*/, ''), toString: () => s }) },
    window: {},
    commands: { registerCommand: (id, fn) => { registry.set(id, fn); return { dispose() {} }; }, executeCommand: async (id, ...args) => { log.push({ id, args, surface: host.currentSurface() }); return true; } },
  };
  const r = host.createReach1({ vscode, context: { subscriptions: [] }, prefix: PREFIX, tools: TOOLS, triesLeft: left, isPro: () => pro });
  r.register();
  return { r, registry, log };
}
const panel = () => { const sent = []; return { sent, webview: { postMessage: (m) => { sent.push(m); return Promise.resolve(true); } }, onDidDispose() {} }; };
const U = 'file:///w/model.safetensors';

test('REACH2 palette: one entry per Pro tool, "<tool> (Pro, 1 free try)"; Explorer entries for every tool', () => {
  const pal = pkg.contributes.menus.commandPalette;
  const shown = (id) => { const m = pal.find((x) => x.command === id); return !m || m.when !== 'false'; };
  const ex = pkg.contributes.menus['explorer/context'];
  for (const t of TOOLS) {
    const c = pkg.contributes.commands.find((x) => x.command === t.view);
    assert.strictEqual(c.title, `${t.title} (Pro, 1 free try)`, t.id);
    assert.ok(shown(t.view), t.id);
    assert.ok(!shown(`${PREFIX}.zovoPro.${t.id}`), `${t.id}: its row/Explorer twin is hidden in the palette`);
    assert.ok(ex.some((m) => m.command === `${PREFIX}.zovoPro.${t.id}`), `${t.id}: Explorer entry`);
  }
});

test('REACH2 Also line: none on open; after a free action one link that runs the same tool command (surface also)', async () => {
  const { r, registry, log } = setup();
  const p = panel();
  assert.ok(!/zovo-reach2-also|Also:/.test(r.slot(p, U)), 'nothing on open');
  assert.strictEqual(r.also('scan', U), true);
  const html = p.sent.at(-1).html;
  const m = /<div class="zovo-reach2-also"><a href="command:tensorViewer\.zovoPro\.scan\?([^"]+)"[^>]*>Also: Scan Tensors for NaN, Inf and Zeros \(1 free try\)<\/a><\/div><\/nav>$/.exec(html);
  assert.ok(m, html.slice(-300));
  const args = JSON.parse(decodeURIComponent(m[1]));
  assert.deepStrictEqual(args, [{ surface: 'also', uri: U }]);
  await registry.get('tensorViewer.zovoPro.scan')(args[0]);
  assert.strictEqual(log.at(-1).id, 'tensorViewer.scanTensors');
  assert.strictEqual(log.at(-1).surface, 'also');
  assert.strictEqual(r.alsoNote, null);
  const s2 = setup({ left: () => 0 });
  s2.r.slot(panel(), U);
  s2.r.also('edit', U);
  assert.match(s2.r.rowHtml(U), />Also: Save Edited Copy \(Pro\)</);
  assert.strictEqual(setup({ pro: true }).r.rowHtml(U), '');
});

test('REACH2 Also line: which free action names which tool (extension wiring)', () => {
  assert.match(EXT, /if \(reach\) reach\.also\('scan', uri\); \/\/ REACH2: after a free copy of values/);
  assert.match(EXT, /if \(r\.ok && reach\) reach\.also\('edit', uri\); \/\/ REACH2: after a free export of a tensor/);
  assert.match(EXT, /if \(reach\) reach\.also\('summary', uri\); \/\/ REACH2: after a free copy of a name or shape/);
  assert.match(EXT, /await sendModel\(true\);\n      if \(reach\) reach\.also\('compare', uri\); \/\/ REACH2: after the free reload of a rewritten checkpoint/);
  const ids = new Set([...EXT.matchAll(/reach\.also\('([a-z]+)', uri\)/g)].map((x) => x[1]));
  for (const t of TOOLS) assert.ok(ids.has(t.id), `${t.id} has an Also line`);
});

test('REACH2 rating: policy reach2', () => {
  assert.match(EXT, /createRatingPrompt\(\{[^}]*policy: 'reach2'[^}]*\}\)/);
});
