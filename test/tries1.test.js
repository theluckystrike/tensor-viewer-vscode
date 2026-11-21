'use strict';
// TRIES1 (15 Nov 2026, owner decision): 1 free try per Pro tool (was 3). The first use of each Pro tool runs in full,
// the next use opens the Pro panel (only after the user's click). Users who used 1 to 3 tries under the old limit see
// the Pro panel on their next use. A key or Pro is never touched by the counter.
const test = require('node:test');
const assert = require('node:assert');
const path = require('path');
const { createPro, FEATURES, TRIAL_USES, TRIAL_KEY } = require(path.join(__dirname, '..', 'src', 'pro'));
const lic = require(path.join(__dirname, '..', 'src', 'license'));

function fakes({ used, pro = false } = {}) {
  const store = new Map();
  if (used) store.set(TRIAL_KEY, used);
  const status = [];
  const asked = [];
  const vscode = {
    EventEmitter: class { constructor() { this.l = []; this.event = (f) => { this.l.push(f); return { dispose() {} }; }; } fire(v) { this.l.forEach((f) => f(v)); } dispose() {} },
    window: { setStatusBarMessage: (m) => { status.push(m); } },
    commands: { executeCommand: async () => {} },
  };
  const context = { subscriptions: [], globalState: { get: (k) => store.get(k), update: async (k, v) => { store.set(k, v); } } };
  const state = { pro };
  const license = {
    isPro: () => state.pro, ready: Promise.resolve(), refresh() {}, handleUri: () => false, onDidChange() { return { dispose() {} }; },
    requirePro: async (title, detail) => { asked.push({ title, detail }); return false; },
  };
  return { p: createPro({ vscode, context, license }), store, status, asked, state };
}

// a run as the tools do it: allowed() before the inputs, useTrial() when the work starts
async function run(p, f) {
  if (!(await p.allowed(f))) return false;
  await p.useTrial(f);
  return true;
}

test('TRIES1: 1 free try per Pro tool, in the product and in the license module', () => {
  assert.strictEqual(TRIAL_USES, 1);
  assert.strictEqual(TRIAL_KEY, 'tensorViewer.proTrial', 'the counter key is unchanged');
  assert.strictEqual(lic.TRIES_MAX, 1);
  assert.strictEqual(lic.MODULE_VERSION, '2026-11-21.reach2');
  const { p } = fakes();
  assert.deepStrictEqual(p.trials(), Object.fromEntries(Object.keys(FEATURES).map((f) => [f, 1])));
});

test('TRIES1: the first use runs, the second opens the Pro panel with no try counted past the limit', async () => {
  const { p, store, status, asked } = fakes();
  assert.strictEqual(await run(p, 'scan'), true, 'first use runs');
  assert.deepStrictEqual(store.get(TRIAL_KEY), { scan: 1 });
  assert.match(status.at(-1), /^NumPy Viewer: you used the free try of scan all tensors on this computer, 0 left\.$/);
  assert.strictEqual(asked.length, 0, 'no panel on the first use');
  assert.strictEqual(await run(p, 'scan'), false, 'second use does not run');
  assert.strictEqual(asked.length, 1, 'the Pro panel');
  assert.strictEqual(asked[0].title, 'Scan all tensors');
  assert.strictEqual(asked[0].detail.triesUsed, 1);
  assert.strictEqual(asked[0].detail.toolId, 'scan');
  assert.deepStrictEqual(store.get(TRIAL_KEY), { scan: 1 }, 'no try counted past the limit');
  assert.strictEqual(p.trialLeft('compare'), 1, 'the other tool still has its try');
  assert.strictEqual(await p.allowed('compare'), true);
});

test('TRIES1: users who used 1, 2 or 3 tries under the old limit get the Pro panel on the next use', async () => {
  for (const n of [1, 2, 3]) {
    const { p, asked, store } = fakes({ used: { compare: n } });
    assert.strictEqual(p.trialLeft('compare'), 0, `compare ${n}`);
    assert.strictEqual(p.trials().scan, 1, 'an unused tool keeps its 1 try');
    assert.strictEqual(await p.allowed('compare'), false);
    assert.strictEqual(asked.length, 1);
    assert.match(lic.triesUsedLine(asked[0].detail.triesUsed, 'Compare two binaries'), /^You used the free try of Compare two binaries on this computer\.$/);
    assert.strictEqual(store.get(TRIAL_KEY).compare, n, 'the old count is kept, not reset');
  }
});

test('TRIES1: Pro on runs every tool, with no try counted, whatever the old count', async () => {
  const { p, store, asked } = fakes({ used: { scan: 3 }, pro: true });
  assert.strictEqual(await run(p, 'scan'), true);
  assert.strictEqual(await run(p, 'compare'), true);
  assert.strictEqual(asked.length, 0);
  assert.deepStrictEqual(store.get(TRIAL_KEY), { scan: 3 });
});

test('TRIES1: the Pro panel and row texts of the module follow the number', () => {
  assert.strictEqual(lic.triesUsedLine(1, 'Scan all tensors'), 'You used the free try of Scan all tensors on this computer.');
  assert.strictEqual(lic.triesCount(0), '0 of 1 free try used');
  const reach1 = require(path.join(__dirname, '..', 'src', 'license', 'reach1'));
  assert.strictEqual(reach1.triesLabel(1), '1 free try');
  assert.strictEqual(reach1.triesLabel(0), '0 tries left');
});
