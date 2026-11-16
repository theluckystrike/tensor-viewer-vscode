'use strict';
// NumPy Viewer's Pro layer on top of the shared Zovo license module (src/license, copied unchanged from
// factory/sprint/license). The module answers isPro('numpy-pro') from local caches (GitHub Sponsors unlock or an
// offline ZOVO1 license key) and owns the unlock, Get Pro and remove commands. This file adds the feature texts and
// 1 free try per feature (3 before TRIES1, 15 Nov 2026).
// Rules: everything that was free stays free; nothing about Pro shows on open; a Pro feature explains itself only
// after the user clicks it with no free tries left; no network except what the user starts.
const { createLicense } = require('../license');
const { withSurface } = require('../reach1Host');
const reach1 = require('../license/reach1');

const SKU = 'numpy-pro';
// TRIES1 (15 Nov 2026, owner decision): 1 free try per Pro tool (was 3). A user who used 1 to 3 tries under the old
// limit has none left: the next click on that tool shows the Pro window. Keys and Pro are not touched.
const TRIAL_USES = 1;
const TRIAL_KEY = 'tensorViewer.proTrial';

const FEATURES = {
  compare: {
    title: 'Compare two checkpoints',
    detail: 'Reads every value of two tensor files (NumPy, PyTorch, Safetensors or GGUF, also two different formats) and lists, per tensor: max and mean absolute difference, RMSE, relative L2 error, cosine similarity and how many values differ. Tensors that are in one file only, or that changed shape, are listed too. Save the report as CSV, Markdown or JSON.',
  },
  scan: {
    title: 'Scan all tensors',
    detail: 'Reads every value of every tensor in the file (no sampling) and flags NaN, Inf, all-zero and constant tensors and very large values, with exact min, max, mean, std and L2 norm per tensor. Save the report as CSV, Markdown or JSON.',
  },
  // PROVAL3 (15 Nov 2026): the two most-asked missing tools in the tensor viewer reviews and issues.
  edit: {
    title: 'Save an edited copy',
    detail: 'Writes a new .safetensors or .npz file with the tensors you keep, renamed, cast to float32, float16, bfloat16 or int8, and with your metadata header. Values are streamed a run at a time, the open file is never changed, and the copy is read back to check it.',
  },
  summary: {
    title: 'Summary by module and dtype',
    detail: 'Groups every tensor by module (the dotted parts of its name) and by type, with parameters, bytes and share per group and the size of all weights at float16, int8 and 4-bit, in a tree you can fold. Save it as Markdown, CSV or JSON.',
  },
};

// EXEC14: the shared module (buy path v2) writes the price, the other Pro tools, the count of Zovo extensions and
// "Everything that is free today stays free." under the first sentence of the detail, then [Get Zovo Pro, USD 19]
// [Pay with PayPal] [I already paid]. PRICE_LINE stays exported for older tests.
const PRICE_LINE = 'Zovo Pro is USD 19 once and unlocks the Pro features in every Zovo viewer.';
const firstSentence = (t) => (String(t).match(/^.*?\.(?=\s|$)/) || [String(t)])[0];

function createPro({ vscode, context, prefix = 'tensorViewer', productName = 'NumPy Viewer', license, testKey }) {
  const emitter = new vscode.EventEmitter();
  const opts = { vscode, context, sku: SKU, name: 'Zovo', product: productName, proTools: Object.values(FEATURES).map(x => x.title), commandPrefix: prefix };
  if (testKey) { opts.publicKey = testKey; opts.allowTest = true; } // gate builds only
  const lic = license || createLicense(opts);
  const setContext = () => vscode.commands.executeCommand('setContext', `${prefix}.proLicensed`, lic.isPro(SKU));
  lic.onDidChange(() => { setContext(); emitter.fire(lic.isPro(SKU)); });
  Promise.resolve(lic.ready).then(setContext, () => {});

  const trialUsed = f => Number((context.globalState.get(TRIAL_KEY) || {})[f]) || 0;
  const trialLeft = f => (FEATURES[f] ? Math.max(0, TRIAL_USES - trialUsed(f)) : 0);
  async function useTrial(f) {
    if (lic.isPro(SKU)) return;
    const m = { ...(context.globalState.get(TRIAL_KEY) || {}) };
    m[f] = trialUsed(f) + 1;
    await context.globalState.update(TRIAL_KEY, m);
    const left = trialLeft(f);
    const name = FEATURES[f].title.toLowerCase();
    vscode.window.setStatusBarMessage(left > 0 ? `${productName}: free try of ${name}, ${left} left on this computer.` : `${productName}: you used the free try of ${name} on this computer, 0 left.`, 6000);
    emitter.fire(false);
  }

  /** One modal, only after the user clicked a Pro feature with no free tries left. True when it got unlocked. */
  async function explain(f) {
    const x = FEATURES[f];
    // REACH1: a run from the Pro tools row or the Explorer tags the card link _toolbar or _ctx.
    // CONV3 (REACH1 pick 2, the Hex 0.3.14 panel): one value line names the tool and the file of the free try
    // (license/reach1.js valueLine, the file kept by the Pro tools row; module { value }), then the tool's text.
    // tools: [] drops the "N of 1 free try used" list (the row and the status bar still show each tool's free try).
    const value = reach1.valueLine({ tool: x.title, file: reach1.triedOn(context.globalState, f), tried: trialUsed(f) >= TRIAL_USES, others: Object.keys(FEATURES).length - 1, product: productName });
    return lic.requirePro(x.title, withSurface({ detail: firstSentence(x.detail), value, triesUsed: trialUsed(f) >= TRIAL_USES ? TRIAL_USES : 0, toolId: f, tools: [] })); // OFFER: toolId = proinfo tool id
  }

  /** Licensed or a free try left: the caller picks files first and calls useTrial() when the work starts. */
  async function allowed(f) {
    if (lic.isPro(SKU)) { lic.refresh(); return true; }
    if (trialLeft(f) > 0) return true;
    return explain(f);
  }

  context.subscriptions.push(emitter);
  return {
    get licensed() { return lic.isPro(SKU); },
    ready: lic.ready,
    allowed, explain, trialLeft, useTrial,
    trials: () => Object.fromEntries(Object.keys(FEATURES).map(f => [f, trialLeft(f)])),
    handleUri: uri => lic.handleUri(uri),
    onDidChange: emitter.event,
    features: FEATURES,
    license: lic,
  };
}

module.exports = { createPro, FEATURES, SKU, TRIAL_USES, TRIAL_KEY, PRICE_LINE };
