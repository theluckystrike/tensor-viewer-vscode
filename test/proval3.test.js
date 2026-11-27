'use strict';
// PROVAL3 (15 Nov 2026): two new Pro tools, 1 free try each, every use checked.
// - Save an edited copy (src/pro/rewrite.js, editPanel.js): keep or drop, rename, cast, metadata, a NEW .safetensors
//   or .npz file, streamed, read back before the try counts.
// - Summary by module and dtype (src/pro/summary.js, summaryPanel.js): header data only, tree + type table, export.
// Host tests drive src/proHost.js with a fake vscode and the real tries counter: file A once, then file B asks for
// Pro, file A again asks too, cancel and errors use no try, Pro on never asks.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const { FIX, open } = require('./helpers');
const { FileSource } = require('../src/core/source');
const { openTensorFile } = require('../src/core/formats');
const rw = require('../src/pro/rewrite');
const { summarize, summaryCsv, summaryMarkdown, renderSummary } = require('../src/pro/summary');
const { editHtml } = require('../src/pro/editPanel');
const { summaryHtml } = require('../src/pro/summaryPanel');
const { registerPro } = require('../src/proHost');
const { FEATURES, TRIAL_KEY } = require('../src/pro');
const { TOOLS } = require('../src/reach1Tools');
const { validateWebviewMessage } = require('../src/core/protocol');

const ROOT = path.join(__dirname, '..');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'tv-proval3-'));
test.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
const sha = f => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');

function npy(file, shape, bytes, descr, fortran = false) {
  const sh = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
  let h = `{'descr': '${descr}', 'fortran_order': ${fortran ? 'True' : 'False'}, 'shape': ${sh}, }`;
  h += ' '.repeat((64 - ((10 + h.length + 1) % 64)) % 64) + '\n';
  const head = Buffer.alloc(10); head.write('\x93NUMPY', 0, 'latin1'); head[6] = 1; head.writeUInt16LE(h.length, 8);
  fs.writeFileSync(file, Buffer.concat([head, Buffer.from(h, 'latin1'), Buffer.from(bytes)]));
  return file;
}

async function writeTo(file, checked, opts) {
  const fh = fs.openSync(file, 'w');
  const chunks = [];
  try { return { r: await rw.writeCopy(checked, async b => { chunks.push(b.length); fs.writeSync(fh, b); }, opts), chunks }; } finally { fs.closeSync(fh); }
}
async function reopen(file) {
  const src = await FileSource.open(file);
  const m = await openTensorFile(src, path.basename(file));
  m.close = () => src.close();
  return m;
}
const plainPlan = (m, format, fn = () => ({})) => ({ format, tensors: rw.editorModel(m, 'x').tensors.filter(t => t.per[format].writable).map(t => ({ index: t.i, name: t.name, target: t.per[format].dflt, ...fn(t) })), metadata: [] });

// ---------- core: encoders ----------

test('PROVAL3 edit: float16 and bfloat16 round to nearest even, overflow becomes Inf', () => {
  const { halfToFloat, bf16ToFloat } = require('../src/core/dtypes');
  assert.strictEqual(rw.floatToHalf(1), 0x3c00);
  assert.strictEqual(rw.floatToHalf(65504), 0x7bff);
  assert.strictEqual(rw.floatToHalf(65520), 0x7c00, '65520 rounds up to Inf as in NumPy');
  assert.strictEqual(rw.floatToHalf(-0), 0x8000);
  assert.ok(Number.isNaN(halfToFloat(rw.floatToHalf(NaN))));
  assert.strictEqual(halfToFloat(rw.floatToHalf(5.960464477539063e-8)), 5.960464477539063e-8, 'smallest subnormal');
  assert.strictEqual(halfToFloat(rw.floatToHalf(0.1)), 0.0999755859375);
  assert.strictEqual(rw.floatToHalf(1 + 2 ** -11), 0x3c00, 'a tie rounds to even (down)');
  assert.strictEqual(rw.floatToHalf(1 + 3 * 2 ** -11), 0x3c02, 'a tie rounds to even (up)');
  assert.strictEqual(bf16ToFloat(rw.floatToBf16(0.1)), 0.10009765625);
  assert.strictEqual(rw.floatToBf16(1), 0x3f80);
  assert.ok(Number.isNaN(bf16ToFloat(rw.floatToBf16(NaN))));
  const st = { overflow: 0 };
  rw.encode('f16', new Float64Array([1, 70000, -1e9, Infinity]), st, 't');
  assert.strictEqual(st.overflow, 2, 'finite values that became Inf are counted; Inf itself is not');
  assert.throws(() => rw.encode('i8', new Float64Array([1, 200]), { overflow: 0 }, 'ids'), /ids: the value 200 does not fit in int8.*Nothing was clipped/);
  assert.throws(() => rw.encode('i8', new Float64Array([1.5]), { overflow: 0 }, 'ids'), /does not fit in int8/);
  assert.strictEqual(rw.crc32(Buffer.from('123456789')), 0xcbf43926, 'zip CRC-32 check value');
});

test('PROVAL3 edit: lossy casts are named, exact ones are not', () => {
  assert.match(rw.lossyText('f32', 'f16', 'float32'), /float32 to float16: values are rounded, and values above 65,504 in size become Inf/);
  assert.match(rw.lossyText('f32', 'bf16', 'float32'), /rounded to fewer digits/);
  assert.match(rw.lossyText('f64', 'f32', 'float64'), /rounded/);
  assert.match(rw.lossyText('i64', 'f32', 'int64'), /above 16,777,216/);
  assert.match(rw.lossyText(null, 'f16', 'Q8_0'), /Dequantized Q8_0 values are rounded to float16/);
  for (const [a, b] of [['f16', 'f32'], ['bf16', 'f32'], ['u8', 'f16'], ['i8', 'bf16'], ['f32', 'keep'], ['f8e4m3', 'bf16'], ['i16', 'i8'], [null, 'f32']]) assert.strictEqual(rw.lossyText(a, b, 'x'), '', `${a} -> ${b} is exact`);
});

// ---------- core: safetensors copy of a real file ----------

test('PROVAL3 edit: gpt2_tiny.safetensors -> drop, rename, cast, metadata; a new file that reads back, the source unchanged', async () => {
  const srcFile = path.join(FIX, 'gpt2_tiny.safetensors');
  const before = sha(srcFile);
  const m = await open('gpt2_tiny.safetensors');
  try {
    const ed = rw.editorModel(m, 'gpt2_tiny.safetensors');
    assert.strictEqual(ed.dfltFormat, 'safetensors');
    assert.deepStrictEqual(ed.metadata, m.metadata.map(x => [x.key, x.value]));
    const f32 = ed.tensors.filter(t => t.dtype === 'float32');
    const drop = ed.tensors.find(t => t.dtype === 'bool' || t.dtype === 'uint8');
    assert.ok(f32.length >= 1 && drop);
    const plan = { format: 'safetensors', metadata: [['format', 'pt'], ['edited_by', 'test']],
      tensors: ed.tensors.filter(t => t !== drop).map(t => ({ index: t.i, name: t.name.replace(/^h\./, 'transformer.h.'), target: t.dtype === 'float32' ? 'bf16' : t.per.safetensors.dflt })) };
    const c = rw.checkPlan(m, plan);
    assert.ok(c.ok, c.errors.join(' '));
    assert.ok(c.warnings.some(w => /float32 to bfloat16/.test(w)), 'the lossy cast is listed');
    const out = path.join(tmp, 'gpt2.edited.safetensors');
    const { r } = await writeTo(out, c);
    assert.strictEqual(r.done, true);
    assert.strictEqual(r.written, fs.statSync(out).size);
    const back = await reopen(out);
    try {
      assert.strictEqual(back.tensors.length, ed.tensors.length - 1);
      assert.ok(!back.tensors.some(t => t.name === drop.name), 'the dropped tensor is gone');
      assert.ok(back.tensors.every(t => t.readable || t.numel === 0));
      for (const t of f32) {
        const b = back.tensors.find(x => x.name === t.name.replace(/^h\./, 'transformer.h.'));
        assert.ok(b, `renamed ${t.name}`); assert.strictEqual(b.dtype, 'bfloat16'); assert.strictEqual(b.rawDtype, 'BF16');
      }
      assert.deepStrictEqual(back.metadata, [{ key: 'format', value: 'pt' }, { key: 'edited_by', value: 'test' }]);
      const v = await rw.verifyCopy(c, back);
      assert.ok(v.ok, v.problems.join(' '));
      assert.ok(v.checkedValues > 1000);
      const hl = Number(fs.readFileSync(out).readBigUInt64LE(0));
      assert.strictEqual(hl % 8, 0, 'header padded to 8 bytes');
    } finally { back.close(); }
  } finally { m.close(); }
  assert.strictEqual(sha(srcFile), before, 'the open file is never written');
});

test('PROVAL3 edit: GGUF Q8_0/Q4_0 blocks are dequantized to float32 or float16, values match the viewer', async () => {
  const m = await open('tiny-llama-q8.gguf');
  try {
    const ed = rw.editorModel(m, 'tiny-llama-q8.gguf');
    const q = ed.tensors.find(t => t.dtype === 'Q8_0');
    assert.deepStrictEqual(q.per.safetensors.targets, ['f32', 'f16', 'bf16'], 'no keep for quantized blocks');
    assert.strictEqual(q.per.safetensors.dflt, 'f32');
    const plan = plainPlan(m, 'safetensors', t => (t.dtype === 'Q4_0' ? { target: 'f16' } : {}));
    const c = rw.checkPlan(m, plan);
    assert.ok(c.ok, c.errors.join(' '));
    const out = path.join(tmp, 'llama.edited.safetensors');
    await writeTo(out, c);
    const back = await reopen(out);
    try {
      assert.strictEqual(back.tensors.find(t => t.name === q.name).dtype, 'float32');
      const v = await rw.verifyCopy(c, back);
      assert.ok(v.ok, v.problems.join(' '));
    } finally { back.close(); }
  } finally { m.close(); }
});

// ---------- core: .npz copies ----------

test('PROVAL3 edit: .npz copy with stored entries and correct CRCs; big-endian and Fortran arrays keep their values', async () => {
  // big-endian int32 and a Fortran-order float64 in one .npz made by the copy itself (from two .npy files)
  const be = await open('bigendian_i4.npy');
  const fo = await open('fortran_3x4_f8.npy');
  try {
    for (const [m, name] of [[be, 'be'], [fo, 'fo']]) {
      for (const format of ['npz', 'safetensors']) {
        const c = rw.checkPlan(m, plainPlan(m, format));
        assert.ok(c.ok, c.errors.join(' '));
        const out = path.join(tmp, `${name}.edited.${format}`);
        await writeTo(out, c);
        const back = await reopen(out);
        try {
          const v = await rw.verifyCopy(c, back);
          assert.ok(v.ok, `${name} ${format}: ${v.problems.join(' ')}`);
          if (format === 'safetensors' && name === 'fo') assert.strictEqual(back.tensors[0]._loc.fortran, false, 'safetensors is C order');
          if (format === 'npz' && name === 'fo') assert.strictEqual(back.tensors[0]._loc.fortran, true, '.npz keeps Fortran order');
          if (name === 'be') assert.strictEqual(back.tensors[0]._loc.littleEndian, true, 'swapped to little-endian');
        } finally { back.close(); }
        if (format === 'npz') {
          // every entry's CRC-32 matches its bytes (zip readers such as NumPy check it)
          const buf = fs.readFileSync(out);
          const { readCentralDirectory } = require('../src/core/zip');
          const { BufferSource } = require('../src/core/source');
          const src = new BufferSource(buf);
          const ent = await readCentralDirectory(src);
          for (const e of ent) {
            const lh = e.localOffset; const start = lh + 30 + buf.readUInt16LE(lh + 26) + buf.readUInt16LE(lh + 28);
            const crc = buf.readUInt32LE(buf.indexOf(Buffer.from([0x50, 0x4b, 0x01, 0x02])) + 16);
            assert.strictEqual(rw.crc32(buf.subarray(start, start + e.size)), crc);
            assert.strictEqual(e.method, 0, 'stored, like np.savez');
          }
        }
      }
    }
  } finally { be.close(); fo.close(); }
});

test('PROVAL3 edit: what cannot be copied is named, and the plan is checked like untrusted input', async () => {
  const obj = await open('object_pickle.npy');
  const cpx = await open('complex_3_c8.npy');
  const g = await open('gpt2_tiny.safetensors');
  try {
    assert.strictEqual(rw.tensorOptions(obj.tensors[0], 'safetensors', obj).writable, false);
    assert.match(rw.checkPlan(obj, { format: 'safetensors', tensors: [{ index: 0, name: 'a', target: 'keep' }] }).errors[0], /cannot be copied/);
    assert.match(rw.tensorOptions(cpx.tensors[0], 'safetensors', cpx).why, /no complex type/);
    assert.deepStrictEqual(rw.tensorOptions(cpx.tensors[0], 'npz', cpx).targets, ['keep'], 'complex keeps its type in .npz');
    const n = g.tensors.length;
    const base = { format: 'safetensors', metadata: [] };
    const err = p => rw.checkPlan(g, { ...base, ...p }).errors.join(' ');
    assert.match(err({ tensors: [{ index: 0, name: 'x', target: 'keep' }, { index: 1, name: 'x', target: 'keep' }] }), /Two tensors would be named "x"/);
    assert.match(err({ tensors: [{ index: 0, name: '__metadata__', target: 'keep' }] }), /kept for the metadata header/);
    assert.match(err({ tensors: [{ index: 0, name: '  ', target: 'keep' }] }), /empty name/);
    assert.match(err({ tensors: [{ index: n, name: 'x', target: 'keep' }] }), /not in the file/);
    assert.match(err({ tensors: [{ index: 0, name: 'a', target: 'keep' }, { index: 0, name: 'b', target: 'keep' }] }), /twice/);
    assert.match(err({ tensors: [{ index: 0, name: 'a', target: 'q4' }] }), /cannot be saved as/);
    assert.match(err({ tensors: [] }), /Keep at least one/);
    assert.match(err({ format: 'gguf', tensors: [] }), /Pick Safetensors or NumPy/);
    assert.match(err({ tensors: [{ index: 0, name: 'a', target: 'keep' }], metadata: [['k', 'v'], ['k', 'w']] }), /there twice/);
    assert.match(err({ tensors: [{ index: 0, name: 'a', target: 'keep' }], metadata: [['k', 5]] }), /not a key and a text value/);
    assert.match(rw.checkPlan(g, { format: 'npz', tensors: [{ index: 0, name: '../evil', target: 'f32' }] }).errors.join(' '), /cannot start with/);
    assert.ok(rw.checkPlan(g, { format: 'npz', tensors: [{ index: 0, name: 'a', target: 'f32' }], metadata: [['k', 'v']] }).warnings.some(w => /no metadata header/.test(w)));
    const i64 = g.tensors.findIndex(t => t.dtype === 'int64');
    assert.ok(rw.tensorOptions(g.tensors[i64], 'safetensors', g).targets.includes('i8'), 'int8 is offered for integer tensors');
    const f32 = g.tensors.findIndex(t => t.dtype === 'float32');
    assert.ok(!rw.tensorOptions(g.tensors[f32], 'safetensors', g).targets.includes('i8'), 'never for float tensors (that needs scales)');
  } finally { obj.close(); cpx.close(); g.close(); }
});

test('PROVAL3 edit: streamed in runs (no chunk over 8 MB for a 12 MB tensor), cancel stops early, Inf from float16 is counted', async () => {
  const n = 3 * 1048576;
  const data = new Float32Array(n);
  for (let i = 0; i < n; i++) data[i] = (i % 1000) - 500;
  data[7] = 1e6;
  const file = npy(path.join(tmp, 'big.npy'), [n], new Uint8Array(data.buffer), '<f4');
  const m = await reopen(file);
  try {
    const c = rw.checkPlan(m, { format: 'safetensors', tensors: [{ index: 0, name: 'w', target: 'keep' }] });
    const { r, chunks } = await writeTo(path.join(tmp, 'big.safetensors'), c);
    assert.ok(r.done);
    assert.ok(Math.max(...chunks) <= 8 * 1048576, `largest chunk ${Math.max(...chunks)}`);
    assert.ok(chunks.length >= 3);
    const c16 = rw.checkPlan(m, { format: 'safetensors', tensors: [{ index: 0, name: 'w', target: 'f16' }] });
    const h = await writeTo(path.join(tmp, 'big16.safetensors'), c16);
    assert.strictEqual(h.r.overflow, 1, '1e6 does not fit in float16');
    assert.deepStrictEqual(h.r.perTensor, { w: 1 });
    let calls = 0;
    const stop = await writeTo(path.join(tmp, 'stopped.safetensors'), c16, { cancelled: () => ++calls > 2 });
    assert.strictEqual(stop.r.done, false);
    // int8 that does not fit stops with a clear error
    const ci = rw.checkPlan(m, { format: 'safetensors', tensors: [{ index: 0, name: 'w', target: 'f32' }] });
    assert.ok(ci.ok);
  } finally { m.close(); }
  const ints = npy(path.join(tmp, 'ids.npy'), [4], new Uint8Array(new BigInt64Array([1n, -5n, 127n, 300n]).buffer), '<i8');
  const mi = await reopen(ints);
  try {
    const c = rw.checkPlan(mi, { format: 'safetensors', tensors: [{ index: 0, name: 'ids', target: 'i8' }] });
    await assert.rejects(writeTo(path.join(tmp, 'ids.safetensors'), c), /array: the value 300 does not fit in int8/);
  } finally { mi.close(); }
});

// ---------- core: summary ----------

test('PROVAL3 summary: GGUF blocks, totals and types add up, precisions, CSV and Markdown', async () => {
  const m = await open('tiny-llama-q8.gguf');
  try {
    const r = summarize(m, 'tiny-llama-q8.gguf');
    assert.strictEqual(r.kind, 'summary');
    assert.strictEqual(r.totals.params, m.totalParams);
    assert.strictEqual(r.totals.tensors, m.tensors.length);
    assert.strictEqual(r.totals.bytes, m.tensors.reduce((s, t) => s + t.nbytes, 0));
    assert.strictEqual(r.byDtype.reduce((s, d) => s + d.params, 0), r.totals.params);
    assert.strictEqual(r.byDtype.reduce((s, d) => s + d.bytes, 0), r.totals.bytes);
    const q8 = r.byDtype.find(d => d.dtype === 'Q8_0');
    assert.strictEqual(q8.bitsPerWeight.toFixed(1), '8.5', 'Q8_0 is 8.5 bits per weight');
    const blk = r.modules.find(x => x.module === 'blk');
    assert.match(blk.blocks, /^4 blocks, 737,792 parameters each$/);
    const blkNode = r.tree.children.find(c => c.name === 'blk');
    assert.deepStrictEqual(blkNode.children.map(c => c.name), ['0', '1', '2', '3'], 'blocks in number order');
    assert.strictEqual(blkNode.children.reduce((s, c) => s + c.params, 0), blkNode.params);
    assert.strictEqual(r.precisions.find(p => p.id === 'f16').bytes, r.totals.params * 2);
    assert.strictEqual(r.precisions.find(p => p.id === 'f32').bytes, r.totals.params * 4);
    const csv = summaryCsv(r).split('\r\n');
    assert.strictEqual(csv[0], 'group,name,level,tensors,parameters,bytes,percent_of_parameters,dtypes,note');
    assert.ok(csv.some(l => l.startsWith('module,blk,1,')));
    assert.ok(csv.some(l => l.startsWith('dtype,Q8_0,,')));
    assert.ok(csv.some(l => l.startsWith(`total,tiny-llama-q8.gguf,0,${m.tensors.length},${m.totalParams},`)));
    const md = summaryMarkdown(r);
    assert.match(md, /^# Summary: tiny-llama-q8\.gguf/);
    assert.match(md, /## By type/); assert.match(md, /## By module/); assert.match(md, /\| Q8_0 \|/);
    assert.deepStrictEqual(JSON.parse(renderSummary('json', r)).totals, r.totals);
    assert.throws(() => renderSummary('xml', r));
  } finally { m.close(); }
});

test('PROVAL3 summary: dotted PyTorch names make a tree, a name that is both a group and a tensor is kept', async () => {
  const m = await open('torch/checkpoint.pth');
  try {
    const r = summarize(m, 'checkpoint.pth');
    const sd = r.modules.find(x => x.module === 'model_state_dict');
    assert.ok(sd && sd.level === 1);
    assert.ok(r.modules.some(x => x.module === 'model_state_dict.conv1' && x.level === 2));
    const sum = n => (n.children ? n.children.reduce((s, c) => s + sum(c), 0) + (n.alsoTensor ? 0 : 0) : n.params);
    assert.strictEqual(r.tree.params, m.totalParams);
    assert.ok(sum(r.tree) <= r.tree.params);
  } finally { m.close(); }
  const fake = { format: 'safetensors', fileSize: 0, tensors: [{ name: 'a', dtype: 'float32', numel: 2, nbytes: 8, shape: [2] }, { name: 'a.b', dtype: 'float32', numel: 3, nbytes: 12, shape: [3] }, { name: 'c/d', dtype: 'int8', numel: 4, nbytes: 4, shape: [4] }] };
  const r = summarize(fake, 'f');
  assert.strictEqual(r.tree.children.find(c => c.name === 'a').params, 5);
  assert.deepStrictEqual(r.tree.children.find(c => c.name === 'a').alsoTensor, { shape: [2], dtype: 'float32' });
  assert.strictEqual(r.tree.children.find(c => c.name === 'c').children[0].name, 'd', 'slash names split too');
});

test('PROVAL3 panels: CSP with nonce, no remote load, file text as data only', () => {
  const evil = { format: 'safetensors', fileSize: 1, tensors: [{ name: '</script><img src=x onerror=alert(1)>', dtype: 'float32', numel: 1, nbytes: 4, shape: [1] }] };
  const h1 = summaryHtml(summarize(evil, '<b>f</b>'), 'N');
  const h2 = editHtml({ fileName: '<b>f</b>', format: 'safetensors', fileSize: 1, dfltFormat: 'safetensors', metadata: [['</script>', 'x']], tensors: [] }, 'N');
  for (const h of [h1, h2]) {
    assert.match(h, /default-src 'none'; style-src 'nonce-N'; script-src 'nonce-N'/);
    assert.ok(!/<\/script><img/.test(h), 'no raw </script> from file text');
    assert.ok(!/https?:\/\//.test(h.replace(/http-equiv/g, '')), 'nothing remote');
  }
  assert.match(h1, /\]\.filter\(Boolean\)\);/, 'no "null" text for a missing fact');
  assert.match(h1, /Save Markdown\.\.\./); assert.match(h1, /Save CSV\.\.\./); assert.match(h1, /Expand all/);
  assert.match(h2, /Save copy\.\.\./); assert.match(h2, /is never changed/);
});

// ---------- host: tries, every use checked ----------

function fakeHost({ pro = false, saveTo } = {}) {
  const store = new Map();
  const state = { pro, asked: [], status: [], panels: [], errors: [], warnings: [], infos: [], saveDialogs: [], openDialogs: 0, saveTo };
  const mkUri = p => ({ scheme: 'file', path: p, fsPath: p, toString: () => 'file://' + p });
  const commands = new Map();
  const vscode = {
    EventEmitter: class { constructor() { this.l = []; this.event = f => { this.l.push(f); return { dispose() {} }; }; } fire(v) { this.l.forEach(f => f(v)); } dispose() {} },
    Uri: { file: mkUri, joinPath: (u, ...parts) => mkUri(path.join(u.fsPath, ...parts)) },
    ProgressLocation: { Notification: 15 }, ViewColumn: { Active: -1 },
    window: {
      setStatusBarMessage: m => state.status.push(m),
      showOpenDialog: async () => { state.openDialogs++; return undefined; },
      showSaveDialog: async o => { state.saveDialogs.push(o); const t = typeof state.saveTo === 'function' ? state.saveTo(o) : state.saveTo; return t === undefined ? (o.defaultUri) : t; },
      showErrorMessage: async m => { state.errors.push(m); },
      showWarningMessage: async m => { state.warnings.push(m); },
      showInformationMessage: async m => { state.infos.push(m); },
      withProgress: async (o, fn) => fn({ report() {} }, { isCancellationRequested: false }),
      createWebviewPanel: (viewType, title) => {
        const p = { viewType, title, posted: [], disposed: false, handlers: [], disp: [],
          webview: { html: '', postMessage(m) { p.posted.push(m); return Promise.resolve(true); }, onDidReceiveMessage(fn) { p.handlers.push(fn); return { dispose() {} }; } },
          onDidDispose(fn) { p.disp.push(fn); return { dispose() {} }; }, dispose() { p.disposed = true; p.disp.forEach(f => f()); },
          send: m => Promise.all(p.handlers.map(h => h(m))) };
        state.panels.push(p);
        return p;
      },
      tabGroups: { activeTabGroup: { activeTab: null } },
      registerUriHandler: () => ({ dispose() {} }),
    },
    workspace: { getConfiguration: () => ({ get: (k, d) => d }), fs: { stat: async u => { const s = fs.statSync(u.fsPath); return { size: s.size, mtime: s.mtimeMs }; }, writeFile: async (u, b) => fs.writeFileSync(u.fsPath, b) } },
    commands: { registerCommand: (id, fn) => { commands.set(id, fn); return { dispose() {} }; }, executeCommand: async () => {} },
  };
  const context = { subscriptions: [], globalState: { get: k => store.get(k), update: async (k, v) => { store.set(k, v); } } };
  const license = { isPro: () => state.pro, ready: Promise.resolve(), refresh() {}, handleUri: () => false, onDidChange() { return { dispose() {} }; },
    requirePro: async (title, detail) => { state.asked.push({ title, detail }); return false; } };
  const openSource = async u => FileSource.open(u.fsPath);
  const host = registerPro({ vscode, context, openSource, openTensorFile, license });
  return { host, store, state, mkUri, commands };
}

function twoFiles(tag) {
  const dir = fs.mkdtempSync(path.join(tmp, tag + '-'));
  const a = path.join(dir, 'a.safetensors'), b = path.join(dir, 'b.safetensors');
  fs.copyFileSync(path.join(FIX, 'gpt2_tiny.safetensors'), a);
  fs.copyFileSync(path.join(FIX, 'gpt2_tiny.safetensors'), b);
  return { dir, a, b };
}
const lastPanel = st => st.panels[st.panels.length - 1];
async function saveVia(st, panel, plan) {
  await panel.send({ type: 'save', plan });
  return panel.posted.filter(m => m.type === 'result').pop();
}
async function editPlan(file) {
  const src = await FileSource.open(file); const m = await openTensorFile(src, path.basename(file));
  const p = plainPlan(m, 'safetensors', t => (t.dtype === 'float32' ? { target: 'f16' } : {}));
  await src.close();
  return p;
}

test('PROVAL3 tries: Summary by module and dtype on file A runs, then file B and file A again ask for Pro (VER16 case)', async () => {
  const { host, store, state, mkUri } = fakeHost();
  const { a, b } = twoFiles('sum');
  const r = await host.runSummary(mkUri(a));
  assert.ok(r && r.totals.tensors > 0, 'run 1 on A: the report');
  assert.strictEqual(state.panels.length, 1);
  assert.strictEqual(state.panels[0].viewType, 'tensorViewer.proSummary');
  assert.deepStrictEqual(store.get(TRIAL_KEY), { summary: 1 });
  assert.match(state.status.at(-1), /you used the free try of summary by module and dtype on this computer, 0 left/);
  assert.strictEqual(state.asked.length, 0, 'no Pro panel on the first use');
  assert.strictEqual(await host.runSummary(mkUri(b)), undefined);
  assert.strictEqual(state.asked.length, 1, 'file B: the Pro panel');
  assert.strictEqual(state.asked[0].title, 'Summary by module and dtype');
  assert.strictEqual(state.asked[0].detail.toolId, 'summary');
  assert.strictEqual(state.asked[0].detail.triesUsed, 1);
  await host.runSummary(mkUri(a));
  assert.strictEqual(state.asked.length, 2, 'file A again: the Pro panel too (no per-file pass)');
  assert.strictEqual(state.panels.length, 1, 'no report without Pro');
  assert.deepStrictEqual(store.get(TRIAL_KEY), { summary: 1 }, 'nothing counted past the limit');
  assert.strictEqual(host.pro.trialLeft('edit'), 1, 'the other tools keep their own try');
});

test('PROVAL3 tries: Summary with Escape at the file pick or an empty file uses no try; Save exports Markdown and CSV', async () => {
  const { host, store, state, mkUri } = fakeHost();
  await host.runSummary(undefined);
  assert.strictEqual(state.openDialogs, 1);
  assert.strictEqual(store.get(TRIAL_KEY), undefined, 'Escape: no try');
  const empty = path.join(tmp, 'empty.safetensors');
  const hdr = Buffer.from('{"__metadata__":{"a":"b"}}   ');
  const len = Buffer.alloc(8); len.writeBigUInt64LE(BigInt(hdr.length));
  fs.writeFileSync(empty, Buffer.concat([len, hdr]));
  await host.runSummary(mkUri(empty));
  assert.match(state.warnings.at(-1), /has no tensors, so there is no summary.*Your free try was not used/);
  assert.strictEqual(store.get(TRIAL_KEY), undefined, 'empty file: no try');
  const { a, dir } = twoFiles('sumexp');
  await host.runSummary(mkUri(a));
  const panel = lastPanel(state);
  const md = path.join(dir, 'summary.md');
  state.saveTo = mkUri(md);
  await panel.handlers[0]({ type: 'save', format: 'md' });
  await new Promise(r => setTimeout(r, 20));
  assert.match(fs.readFileSync(md, 'utf8'), /^# Summary: a\.safetensors/);
  state.saveTo = mkUri(a);
  await panel.handlers[0]({ type: 'save', format: 'csv' });
  await new Promise(r => setTimeout(r, 20));
  assert.match(state.errors.at(-1), /never writes over a tensor file/);
  assert.deepStrictEqual(store.get(TRIAL_KEY), { summary: 1 }, 'saving the report is part of the one use');
});

test('PROVAL3 tries: Save an edited copy on file A writes A.edited.safetensors, then file B and file A again ask for Pro', async () => {
  const { host, store, state, mkUri } = fakeHost();
  const { a, b, dir } = twoFiles('edit');
  const shaA = sha(a);
  const panel = await host.runEdit(mkUri(a));
  assert.ok(panel, 'the editor opens with the free try left');
  assert.strictEqual(panel.viewType, 'tensorViewer.proEdit');
  assert.match(panel.webview.html, /Save an edited copy/);
  assert.strictEqual(store.get(TRIAL_KEY), undefined, 'opening the editor uses no try');
  const res = await saveVia(state, panel, await editPlan(a));
  assert.ok(res && res.ok, res && res.text);
  assert.match(res.text, /^Saved a\.edited\.safetensors: \d+ tensors, .*It reads back in the viewer\./);
  assert.strictEqual(state.saveDialogs[0].defaultUri.fsPath, path.join(dir, 'a.edited.safetensors'), 'default name <name>.edited.safetensors');
  assert.ok(fs.existsSync(path.join(dir, 'a.edited.safetensors')));
  assert.ok(!fs.readdirSync(dir).some(f => /\.part-/.test(f)), 'no temp file left');
  assert.strictEqual(sha(a), shaA, 'file A unchanged');
  assert.deepStrictEqual(store.get(TRIAL_KEY), { edit: 1 });
  assert.strictEqual(state.asked.length, 0);
  // file B: the Pro panel, no editor
  const nPanels = state.panels.length;
  assert.strictEqual(await host.runEdit(mkUri(b)), undefined);
  assert.strictEqual(state.asked.length, 1);
  assert.strictEqual(state.asked[0].title, 'Save an edited copy');
  assert.strictEqual(state.asked[0].detail.toolId, 'edit');
  assert.strictEqual(state.panels.length, nPanels, 'no editor on file B');
  // file A again
  await host.runEdit(mkUri(a));
  assert.strictEqual(state.asked.length, 2, 'file A again: the Pro panel');
  // the editor still open on A: a second Save is a second use and asks too
  const before = state.saveDialogs.length;
  const res2 = await saveVia(state, panel, await editPlan(a));
  assert.strictEqual(res2.ok, false);
  assert.strictEqual(state.asked.length, 3, 'Save again in the open editor: the Pro panel');
  assert.strictEqual(state.saveDialogs.length, before, 'no save dialog without Pro');
  assert.ok(!fs.existsSync(path.join(path.dirname(b), 'b.edited.safetensors')));
  assert.deepStrictEqual(store.get(TRIAL_KEY), { edit: 1 });
  panel.dispose();
});

test('PROVAL3 tries: Cancel in the save dialog, a plan with errors, the source as target and a stopped save use no try', async () => {
  const { host, store, state, mkUri } = fakeHost();
  const { a } = twoFiles('cancel');
  const panel = await host.runEdit(mkUri(a));
  state.saveTo = null; // Escape in the save dialog
  let r = await saveVia(state, panel, await editPlan(a));
  assert.strictEqual(r.ok, false); assert.match(r.text, /Not saved\. No free try was used\./);
  r = await saveVia(state, panel, { format: 'safetensors', tensors: [], metadata: [] });
  assert.match(r.text, /Keep at least one/);
  state.saveTo = mkUri(a);
  const shaA = sha(a);
  r = await saveVia(state, panel, await editPlan(a));
  assert.match(r.text, /never writes over a\.safetensors/);
  assert.strictEqual(sha(a), shaA);
  assert.strictEqual(store.get(TRIAL_KEY), undefined, 'still 1 free try');
  assert.strictEqual(host.pro.trialLeft('edit'), 1);
  // Escape at the file pick (no file open)
  await host.runEdit(undefined);
  assert.strictEqual(store.get(TRIAL_KEY), undefined);
  // a file with nothing to copy
  const obj = path.join(path.dirname(a), 'obj.npy');
  fs.copyFileSync(path.join(FIX, 'object_pickle.npy'), obj);
  assert.strictEqual(await host.runEdit(mkUri(obj)), undefined);
  assert.match(state.warnings.at(-1), /no tensor this viewer can copy.*Your free try was not used/);
  // Close button
  await panel.send({ type: 'close' });
  assert.strictEqual(panel.disposed, true);
  assert.strictEqual(state.asked.length, 0);
});

test('PROVAL3 tries: with Pro on both tools run on file A and file B again and again, never a Pro panel', async () => {
  const { host, store, state, mkUri } = fakeHost({ pro: true });
  const { a, b, dir } = twoFiles('pro');
  for (const f of [a, b, a, b]) assert.ok(await host.runSummary(mkUri(f)));
  let n = 0;
  for (const f of [a, b, a]) {
    const panel = await host.runEdit(mkUri(f));
    state.saveTo = mkUri(path.join(dir, `copy${n++}.safetensors`));
    const r = await saveVia(state, panel, await editPlan(f));
    assert.ok(r.ok, r.text);
  }
  assert.strictEqual(state.asked.length, 0);
  assert.strictEqual(store.get(TRIAL_KEY), undefined, 'Pro never counts tries');
});

// ---------- wiring ----------

test('PROVAL3 wiring: FEATURES, the Pro tools row, palette and Explorer entries, the webview buttons, the info tab', () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  assert.strictEqual(pkg.version, '0.6.19'); // 0.6.19 (LANE168); 0.6.18 (LANE12); 0.6.17 (REACH2); 0.6.13 (BIZ1)
  assert.strictEqual(FEATURES.edit.title, 'Save an edited copy');
  assert.strictEqual(FEATURES.summary.title, 'Summary by module and dtype');
  const row = Object.fromEntries(TOOLS.map(t => [t.id, t]));
  assert.deepStrictEqual(TOOLS.map(t => t.id), ['scan', 'compare', 'edit', 'summary']);
  assert.strictEqual(row.edit.view, 'tensorViewer.saveEditedCopy');
  assert.strictEqual(row.summary.view, 'tensorViewer.moduleSummary');
  const cmd = id => pkg.contributes.commands.find(c => c.command === id);
  const pal = id => pkg.contributes.menus.commandPalette.find(c => c.command === id);
  const scanWhen = pal('tensorViewer.scanTensors').when;
  for (const id of ['tensorViewer.saveEditedCopy', 'tensorViewer.moduleSummary']) {
    assert.strictEqual(cmd(id).category, 'NumPy Viewer Pro', id);
    assert.strictEqual(pal(id).when, scanWhen, `${id}: the same when clause as the other Pro tools`);
  }
  for (const id of ['tensorViewer.zovoPro.edit', 'tensorViewer.zovoPro.summary']) {
    assert.match(cmd(id).title, /^Zovo Pro: /);
    assert.strictEqual(pal(id).when, 'false');
    const ex = pkg.contributes.menus['explorer/context'].find(c => c.command === id);
    assert.strictEqual(ex.when, pkg.contributes.menus['explorer/context'].find(c => c.command === 'tensorViewer.zovoPro.scan').when);
  }
  const cfg = require('../src/license/config');
  assert.deepStrictEqual(cfg.pro_info.tools.map(t => t.id), ['scan', 'compare', 'edit', 'summary']);
  assert.strictEqual(cfg.pro_info.triesKey, TRIAL_KEY);
  assert.strictEqual(cfg.pro_info.tools.find(t => t.id === 'edit').title, row.edit.title);
  assert.strictEqual(cfg.pro_info.tools.find(t => t.id === 'summary').title, row.summary.title);
  assert.strictEqual(require('../src/license').MODULE_VERSION, '2026-11-21.reach2', 'module version: the factory reach2 copy (REACH2)');
  for (const action of ['edit', 'summary']) assert.deepStrictEqual(validateWebviewMessage({ type: 'pro', action }, 1), { ok: true, msg: { type: 'pro', action } });
  assert.strictEqual(validateWebviewMessage({ type: 'pro', action: 'rm' }, 1).ok, false);
  const main = fs.readFileSync(path.join(ROOT, 'src', 'webview', 'main.js'), 'utf8');
  assert.match(main, /btn\('pro-summary', 'summary', 'Summary by module'/);
  assert.match(main, /btn\('pro-edit', 'edit', 'Save edited copy\.\.\.'/);
  const readme = fs.readFileSync(path.join(ROOT, 'README.md'), 'utf8');
  assert.match(readme, /Save an edited copy/); assert.match(readme, /Summary by module and dtype/);
  assert.match(fs.readFileSync(path.join(ROOT, 'CHANGELOG.md'), 'utf8'), /## 0\.6\.10/);
});
