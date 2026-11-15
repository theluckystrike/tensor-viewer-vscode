'use strict';
// Pro (PROVAL3): save an edited copy. Takes the tensor list of an open file and a plan (keep or drop each tensor, a
// new name, a type to save it as, the metadata header) and writes a NEW .safetensors or .npz file. The open file is
// never written. Tensor data is streamed a run at a time, so a big checkpoint is never held in memory.
// Pure Node, no vscode: the host gives a sink (write(bytes)) and the tests call it directly.
const { PLAIN, SAFETENSORS } = require('../core/dtypes');
const { streamInfo, readAt, readAllCOrder, RUN_VALUES, MAX_REORDER_VALUES } = require('./stream');

const CHUNK_BYTES = 8 * 1048576;
const MAX_NAME = 4096;
const MAX_META = 2000;
const MAX_META_TEXT = 1048576;
const MAX_ZIP32 = 0xfffffff0; // .npz copies are written without zip64: the whole file must stay under 4 GB
const MAX_ZIP_ENTRIES = 65000;

// Types a tensor can be saved as. 'keep' writes the values as they are, byte for byte.
const TARGETS = ['keep', 'f32', 'f16', 'bf16', 'i8'];
const TARGET_LABEL = { keep: 'keep', f32: 'float32', f16: 'float16', bf16: 'bfloat16', i8: 'int8' };
const ST_DTYPE = Object.fromEntries(Object.entries(SAFETENSORS).map(([k, v]) => [v, k])); // kind -> safetensors name
const NPY_DESCR = { bool: '|b1', i8: '|i1', u8: '|u1', i16: '<i2', u16: '<u2', i32: '<i4', u32: '<u4', i64: '<i8', u64: '<u8', f16: '<f2', f32: '<f4', f64: '<f8', c64: '<c8', c128: '<c16' };
const FLOAT_KINDS = new Set(['f16', 'bf16', 'f32', 'f64', 'f8e4m3', 'f8e5m2']);
const INT_KINDS = new Set(['bool', 'i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'i64', 'u64']);
const isComplex = k => k === 'c64' || k === 'c128';
const FORMATS = ['safetensors', 'npz'];

// ---------- encoders (float64 values -> little-endian bytes) ----------

const f32v = new Float32Array(1);
const u32v = new Uint32Array(f32v.buffer);

/** float -> IEEE half bits, round to nearest even (from the float32 value; float32 sources round once). */
function floatToHalf(v) {
  f32v[0] = v;
  const x = u32v[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    let h = mant >>> shift;
    const rem = mant & ((1 << shift) - 1), mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && (h & 1))) h++;
    return sign | h;
  }
  let h = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++; // a carry into the exponent gives Inf, as it should
  return sign | h;
}

/** float -> bfloat16 bits, round to nearest even. */
function floatToBf16(v) {
  f32v[0] = v;
  const x = u32v[0];
  if ((x & 0x7f800000) === 0x7f800000 && (x & 0x7fffff)) return ((x >>> 16) | 0x40) & 0xffff; // NaN stays NaN
  return ((x + 0x7fff + ((x >>> 16) & 1)) >>> 16) & 0xffff;
}

/**
 * Encode values to a target type. stats.overflow counts finite values that became Inf, stats.nan counts NaN values
 * written as NaN. int8 refuses a value that is not a whole number from -128 to 127 (it never clips).
 */
function encode(target, vals, stats, tensorName) {
  const n = vals.length;
  if (target === 'f32') return encodeF32(vals, stats);
  if (target === 'f16' || target === 'bf16') {
    const out = new Uint16Array(n);
    const fn = target === 'f16' ? floatToHalf : floatToBf16;
    for (let i = 0; i < n; i++) {
      const h = (out[i] = fn(vals[i]));
      if ((h & 0x7fff) === (target === 'f16' ? 0x7c00 : 0x7f80) && Number.isFinite(vals[i])) stats.overflow++;
    }
    return new Uint8Array(out.buffer);
  }
  if (target === 'i8') {
    const out = new Int8Array(n);
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      if (!(Number.isInteger(v) && v >= -128 && v <= 127)) throw new Error(`${tensorName}: the value ${v} does not fit in int8 (whole numbers from -128 to 127). Nothing was clipped; pick another type for this tensor.`);
      out[i] = v;
    }
    return new Uint8Array(out.buffer);
  }
  throw new Error(`unknown target ${target}`);
}
/** float32: a finite value too big for float32 becomes Inf and is counted. */
function encodeF32(vals, stats) {
  const out = new Float32Array(vals.length);
  for (let i = 0; i < vals.length; i++) { out[i] = vals[i]; if (!Number.isFinite(out[i]) && Number.isFinite(vals[i])) stats.overflow++; }
  return new Uint8Array(out.buffer);
}

// ---------- what each tensor can become ----------

const size = k => (PLAIN[k] ? PLAIN[k].size : 0);

/**
 * What a tensor can be saved as in a format.
 * @returns {{writable:boolean, why:string, srcKind:string|null, targets:string[], dflt:string, raw:boolean}}
 *   raw = a safetensors entry with a type this viewer does not decode: copied byte for byte (keep only).
 */
function tensorOptions(t, format, model) {
  const no = why => ({ writable: false, why, srcKind: null, targets: [], dflt: 'keep', raw: false });
  if (!t) return no('No such tensor.');
  const loc = t._loc;
  const rawSt = format === 'safetensors' && model && model.format === 'safetensors' && loc && !loc.kind && !loc.quant
    && Number.isFinite(t.nbytes) && t.nbytes >= 0 && typeof t.rawDtype === 'string' && /^[A-Z0-9_]{1,16}$/.test(t.rawDtype)
    && Number.isFinite(t.offset) && loc.source && t.offset + t.nbytes <= loc.source.size && !/does not match|runs past|Bad header/.test(t.note || '');
  if (rawSt) return { writable: true, why: `${t.rawDtype} is copied byte for byte.`, srcKind: null, targets: ['keep'], dflt: 'keep', raw: true };
  if (!t.readable || !loc) return no(t.note || 'This tensor cannot be read, so it cannot be copied.');
  const info = streamInfo(t);
  if (!info.ok) return no(info.why);
  const nd = (t.shape || []).length;
  if (loc.fortran && nd >= 2 && format === 'safetensors' && t.numel * info.perElement > MAX_REORDER_VALUES) {
    return no(`Stored in Fortran order with ${t.numel.toLocaleString('en-US')} values. Safetensors needs C order, and such tensors are reordered up to ${MAX_REORDER_VALUES.toLocaleString('en-US')} values. Save it as .npz, or with np.ascontiguousarray first.`);
  }
  if (loc.quant) {
    const targets = format === 'npz' ? ['f32', 'f16'] : ['f32', 'f16', 'bf16'];
    return { writable: true, why: `${t.dtype} blocks are dequantized.`, srcKind: null, targets, dflt: 'f32', raw: false };
  }
  const k = loc.kind;
  if (isComplex(k)) {
    if (format === 'safetensors') return no('Safetensors has no complex type. Save the copy as .npz to keep it.');
    return { writable: true, why: '', srcKind: k, targets: ['keep'], dflt: 'keep', raw: false };
  }
  const keepOk = format === 'safetensors' ? !!ST_DTYPE[k] : !!NPY_DESCR[k];
  const targets = [];
  if (keepOk) targets.push('keep');
  targets.push('f32', 'f16');
  if (format === 'safetensors') targets.push('bf16');
  if (INT_KINDS.has(k)) targets.push('i8');
  const why = keepOk ? '' : `${t.dtype} has no NumPy type, so it is saved as float32 unless you pick another type.`;
  return { writable: true, why, srcKind: k, targets: targets.filter((x, i, a) => a.indexOf(x) === i), dflt: keepOk ? 'keep' : 'f32', raw: false };
}

/** The output kind of a target for a tensor ('keep' = the source kind). */
const outKind = (srcKind, target) => (target === 'keep' ? srcKind : target);

// Exact integer range of float types, and whether a cast can round or overflow.
const EXACT_INT = { f16: 2048, bf16: 256, f32: 16777216 };
const INT_MAX = { bool: 1, i8: 128, u8: 255, i16: 32768, u16: 65535, i32: 2 ** 31, u32: 2 ** 32 - 1, i64: 2 ** 63, u64: 2 ** 64 - 1 };
const FLOAT_RANK = { f8e4m3: 1, f8e5m2: 1, f16: 2, bf16: 2, f32: 3, f64: 4 };

/** A short warning when a cast can change values, else ''. srcKind null = dequantized GGUF blocks. */
function lossyText(srcKind, target, dtypeLabel) {
  if (target === 'keep' || target === 'i8') return '';
  const to = TARGET_LABEL[target];
  if (srcKind === null) return target === 'f32' ? '' : `Dequantized ${dtypeLabel} values are rounded to ${to}.`;
  if (srcKind === target) return '';
  if (INT_KINDS.has(srcKind)) return INT_MAX[srcKind] <= EXACT_INT[target] ? '' : `${dtypeLabel} to ${to}: whole numbers above ${EXACT_INT[target].toLocaleString('en-US')} can be rounded.`;
  const from = PLAIN[srcKind] ? PLAIN[srcKind].label : srcKind;
  if ((srcKind === 'f16' || srcKind === 'bf16') && target === 'f32') return '';
  if (srcKind === 'f8e4m3' || srcKind === 'f8e5m2') return ''; // every float8 value is exact in float16, bfloat16 and float32
  if (srcKind === 'f16' && target === 'bf16') return `${from} to ${to}: bfloat16 keeps fewer digits, so values are rounded.`;
  if (srcKind === 'bf16' && target === 'f16') return `${from} to ${to}: values are rounded, and values above 65,504 in size become Inf.`;
  if (FLOAT_RANK[srcKind] > FLOAT_RANK[target]) {
    if (target === 'f16') return `${from} to ${to}: values are rounded, and values above 65,504 in size become Inf.`;
    return `${from} to ${to}: values are rounded to fewer digits.`;
  }
  return '';
}

// ---------- plan check ----------

const isStr = s => typeof s === 'string';

/**
 * Check a plan against the model. The plan comes from the editor webview, so every field is checked here.
 * plan: { format: 'safetensors' | 'npz', tensors: [{ index, name, target }], metadata: [[key, value], ...] }
 * @returns {{ok:boolean, errors:string[], warnings:string[], items:object[], format:string, metadata:Array, bytes:number, params:number}}
 */
function checkPlan(model, plan) {
  const errors = [], warnings = [];
  const out = { ok: false, errors, warnings, items: [], format: '', metadata: [], bytes: 0, params: 0 };
  if (!plan || typeof plan !== 'object') { errors.push('No plan.'); return out; }
  const format = FORMATS.includes(plan.format) ? plan.format : null;
  if (!format) { errors.push('Pick Safetensors or NumPy .npz.'); return out; }
  out.format = format;
  const list = Array.isArray(plan.tensors) ? plan.tensors : null;
  if (!list) { errors.push('No tensors in the plan.'); return out; }
  if (list.length > model.tensors.length) { errors.push('The plan lists more tensors than the file has.'); return out; }
  const seenIdx = new Set(), seenName = new Map();
  const lossy = new Map();
  let overflowRisk = 0;
  for (const p of list) {
    if (!p || !Number.isInteger(p.index) || p.index < 0 || p.index >= model.tensors.length || seenIdx.has(p.index)) { errors.push('The plan names a tensor twice or one that is not in the file.'); return out; }
    seenIdx.add(p.index);
    const t = model.tensors[p.index];
    const name = isStr(p.name) ? p.name : '';
    const target = TARGETS.includes(p.target) ? p.target : null;
    if (!name.trim()) { errors.push(`A tensor (${t.name}) has an empty name.`); continue; }
    if (name.length > MAX_NAME) { errors.push(`The new name of ${t.name} is longer than ${MAX_NAME} characters.`); continue; }
    if (/[\u0000-\u001f]/.test(name)) { errors.push(`The new name of ${t.name} has a control character.`); continue; }
    if (format === 'safetensors' && name === '__metadata__') { errors.push('"__metadata__" is kept for the metadata header. Pick another tensor name.'); continue; }
    if (format === 'npz' && (/^\/|(^|\/)\.\.?(\/|$)|\\/.test(name))) { errors.push(`${name}: an .npz entry name cannot start with "/", hold ".." or a backslash.`); continue; }
    if (seenName.has(name)) { errors.push(`Two tensors would be named "${name}" (${seenName.get(name)} and ${t.name}).`); continue; }
    seenName.set(name, t.name);
    const o = tensorOptions(t, format, model);
    if (!o.writable) { errors.push(`${t.name} cannot be copied: ${o.why} Drop it to save the rest.`); continue; }
    if (!target || !o.targets.includes(target)) { errors.push(`${t.name} cannot be saved as ${TARGET_LABEL[target] || p.target} in ${format === 'npz' ? '.npz' : 'safetensors'}.`); continue; }
    const kind = o.raw ? null : outKind(o.srcKind, target);
    const nd = (t.shape || []).length;
    const fortran = !o.raw && !!t._loc.fortran && nd >= 2;
    const swap = !o.raw && target === 'keep' && size(o.srcKind) > 1 && t._loc.littleEndian === false;
    const per = kind && isComplex(kind) ? 2 : 1;
    // How the bytes are made: copy, copy with a byte swap, copy with a reorder to C order, or decode and encode.
    let mode;
    if (o.raw) mode = 'raw';
    else if (target === 'keep') mode = fortran && format === 'safetensors' ? 'reorder' : swap ? 'swap' : 'copy';
    else mode = fortran && format === 'safetensors' ? 'cast-reorder' : 'cast';
    const nbytes = o.raw ? t.nbytes : t.numel * size(kind);
    const lw = o.raw ? '' : lossyText(o.srcKind, target, t.dtype);
    if (lw) { lossy.set(lw, (lossy.get(lw) || 0) + 1); if (/Inf/.test(lw)) overflowRisk++; }
    out.items.push({ index: p.index, t, name, target, kind, rawDtype: o.raw ? t.rawDtype : null, mode, fortran: fortran && format === 'npz', per, nbytes, shape: t.shape.slice(), lossy: lw });
    out.bytes += nbytes; out.params += t.numel || 0;
  }
  if (!out.items.length && !errors.length) errors.push('Every tensor is dropped. Keep at least one.');
  // Metadata: safetensors keeps string keys and string values in "__metadata__"; .npz has no place for it.
  const meta = Array.isArray(plan.metadata) ? plan.metadata : [];
  if (meta.length > MAX_META) errors.push(`More than ${MAX_META} metadata fields.`);
  const keys = new Set();
  let metaBytes = 0;
  for (const m of meta.slice(0, MAX_META)) {
    if (!Array.isArray(m) || m.length !== 2 || !isStr(m[0]) || !isStr(m[1])) { errors.push('A metadata field is not a key and a text value.'); break; }
    const k = m[0].trim();
    if (!k) { if (m[1]) errors.push('A metadata field has a value but no key.'); continue; }
    if (keys.has(k)) { errors.push(`The metadata key "${k}" is there twice.`); continue; }
    keys.add(k); metaBytes += k.length + m[1].length;
    out.metadata.push([k, m[1]]);
  }
  if (metaBytes > MAX_META_TEXT) errors.push('The metadata is larger than 1 MB.');
  if (format === 'npz' && out.metadata.length) warnings.push('NumPy .npz files have no metadata header, so the metadata fields are not saved.');
  if (format === 'npz') {
    if (out.items.length > MAX_ZIP_ENTRIES) errors.push(`An .npz copy holds up to ${MAX_ZIP_ENTRIES.toLocaleString('en-US')} arrays. Save as safetensors instead.`);
    const zipBytes = out.bytes + out.items.reduce((s, x) => s + 2 * Buffer.byteLength(x.name + '.npy') + 300, 0) + 22;
    if (zipBytes > MAX_ZIP32) errors.push('This .npz copy would be 4 GB or more, and .npz copies are written without zip64. Save as safetensors, or drop or cast tensors to make it smaller.');
  }
  for (const [w, n] of lossy) warnings.push(`${w} (${n} tensor${n === 1 ? '' : 's'})`);
  if (overflowRisk) warnings.push('The copy reports how many values became Inf when it is saved.');
  out.ok = !errors.length;
  return out;
}

// ---------- writers ----------

/** Safetensors header bytes: 8-byte length, JSON (keys in the plan's order), padded with spaces to 8 bytes. */
function safetensorsHeader(checked) {
  const parts = [];
  if (checked.metadata.length) parts.push(`"__metadata__":${JSON.stringify(Object.fromEntries(checked.metadata))}`);
  let off = 0;
  for (const x of checked.items) {
    const dtype = x.rawDtype || ST_DTYPE[x.kind];
    parts.push(`${JSON.stringify(x.name)}:${JSON.stringify({ dtype, shape: x.shape, data_offsets: [off, off + x.nbytes] })}`);
    off += x.nbytes;
  }
  let json = Buffer.from('{' + parts.join(',') + '}', 'utf8');
  const pad = (8 - (json.length % 8)) % 8;
  if (pad) json = Buffer.concat([json, Buffer.alloc(pad, 0x20)]);
  const head = Buffer.alloc(8);
  head.writeBigUInt64LE(BigInt(json.length), 0);
  return Buffer.concat([head, json]);
}

/** .npy header (version 1.0, or 2.0 when the header is longer than 65,535 bytes), padded to 64 bytes. */
function npyHeader(descr, fortran, shape) {
  const sh = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
  let dict = `{'descr': '${descr}', 'fortran_order': ${fortran ? 'True' : 'False'}, 'shape': ${sh}, }`;
  let pre = 10;
  if (dict.length + 1 + pre > 65535) pre = 12;
  dict += ' '.repeat((64 - ((pre + dict.length + 1) % 64)) % 64) + '\n';
  const h = Buffer.alloc(pre + dict.length);
  h.write('\x93NUMPY', 0, 'latin1');
  h[6] = pre === 10 ? 1 : 2; h[7] = 0;
  if (pre === 10) h.writeUInt16LE(dict.length, 8); else h.writeUInt32LE(dict.length, 8);
  h.write(dict, pre, 'latin1');
  return h;
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(buf, crc = 0) {
  let c = (crc ^ 0xffffffff) >>> 0;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Swap the bytes of each element (size bytes; complex parts are swapped one part at a time). */
function swapBytes(bytes, elem) {
  const out = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i += elem) for (let j = 0; j < elem; j++) out[i + j] = bytes[i + elem - 1 - j];
  return out;
}

/** Fortran-order bytes -> C-order bytes (elem bytes per element). */
function fortranToC(bytes, shape, elem) {
  const nd = shape.length, numel = shape.reduce((a, b) => a * b, 1);
  const fStride = new Array(nd);
  let s = 1;
  for (let k = 0; k < nd; k++) { fStride[k] = s; s *= shape[k]; }
  const out = new Uint8Array(numel * elem);
  const idx = new Array(nd).fill(0);
  for (let c = 0; c < numel; c++) {
    let f = 0;
    for (let k = 0; k < nd; k++) f += idx[k] * fStride[k];
    out.set(bytes.subarray(f * elem, f * elem + elem), c * elem);
    for (let k = nd - 1; k >= 0; k--) { if (++idx[k] < shape[k]) break; idx[k] = 0; }
  }
  return out;
}

/**
 * The bytes of one tensor in the copy, as a run of chunks. emit(bytes) is awaited for each chunk.
 * @returns {Promise<boolean>} false when cancelled
 */
async function tensorBytes(x, emit, stats, o) {
  const t = x.t, loc = t._loc;
  const step = done => o.progress(done);
  if (x.mode === 'raw' || x.mode === 'copy' || x.mode === 'swap') {
    const start = x.mode === 'raw' ? t.offset : loc.dataOffset;
    const source = loc.source;
    const elem = x.mode === 'swap' ? size(x.kind) / (isComplex(x.kind) ? 2 : 1) : 1;
    const chunk = Math.max(elem, CHUNK_BYTES - (CHUNK_BYTES % Math.max(1, size(x.kind) || 1)));
    for (let i = 0; i < x.nbytes; i += chunk) {
      if (o.cancelled()) return false;
      let b = await source.read(start + i, Math.min(chunk, x.nbytes - i));
      if (x.mode === 'swap') b = swapBytes(b, elem);
      await emit(b);
      step(Math.min(chunk, x.nbytes - i));
    }
    return true;
  }
  if (x.mode === 'reorder') {
    const elem = size(x.kind);
    const half = isComplex(x.kind) ? elem / 2 : elem;
    let b = await loc.source.read(loc.dataOffset, x.nbytes);
    if (loc.littleEndian === false && half > 1) b = swapBytes(b, half);
    if (o.cancelled()) return false;
    const c = fortranToC(b, t.shape, elem);
    for (let i = 0; i < c.length; i += CHUNK_BYTES) { await emit(c.subarray(i, Math.min(c.length, i + CHUNK_BYTES))); }
    step(x.nbytes);
    return true;
  }
  const outSize = size(x.kind);
  if (x.mode === 'cast-reorder') {
    const vals = await readAllCOrder(t, 1);
    for (let i = 0; i < vals.length; i += RUN_VALUES) {
      if (o.cancelled()) return false;
      const v = vals.subarray(i, Math.min(vals.length, i + RUN_VALUES));
      await emit(x.target === 'f32' ? encodeF32(v, stats) : encode(x.target, v, stats, t.name));
      step(v.length * outSize);
    }
    return true;
  }
  // cast: decode a run, encode it
  for (let i = 0; i < t.numel; i += RUN_VALUES) {
    if (o.cancelled()) return false;
    const v = await readAt(t, i, Math.min(RUN_VALUES, t.numel - i));
    await emit(x.target === 'f32' ? encodeF32(v, stats) : encode(x.target, v, stats, t.name));
    step(v.length * outSize);
  }
  return true;
}

/**
 * Write the copy to a sink. checked = checkPlan(...) with ok true.
 * sink(bytes): awaited per chunk, in order. opts: { cancelled(), progress(fraction, text) }
 * @returns {Promise<{done:boolean, written:number, overflow:number, perTensor:Object<string,number>}>}
 */
async function writeCopy(checked, sink, opts = {}) {
  if (!checked || !checked.ok) throw new Error('The plan has errors.');
  const cancelled = opts.cancelled || (() => false);
  const progress = opts.progress || (() => {});
  const total = Math.max(1, checked.bytes);
  let written = 0, dataDone = 0;
  const overflowBy = {};
  const emit = async b => { await sink(b); written += b.length; };
  const o = name => ({ cancelled, progress: n => { dataDone += n; progress(Math.min(1, dataDone / total), name); } });
  if (checked.format === 'safetensors') {
    await emit(safetensorsHeader(checked));
    for (const x of checked.items) {
      const stats = { overflow: 0 };
      if (!(await tensorBytes(x, emit, stats, o(x.name)))) return { done: false, written, overflow: 0, perTensor: overflowBy };
      if (stats.overflow) overflowBy[x.name] = stats.overflow;
    }
  } else {
    const central = [];
    const now = opts.date || new Date();
    const dosTime = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
    const dosDate = ((Math.max(1980, now.getFullYear()) - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
    for (const x of checked.items) {
      const name = Buffer.from(x.name + '.npy', 'utf8');
      const flags = 0x0008 | (/[^\x20-\x7e]/.test(x.name) ? 0x0800 : 0);
      const offset = written;
      const lh = Buffer.alloc(30);
      lh.writeUInt32LE(0x04034b50, 0); lh.writeUInt16LE(20, 4); lh.writeUInt16LE(flags, 6); lh.writeUInt16LE(0, 8);
      lh.writeUInt16LE(dosTime, 10); lh.writeUInt16LE(dosDate, 12); lh.writeUInt16LE(name.length, 26);
      await emit(lh); await emit(name);
      let crc = 0, usize = 0;
      const entryEmit = async b => { crc = crc32(b, crc); usize += b.length; await emit(b); };
      await entryEmit(npyHeader(NPY_DESCR[x.kind], x.fortran, x.shape)); // big-endian sources are swapped to little-endian
      const stats = { overflow: 0 };
      if (!(await tensorBytes(x, entryEmit, stats, o(x.name)))) return { done: false, written, overflow: 0, perTensor: overflowBy };
      if (stats.overflow) overflowBy[x.name] = stats.overflow;
      const dd = Buffer.alloc(16);
      dd.writeUInt32LE(0x08074b50, 0); dd.writeUInt32LE(crc, 4); dd.writeUInt32LE(usize, 8); dd.writeUInt32LE(usize, 12);
      await emit(dd);
      central.push({ name, flags, crc, usize, offset });
    }
    const cdStart = written;
    for (const c of central) {
      const h = Buffer.alloc(46);
      h.writeUInt32LE(0x02014b50, 0); h.writeUInt16LE(20, 4); h.writeUInt16LE(20, 6); h.writeUInt16LE(c.flags, 8); h.writeUInt16LE(0, 10);
      h.writeUInt16LE(dosTime, 12); h.writeUInt16LE(dosDate, 14); h.writeUInt32LE(c.crc, 16); h.writeUInt32LE(c.usize, 20); h.writeUInt32LE(c.usize, 24);
      h.writeUInt16LE(c.name.length, 28); h.writeUInt32LE(c.offset, 42);
      await emit(h); await emit(c.name);
    }
    const end = Buffer.alloc(22);
    end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(central.length, 8); end.writeUInt16LE(central.length, 10);
    end.writeUInt32LE(written - cdStart, 12); end.writeUInt32LE(cdStart, 16);
    await emit(end);
  }
  progress(1, '');
  const overflow = Object.values(overflowBy).reduce((a, b) => a + b, 0);
  return { done: true, written, overflow, perTensor: overflowBy };
}

// ---------- read back ----------

const VERIFY_VALUES = 4096;

/**
 * Check the written copy (opened again with the viewer's own reader) against the plan: the same tensors in the same
 * order, names, shapes and types, every tensor readable, and the first and last values of each tensor equal to the
 * source values (after the same cast).
 * @returns {Promise<{ok:boolean, problems:string[], checkedValues:number}>}
 */
async function verifyCopy(checked, copy) {
  const problems = [];
  let checkedValues = 0;
  const byName = new Map(copy.tensors.map(t => [t.name, t]));
  if (copy.tensors.length !== checked.items.length) problems.push(`The copy has ${copy.tensors.length} tensors, the plan ${checked.items.length}.`);
  for (const x of checked.items) {
    const c = byName.get(x.name);
    if (!c) { problems.push(`${x.name} is missing in the copy.`); continue; }
    if (c.shape.join(',') !== x.shape.join(',')) { problems.push(`${x.name}: shape [${c.shape}] instead of [${x.shape}].`); continue; }
    if (x.mode === 'raw') {
      if (c.rawDtype !== x.rawDtype || c.nbytes !== x.nbytes) problems.push(`${x.name}: type or size changed.`);
      else if (x.nbytes) {
        const n = Math.min(x.nbytes, 65536);
        const a = await x.t._loc.source.read(x.t.offset, n), b = await c._loc.source.read(c.offset, n);
        if (Buffer.compare(Buffer.from(a), Buffer.from(b))) problems.push(`${x.name}: the bytes differ from the source.`);
      }
      continue;
    }
    if (c._loc.kind !== x.kind) { problems.push(`${x.name}: type ${c.dtype} instead of ${PLAIN[x.kind] ? PLAIN[x.kind].label : x.kind}.`); continue; }
    if (!c.readable && c.numel > 0) { problems.push(`${x.name}: not readable in the copy (${c.note || 'no reason given'}).`); continue; }
    if (!c.numel) continue;
    // first and last values, in C order on both sides
    const per = x.per;
    const total = c.numel * per;
    const n = Math.min(total, VERIFY_VALUES);
    const ranges = total > n ? [[0, n / 2 | 0], [total - (n - (n / 2 | 0)), n - (n / 2 | 0)]] : [[0, n]];
    // Both sides in the same memory order: compare runs as stored. A Fortran source saved to safetensors (C order) is
    // compared in C order; such tensors are at most MAX_REORDER_VALUES values (checkPlan).
    const srcF = !!x.t._loc.fortran && x.shape.length >= 2, cpyF = !!c._loc.fortran && c.shape.length >= 2;
    const srcAll = srcF !== cpyF && srcF ? await readAllCOrder(x.t, per) : null;
    const cpyAll = srcF !== cpyF && cpyF ? await readAllCOrder(c, per) : null;
    for (const [s, k] of ranges) {
      const want = srcAll ? srcAll.subarray(s, s + k) : await readAt(x.t, s, k);
      const got = cpyAll ? cpyAll.subarray(s, s + k) : await readAt(c, s, k);
      const exp = x.target === 'keep' ? want : decodeBack(x.target, want);
      for (let i = 0; i < k; i++) {
        const a = exp[i], b = got[i];
        if (!(a === b || (a !== a && b !== b))) { problems.push(`${x.name}: value ${s + i} is ${b} in the copy, ${a} expected.`); break; }
      }
      checkedValues += k;
    }
  }
  return { ok: !problems.length, problems: problems.slice(0, 20), checkedValues };
}

/** What a value reads as after a cast (for the read-back check). */
function decodeBack(target, vals) {
  const { decodePlain } = require('../core/dtypes');
  const stats = { overflow: 0 };
  const bytes = target === 'f32' ? encodeF32(vals, stats) : encode(target, vals, stats, '');
  return decodePlain(target, bytes, vals.length, true);
}

/** The default file name of the copy: <name>.edited.<ext> next to the source. */
function copyName(fileName, format) {
  const stem = String(fileName || 'model').replace(/\.(safetensors|npz|npy|gguf|pt|pth|ckpt|bin)$/i, '');
  return `${stem}.edited.${format === 'npz' ? 'npz' : 'safetensors'}`;
}

/** What the editor webview needs: plain data only (no handles). */
function editorModel(model, fileName) {
  const tensors = model.tensors.map((t, i) => {
    const per = {};
    for (const f of FORMATS) {
      const o = tensorOptions(t, f, model);
      per[f] = { writable: o.writable, why: o.why, targets: o.targets, dflt: o.dflt,
        lossy: Object.fromEntries(o.targets.map(x => [x, o.raw ? '' : lossyText(o.srcKind, x, t.dtype)])),
        bytes: Object.fromEntries(o.targets.map(x => [x, o.raw ? t.nbytes : t.numel * size(outKind(o.srcKind, x)) || 0])) };
    }
    const float = !!(t._loc && (t._loc.quant || FLOAT_KINDS.has(t._loc.kind)));
    return { i, name: t.name, dtype: t.dtype, shape: t.shape, numel: t.numel, nbytes: t.nbytes, float, per };
  });
  const metadata = model.format === 'safetensors' ? model.metadata.map(m => [m.key, m.value]) : [];
  return { fileName, format: model.format, fileSize: model.fileSize, tensors, metadata, dfltFormat: model.format === 'npz' || model.format === 'npy' ? 'npz' : 'safetensors' };
}

module.exports = {
  TARGETS, TARGET_LABEL, FORMATS, ST_DTYPE, NPY_DESCR, MAX_ZIP32,
  floatToHalf, floatToBf16, encode, encodeF32, tensorOptions, lossyText, checkPlan, safetensorsHeader, npyHeader, crc32,
  swapBytes, fortranToC, writeCopy, verifyCopy, copyName, editorModel,
};
