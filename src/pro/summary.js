'use strict';
// Pro (PROVAL3): summary by module and dtype. Groups the tensors of a file by the parts of their dotted names
// (model.layers.0.self_attn.q_proj.weight -> model / layers / 0 / self_attn / q_proj) and by type, with parameter
// counts and bytes per group, and the size of all weights at other precisions. Header data only: no tensor value is
// read, so it takes well under a second even for a 70B checkpoint. Pure Node, no vscode.
const { cellText } = require('./table');

const SPLIT = /[./]/; // dotted names (PyTorch, Safetensors, GGUF blk.N.*) and slash names (.npz entries, TensorFlow)
const isIndex = s => /^\d+$/.test(s);

// The size of every parameter at another precision. 4-bit is an estimate: Q4_K and similar formats store about
// 4.5 bits per weight with their scales.
const PRECISIONS = [
  { id: 'f32', label: 'float32', bits: 32 },
  { id: 'f16', label: 'float16 / bfloat16', bits: 16 },
  { id: 'i8', label: 'int8 / Q8', bits: 8.5, note: 'about: Q8_0 stores 8.5 bits per weight with its scales' },
  { id: 'q4', label: '4-bit (Q4_K, GPTQ, AWQ)', bits: 4.5, note: 'about: 4.5 bits per weight with scales' },
];

function newNode(name, path, depth) {
  return { name, path, depth, tensors: 0, params: 0, bytes: 0, unknownBytes: 0, dtypes: {}, children: [], index: new Map(), leaf: false };
}

function add(node, t) {
  node.tensors++;
  node.params += t.numel || 0;
  if (Number.isFinite(t.nbytes)) node.bytes += t.nbytes; else node.unknownBytes++;
  node.dtypes[t.dtype] = (node.dtypes[t.dtype] || 0) + (t.numel || 0);
}

/**
 * @returns {object} report (kind 'summary'): totals, byDtype rows, precision rows and the module tree.
 */
function summarize(model, fileName, opts = {}) {
  const now = opts.now || Date.now;
  const t0 = now();
  const root = newNode(fileName, '', 0);
  for (const t of model.tensors) {
    add(root, t);
    const parts = String(t.name).split(SPLIT).filter(p => p !== '');
    if (!parts.length) parts.push(String(t.name) || '(no name)');
    let node = root;
    parts.forEach((p, k) => {
      let child = node.index.get(p);
      if (!child) {
        child = newNode(p, node.path ? node.path + '.' + p : p, k + 1);
        node.index.set(p, child);
        node.children.push(child);
      }
      add(child, t);
      node = child;
    });
    node.leaf = true;
    node.shape = t.shape;
    node.dtype = t.dtype;
    node.tensorName = t.name;
  }
  finishTree(root);
  const byDtype = Object.entries(root.dtypes).map(([dtype, params]) => {
    const list = model.tensors.filter(t => t.dtype === dtype);
    const bytes = list.reduce((s, t) => s + (Number.isFinite(t.nbytes) ? t.nbytes : 0), 0);
    return { dtype, tensors: list.length, params, bytes, pctParams: root.params ? (100 * params) / root.params : 0, bitsPerWeight: params ? (bytes * 8) / params : null };
  }).sort((a, b) => b.params - a.params);
  const precisions = PRECISIONS.map(p => ({ ...p, bytes: Math.ceil((root.params * p.bits) / 8) }));
  const modules = flatten(root);
  const top = root.children.filter(c => !c.leaf).sort((a, b) => b.params - a.params)[0] || null;
  return {
    kind: 'summary', file: fileName, format: model.format, created: new Date(now()).toISOString(), ms: now() - t0,
    totals: { tensors: root.tensors, params: root.params, bytes: root.bytes, unknownBytes: root.unknownBytes, fileSize: model.fileSize || 0, modules: modules.length, dtypes: byDtype.length },
    byDtype, precisions, tree: strip(root), modules, biggest: top ? { path: top.path, params: top.params } : null,
  };
}

/** Sort children whose names are all indexes by number, note repeated blocks, drop the lookup maps. */
function finishTree(node) {
  if (node.children.length > 1 && node.children.every(c => isIndex(c.name))) {
    node.children.sort((a, b) => Number(a.name) - Number(b.name));
    const sizes = new Set(node.children.map(c => c.params));
    node.blocks = { count: node.children.length, same: sizes.size === 1, each: sizes.size === 1 ? node.children[0].params : null };
  }
  for (const c of node.children) finishTree(c);
}

function strip(node) {
  const o = { name: node.name, path: node.path, depth: node.depth, tensors: node.tensors, params: node.params, bytes: node.bytes, dtypes: node.dtypes };
  if (node.leaf && !node.children.length) { o.leaf = true; o.shape = node.shape; o.dtype = node.dtype; }
  else if (node.leaf) { o.alsoTensor = { shape: node.shape, dtype: node.dtype }; }
  if (node.blocks) o.blocks = node.blocks;
  if (node.children.length) o.children = node.children.map(strip);
  return o;
}

const dtypeText = d => Object.entries(d).sort((a, b) => b[1] - a[1]).map(([k]) => k).join(', ');

/** Every group (a node with children), depth first: the module rows of the CSV and Markdown. */
function flatten(root) {
  const rows = [];
  const total = root.params || 0;
  (function walk(n) {
    for (const c of n.children || []) {
      if (!c.children.length) continue;
      rows.push({ module: c.path, level: c.depth, tensors: c.tensors, params: c.params, bytes: c.bytes, pctParams: total ? (100 * c.params) / total : 0, dtypes: dtypeText(c.dtypes),
        blocks: c.blocks ? `${c.blocks.count} blocks${c.blocks.same ? `, ${cellText(c.blocks.each, 'int')} parameters each` : ''}` : '' });
      walk(c);
    }
  })(root);
  return rows;
}

// ---------- export ----------

const int = v => cellText(v, 'int');
function sizeText(n) {
  if (!Number.isFinite(n)) return '';
  if (n < 1024) return `${n} B`;
  const u = ['KB', 'MB', 'GB', 'TB'];
  let v = n / 1024, i = 0;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v < 10 ? 2 : 1)} ${u[i]}`;
}
function paramsText(n) {
  const a = Math.abs(n);
  if (a >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return `${(n / 1e3).toFixed(1)}K`;
  return int(n);
}

const csvField = v => { const s = v === null || v === undefined ? '' : String(v); const t = /^[=+\-@\t\r]/.test(s) && !/^-?\d/.test(s) ? "'" + s : s; return /[",\r\n]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t; };

/** CSV: one table. group = module or dtype; module rows first (depth first), then the dtype rows. */
function summaryCsv(r) {
  const lines = [['group', 'name', 'level', 'tensors', 'parameters', 'bytes', 'percent_of_parameters', 'dtypes', 'note'].join(',')];
  for (const m of r.modules) lines.push(['module', m.module, m.level, m.tensors, m.params, m.bytes, m.pctParams.toFixed(4), m.dtypes, m.blocks].map(csvField).join(','));
  for (const d of r.byDtype) lines.push(['dtype', d.dtype, '', d.tensors, d.params, d.bytes, d.pctParams.toFixed(4), d.dtype, d.bitsPerWeight === null ? '' : `${d.bitsPerWeight.toFixed(2)} bits per weight`].map(csvField).join(','));
  lines.push(['total', r.file, 0, r.totals.tensors, r.totals.params, r.totals.bytes, '100.0000', r.byDtype.map(d => d.dtype).join(' '), ''].map(csvField).join(','));
  return lines.join('\r\n') + '\r\n';
}

const md = s => String(s).replace(/\\/g, '\\\\').replace(/\|/g, '\\|').replace(/[\r\n]+/g, ' ');

/** Markdown: facts, the type table, the precision table and the module table (indented by level). */
function summaryMarkdown(r) {
  const T = r.totals;
  const out = [`# Summary: ${md(r.file)}`, '', `Format: ${md(r.format)}. Parameters and bytes from the file header; no value was read.`, '',
    `- Parameters: ${int(T.params)} (${paramsText(T.params)})`, `- Tensors: ${int(T.tensors)}`, `- Tensor data: ${int(T.bytes)} bytes (${sizeText(T.bytes)})`,
    `- File size: ${int(T.fileSize)} bytes (${sizeText(T.fileSize)})`, `- Modules: ${int(T.modules)}`, ''];
  if (T.unknownBytes) out.push(`> ${int(T.unknownBytes)} tensors have no known byte size and count as 0 bytes.`, '');
  out.push('## By type', '', '| Type | Tensors | Parameters | % of parameters | Bytes | Bits per weight |', '| --- | ---: | ---: | ---: | ---: | ---: |');
  for (const d of r.byDtype) out.push(`| ${md(d.dtype)} | ${int(d.tensors)} | ${int(d.params)} | ${d.pctParams.toFixed(2)} % | ${int(d.bytes)} | ${d.bitsPerWeight === null ? '' : d.bitsPerWeight.toFixed(2)} |`);
  out.push('', '## All parameters at other precisions', '', '| Precision | Size | Note |', '| --- | ---: | --- |');
  for (const p of r.precisions) out.push(`| ${md(p.label)} | ${sizeText(p.bytes)} | ${md(p.note || 'exact')} |`);
  out.push('', '## By module', '', '| Module | Tensors | Parameters | % of parameters | Bytes | Types | Note |', '| --- | ---: | ---: | ---: | ---: | --- | --- |');
  for (const m of r.modules) out.push(`| ${'&nbsp;&nbsp;'.repeat(Math.max(0, m.level - 1))}${md(m.module)} | ${int(m.tensors)} | ${int(m.params)} | ${m.pctParams.toFixed(2)} % | ${int(m.bytes)} | ${md(m.dtypes)} | ${md(m.blocks)} |`);
  return out.join('\n') + '\n';
}

function summaryJson(r) { return JSON.stringify(r, null, 2) + '\n'; }

function renderSummary(format, r) {
  if (format === 'csv') return summaryCsv(r);
  if (format === 'md') return summaryMarkdown(r);
  if (format === 'json') return summaryJson(r);
  throw new Error('unknown format');
}

module.exports = { summarize, summaryCsv, summaryMarkdown, summaryJson, renderSummary, PRECISIONS, sizeText, paramsText };
