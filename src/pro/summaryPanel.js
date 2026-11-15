'use strict';
// PROVAL3: the report of "Summary by module and dtype". Facts, a table by type, the size of all parameters at other
// precisions and a collapsible module tree (by the dotted parts of the tensor names), with Save Markdown, CSV and JSON.
// Read-only; file text goes on the page with textContent only.
const crypto = require('crypto');

function summaryHtml(report, nonce) {
  const n = nonce || crypto.randomBytes(24).toString('base64url');
  const json = JSON.stringify(report).replace(/</g, '\\u003c');
  const csp = ["default-src 'none'", `style-src 'nonce-${n}'`, `script-src 'nonce-${n}'`].join('; ');
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta http-equiv="Content-Security-Policy" content="${csp}">
<meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Summary</title>
<style nonce="${n}">
body{font-family:var(--vscode-font-family);font-size:var(--vscode-font-size);color:var(--vscode-foreground);padding:12px 16px}
h1{font-size:1.25em;margin:0 0 4px} h2{font-size:1.05em;margin:16px 0 6px} .sub{opacity:.8;margin-bottom:10px}
.facts{display:flex;flex-wrap:wrap;gap:6px 18px;margin:8px 0} .fact{display:flex;flex-direction:column} .fl{font-size:.85em;opacity:.7} .fv{font-weight:600}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}
button{background:var(--vscode-button-secondaryBackground);color:var(--vscode-button-secondaryForeground);border:0;padding:4px 10px;cursor:pointer;border-radius:2px;font:inherit}
button:hover{background:var(--vscode-button-secondaryHoverBackground)}
input[type=search]{background:var(--vscode-input-background);color:var(--vscode-input-foreground);border:1px solid var(--vscode-input-border,transparent);padding:3px 6px;min-width:220px}
.cols{display:flex;flex-wrap:wrap;gap:24px} .cols>div{flex:0 1 auto}
table{border-collapse:collapse} th,td{padding:3px 8px;border-bottom:1px solid var(--vscode-panel-border,#8883);white-space:nowrap;text-align:left}
th{position:sticky;top:0;background:var(--vscode-editor-background);font-weight:600} td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.wrap{overflow:auto;max-height:calc(100vh - 360px);min-height:200px;border:1px solid var(--vscode-panel-border,#8884)} .wrap table{width:100%}
.tw{cursor:pointer;display:inline-block;width:1.2em;text-align:center;user-select:none;opacity:.8}
.leaf{opacity:.75} .bar-cell{position:relative;min-width:90px} .bar-cell span.b{position:absolute;left:0;top:3px;bottom:3px;background:var(--vscode-charts-blue,#3794ff);opacity:.25}
.note{opacity:.75;white-space:normal}
</style></head>
<body><div id="app"></div>
<script id="data" type="application/json">${json}</script>
<script nonce="${n}">
(function(){
  const vscode = acquireVsCodeApi();
  const R = JSON.parse(document.getElementById('data').textContent);
  const app = document.getElementById('app');
  const nf = new Intl.NumberFormat('en-US');
  const el = (t, p, kids) => { const e = document.createElement(t); if (p) for (const k of Object.keys(p)) { const v = p[k]; if (v === undefined || v === null) continue; if (k === 'text') e.textContent = String(v); else if (k === 'class') e.className = v; else if (k === 'style') e.style.cssText = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, String(v)); } if (kids) for (const c of kids) if (c !== null && c !== undefined && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c))); return e; };
  const bytes = n => { if (n === null || n === undefined || !isFinite(n)) return ''; if (n < 1024) return n + ' B'; const u = ['KB', 'MB', 'GB', 'TB']; let v = n / 1024, i = 0; while (v >= 1024 && i < 3) { v /= 1024; i++; } return v.toFixed(v < 10 ? 2 : 1) + ' ' + u[i]; };
  const compact = n => { const a = Math.abs(n); if (a >= 1e9) return (n / 1e9).toFixed(2) + 'B'; if (a >= 1e6) return (n / 1e6).toFixed(2) + 'M'; if (a >= 1e4) return (n / 1e3).toFixed(1) + 'K'; return nf.format(n); };
  const pct = v => (v === 0 ? '0' : v < 0.01 ? '<0.01' : v.toFixed(2)) + ' %';
  const T = R.totals;
  const open = new Set();
  let q = '';
  // Start with the first two levels open.
  (function init(nd) { if (nd.children && nd.depth < 2) { open.add(nd.path); nd.children.forEach(init); } })(R.tree);
  const fact = (l, v, title) => el('div', { class: 'fact', title }, [el('span', { class: 'fl', text: l }), el('span', { class: 'fv', text: v })]);
  const dtypes = d => Object.entries(d).sort((a, b) => b[1] - a[1]).map(x => x[0]).join(', ');
  function matches(nd) { if (!q) return true; if (nd.path.toLowerCase().includes(q)) return true; return (nd.children || []).some(matches); }
  function treeRows(nd, out) {
    for (const c of nd.children || []) {
      if (!matches(c)) continue;
      const kids = !!c.children;
      const isOpen = kids && (open.has(c.path) || !!q);
      const tw = el('span', { class: 'tw', role: kids ? 'button' : null, 'aria-label': kids ? (isOpen ? 'Collapse ' : 'Expand ') + c.path : null, text: kids ? (isOpen ? '\\u25BE' : '\\u25B8') : '' });
      if (kids) tw.addEventListener('click', () => { if (open.has(c.path)) open.delete(c.path); else open.add(c.path); draw(); });
      const share = T.params ? (100 * c.params) / T.params : 0;
      const bar = el('td', { class: 'num bar-cell' }, [el('span', { class: 'b', style: 'width:' + Math.max(0, Math.min(100, share)).toFixed(1) + '%' }), pct(share)]);
      const note = c.blocks ? c.blocks.count + ' blocks' + (c.blocks.same ? ', ' + compact(c.blocks.each) + ' each' : '') : c.leaf ? '[' + (c.shape || []).join(', ') + ']' : '';
      const nameCell = el('td', { 'data-path': c.path }, [el('span', { style: 'display:inline-block;width:' + ((c.depth - 1) * 16) + 'px' }), tw, el('span', { class: c.leaf ? 'leaf' : null, text: c.name })]);
      out.push(el('tr', { class: kids ? 'grp' : 'leafrow' }, [nameCell, el('td', { class: 'num', text: nf.format(c.tensors) }), el('td', { class: 'num', title: nf.format(c.params), text: compact(c.params) }), bar,
        el('td', { class: 'num', title: nf.format(c.bytes) + ' bytes', text: bytes(c.bytes) }), el('td', { text: c.leaf ? c.dtype : dtypes(c.dtypes) }), el('td', { class: 'note', text: note })]));
      if (isOpen) treeRows(c, out);
    }
    return out;
  }
  function draw() {
    const rows = treeRows(R.tree, []);
    const head = el('tr', null, ['Module', 'Tensors', 'Parameters', '% of parameters', 'Bytes', 'Types', 'Note'].map((h, k) => el('th', { class: k >= 1 && k <= 4 ? 'num' : null, text: h })));
    document.getElementById('tree').replaceChildren(el('table', { id: 'tree-table' }, [el('thead', null, [head]), el('tbody', null, rows)]));
  }
  function setLevel(n) { open.clear(); (function walk(nd) { if (nd.children && nd.depth < n) { open.add(nd.path); nd.children.forEach(walk); } })(R.tree); draw(); }
  const dt = el('table', { id: 'by-dtype' }, [el('thead', null, [el('tr', null, ['Type', 'Tensors', 'Parameters', '% of parameters', 'Bytes', 'Bits per weight'].map((h, k) => el('th', { class: k ? 'num' : null, text: h })))]),
    el('tbody', null, R.byDtype.map(d => el('tr', null, [el('td', { text: d.dtype }), el('td', { class: 'num', text: nf.format(d.tensors) }), el('td', { class: 'num', title: nf.format(d.params), text: compact(d.params) }), el('td', { class: 'num', text: pct(d.pctParams) }), el('td', { class: 'num', text: bytes(d.bytes) }), el('td', { class: 'num', text: d.bitsPerWeight === null ? '' : d.bitsPerWeight.toFixed(2) })])))]);
  const pt = el('table', { id: 'precisions' }, [el('thead', null, [el('tr', null, ['All parameters as', 'Size', 'Note'].map((h, k) => el('th', { class: k === 1 ? 'num' : null, text: h })))]),
    el('tbody', null, R.precisions.map(p => el('tr', null, [el('td', { text: p.label }), el('td', { class: 'num', text: bytes(p.bytes) }), el('td', { class: 'note', text: p.note || 'exact' })])))]);
  const search = el('input', { type: 'search', placeholder: 'Filter modules', 'aria-label': 'Filter modules' });
  search.addEventListener('input', () => { q = search.value.toLowerCase(); draw(); });
  const bar = el('div', { class: 'bar' }, [search,
    ...[1, 2, 3].map(k => el('button', { id: 'level-' + k, text: 'Level ' + k, onclick: () => setLevel(k) })),
    el('button', { id: 'expand-all', text: 'Expand all', onclick: () => setLevel(1e9) }), el('button', { id: 'collapse-all', text: 'Collapse all', onclick: () => setLevel(0) }),
    ...[['md', 'Save Markdown...'], ['csv', 'Save CSV...'], ['json', 'Save JSON...']].map(([f, l]) => el('button', { id: 'save-' + f, text: l, onclick: () => vscode.postMessage({ type: 'save', format: f }) }))]);
  app.append(...[
    el('h1', { text: 'Summary: ' + R.file }),
    el('div', { class: 'sub', text: R.format + ' file. Parameters and bytes come from the file header; no value was read.' }),
    el('div', { class: 'facts' }, [fact('Parameters', compact(T.params), nf.format(T.params)), fact('Tensors', nf.format(T.tensors)), fact('Tensor data', bytes(T.bytes), nf.format(T.bytes) + ' bytes'),
      fact('File size', bytes(T.fileSize)), fact('Modules', nf.format(T.modules)), fact('Types', nf.format(T.dtypes)), R.biggest ? fact('Largest top module', R.biggest.path + ' (' + compact(R.biggest.params) + ')') : null]),
    T.unknownBytes ? el('div', { class: 'note', text: nf.format(T.unknownBytes) + ' tensors have no known byte size and count as 0 bytes.' }) : null,
    el('div', { class: 'cols' }, [el('div', null, [el('h2', { text: 'By type' }), dt]), el('div', null, [el('h2', { text: 'All parameters at other precisions' }), pt])]),
    el('h2', { text: 'By module' }), bar, el('div', { class: 'wrap', id: 'tree' })].filter(Boolean));
  draw();
})();
</script></body></html>`;
}

function openSummaryPanel({ vscode, viewType, title, report, onSave }) {
  const panel = vscode.window.createWebviewPanel(viewType, title, { viewColumn: vscode.ViewColumn.Active, preserveFocus: false }, { enableScripts: true, localResourceRoots: [] });
  panel.webview.html = summaryHtml(report);
  panel.webview.onDidReceiveMessage(m => {
    if (!m || m.type !== 'save' || !['csv', 'md', 'json'].includes(m.format)) return;
    Promise.resolve(onSave(m.format)).catch(e => vscode.window.showErrorMessage(`Could not save the summary. ${e.message || e}`));
  });
  return panel;
}

module.exports = { summaryHtml, openSummaryPanel };
