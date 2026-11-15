'use strict';
// PROVAL3: the editor of "Save an edited copy". A webview with one row per tensor (keep, new name, type to save as),
// bulk rename and cast, the metadata header and the output format. It only builds a plan: the host checks the plan
// again (src/pro/rewrite.js checkPlan), asks where to save and writes a new file. File text goes on the page with
// textContent and input values only.
const crypto = require('crypto');

const MAX_ROWS_SHOWN = 1500;

function editHtml(data, nonce) {
  const n = nonce || crypto.randomBytes(24).toString('base64url');
  const json = JSON.stringify({ ...data, maxRows: MAX_ROWS_SHOWN }).replace(/</g, '\\u003c');
  const csp = ["default-src 'none'", `style-src 'nonce-${n}'`, `script-src 'nonce-${n}'`].join('; ');
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta http-equiv="Content-Security-Policy" content="${csp}">
<meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Save an edited copy</title>
<style nonce="${n}">
body{font-family:var(--vscode-font-family);font-size:var(--vscode-font-size);color:var(--vscode-foreground);padding:12px 16px}
h1{font-size:1.25em;margin:0 0 4px} h2{font-size:1.05em;margin:16px 0 6px} .sub{opacity:.8;margin-bottom:8px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
.group{display:flex;gap:6px;align-items:center;border:1px solid var(--vscode-panel-border,#8884);padding:4px 8px;border-radius:3px}
button{background:var(--vscode-button-secondaryBackground);color:var(--vscode-button-secondaryForeground);border:0;padding:4px 10px;cursor:pointer;border-radius:2px;font:inherit}
button:hover{background:var(--vscode-button-secondaryHoverBackground)} button.primary{background:var(--vscode-button-background);color:var(--vscode-button-foreground)}
button[disabled]{opacity:.5;cursor:default}
input[type=text],input[type=search],select{background:var(--vscode-input-background);color:var(--vscode-input-foreground);border:1px solid var(--vscode-input-border,#8886);padding:2px 5px;font:inherit}
input.name{width:100%;min-width:220px;box-sizing:border-box} input.bad{border-color:var(--vscode-inputValidation-errorBorder,#e55)}
.wrap{overflow:auto;max-height:52vh;border:1px solid var(--vscode-panel-border,#8884)}
table{border-collapse:collapse;width:100%} th,td{padding:2px 6px;border-bottom:1px solid var(--vscode-panel-border,#8883);white-space:nowrap;text-align:left;vertical-align:middle}
th{position:sticky;top:0;background:var(--vscode-editor-background);font-weight:600;z-index:1} td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.drop td{opacity:.5} td.note{white-space:normal;min-width:200px;font-size:.92em;opacity:.85} td.note.warn{color:var(--vscode-editorWarning-foreground);opacity:1}
.sum{margin:10px 0;font-weight:600} .msgs div{margin:3px 0;padding:2px 8px;border-left:3px solid var(--vscode-editorWarning-foreground)}
.msgs div.err{border-left-color:var(--vscode-errorForeground);color:var(--vscode-errorForeground)}
.status{margin-top:8px;min-height:1.4em} .status.ok{color:var(--vscode-testing-iconPassed,#3a3)} .status.err{color:var(--vscode-errorForeground)}
.meta td input{width:100%;box-sizing:border-box} .meta td:first-child{width:30%} .muted{opacity:.7}
</style></head>
<body><div id="app"></div>
<script id="data" type="application/json">${json}</script>
<script nonce="${n}">
(function(){
  const vscode = acquireVsCodeApi();
  const D = JSON.parse(document.getElementById('data').textContent);
  const app = document.getElementById('app');
  const nf = new Intl.NumberFormat('en-US');
  const LABEL = { keep: 'keep type', f32: 'float32', f16: 'float16', bf16: 'bfloat16', i8: 'int8' };
  const el = (t, p, kids) => { const e = document.createElement(t); if (p) for (const k of Object.keys(p)) { const v = p[k]; if (v === undefined || v === null || v === false) continue; if (k === 'text') e.textContent = String(v); else if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (k === 'value') e.value = v; else if (k === 'checked') e.checked = !!v; else e.setAttribute(k, String(v)); } if (kids) for (const c of kids) if (c !== null && c !== undefined && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c))); return e; };
  const bytes = n => { if (n === null || n === undefined || !isFinite(n)) return ''; if (n < 1024) return n + ' B'; const u = ['KB', 'MB', 'GB', 'TB']; let v = n / 1024, i = 0; while (v >= 1024 && i < 3) { v /= 1024; i++; } return v.toFixed(v < 10 ? 2 : 1) + ' ' + u[i]; };
  const S = { format: D.dfltFormat, filter: '', busy: false, status: '', statusKind: '' };
  S.rows = D.tensors.map(t => ({ keep: t.per[S.format].writable, name: t.name, target: t.per[S.format].dflt }));
  S.meta = D.metadata.map(m => [m[0], m[1]]);
  const per = i => D.tensors[i].per[S.format];
  function setFormat(f) {
    S.format = f;
    S.rows.forEach((r, i) => { const p = per(i); if (!p.targets.includes(r.target)) r.target = p.dflt; if (!p.writable) r.keep = false; });
    render();
  }
  const shownIdx = () => { const q = S.filter.toLowerCase(); const out = []; for (let i = 0; i < D.tensors.length; i++) if (!q || S.rows[i].name.toLowerCase().includes(q) || D.tensors[i].name.toLowerCase().includes(q)) out.push(i); return out; };
  function check() {
    const errors = [], lossy = new Map(); let kept = 0, params = 0, out = 0, before = 0;
    const names = new Map();
    S.rows.forEach((r, i) => {
      const t = D.tensors[i], p = per(i);
      before += t.nbytes || 0;
      if (!r.keep) return;
      kept++; params += t.numel || 0;
      if (!p.writable) { errors.push(t.name + ' cannot be copied: ' + p.why + ' Drop it to save the rest.'); return; }
      out += p.bytes[r.target] || 0;
      const nm = r.name;
      if (!nm.trim()) errors.push('A tensor (' + t.name + ') has an empty name.');
      else if (names.has(nm)) errors.push('Two tensors would be named "' + nm + '".');
      else names.set(nm, i);
      if (S.format === 'safetensors' && nm === '__metadata__') errors.push('"__metadata__" is kept for the metadata header.');
      const w = p.lossy[r.target]; if (w) lossy.set(w, (lossy.get(w) || 0) + 1);
    });
    if (!kept) errors.push('Every tensor is dropped. Keep at least one.');
    const keys = new Set();
    if (S.format === 'safetensors') for (const [k, v] of S.meta) { const kk = k.trim(); if (!kk && v) errors.push('A metadata field has a value but no key.'); else if (kk && keys.has(kk)) errors.push('The metadata key "' + kk + '" is there twice.'); keys.add(kk); }
    return { errors, lossy, kept, params, out, before };
  }
  function summary() {
    const c = check();
    const box = document.getElementById('summary'); if (!box) return;
    box.replaceChildren(el('div', { class: 'sum', id: 'sumline', text: 'Keeping ' + nf.format(c.kept) + ' of ' + nf.format(D.tensors.length) + ' tensors, ' + nf.format(c.params) + ' parameters. The copy holds about ' + bytes(c.out) + ' of tensor data (' + bytes(c.before) + ' now).' }));
    const msgs = el('div', { class: 'msgs', id: 'msgs' });
    for (const e of c.errors.slice(0, 12)) msgs.append(el('div', { class: 'err', text: e }));
    if (c.errors.length > 12) msgs.append(el('div', { class: 'err', text: (c.errors.length - 12) + ' more problems.' }));
    for (const [w, k] of c.lossy) msgs.append(el('div', { text: 'Lossy: ' + w + ' (' + k + ' tensor' + (k === 1 ? '' : 's') + ')' }));
    if (S.format === 'npz' && S.meta.some(m => m[0].trim())) msgs.append(el('div', { text: 'NumPy .npz files have no metadata header, so the metadata fields are not saved.' }));
    box.append(msgs);
    const save = document.getElementById('save'); if (save) save.disabled = S.busy || c.errors.length > 0;
  }
  function row(i) {
    const t = D.tensors[i], r = S.rows[i], p = per(i);
    const tr = el('tr', { class: r.keep ? '' : 'drop', 'data-i': i });
    const cb = el('input', { type: 'checkbox', checked: r.keep, disabled: !p.writable ? 'disabled' : null, 'aria-label': 'Keep ' + t.name, onchange: e => { r.keep = e.target.checked; tr.className = r.keep ? '' : 'drop'; summary(); } });
    const name = el('input', { type: 'text', class: 'name', value: r.name, spellcheck: 'false', 'aria-label': 'New name of ' + t.name, oninput: e => { r.name = e.target.value; summary(); } });
    const sel = el('select', { 'aria-label': 'Save ' + t.name + ' as', disabled: !p.writable ? 'disabled' : null, onchange: e => { r.target = e.target.value; note.textContent = noteText(); note.className = 'note' + (p.lossy[r.target] ? ' warn' : ''); size.textContent = bytes(p.bytes[r.target]); summary(); } });
    for (const x of p.targets) sel.append(el('option', { value: x, text: x === 'keep' ? 'keep (' + t.dtype + ')' : LABEL[x] }));
    sel.value = r.target;
    const noteText = () => (!p.writable ? p.why : (p.lossy[r.target] || p.why || ''));
    const note = el('td', { class: 'note' + (p.writable && p.lossy[r.target] ? ' warn' : ''), text: noteText() });
    const size = el('td', { class: 'num', text: p.writable ? bytes(p.bytes[r.target]) : '' });
    tr.append(el('td', null, [cb]), el('td', null, [name]), el('td', { text: t.dtype }), el('td', null, [sel]), el('td', { text: '[' + t.shape.join(', ') + ']' }), el('td', { class: 'num', text: bytes(t.nbytes) }), size, note);
    return tr;
  }
  function table() {
    const idx = shownIdx();
    const tb = el('tbody');
    for (const i of idx.slice(0, D.maxRows)) tb.append(row(i));
    const head = el('tr', null, ['Keep', 'Name in the copy', 'Type now', 'Save as', 'Shape', 'Size now', 'Size in copy', 'Note'].map((h, k) => el('th', { class: k === 5 || k === 6 ? 'num' : null, text: h })));
    const wrap = document.getElementById('wrap');
    wrap.replaceChildren(el('table', { id: 'tensors' }, [el('thead', null, [head]), tb]));
    document.getElementById('count').textContent = 'Showing ' + nf.format(Math.min(idx.length, D.maxRows)) + ' of ' + nf.format(idx.length) + ' matching tensors' + (idx.length > D.maxRows ? '. Use the filter to reach the rest; the buttons above act on every matching tensor.' : '.');
    summary();
  }
  function metaView() {
    const box = el('div', { id: 'meta' });
    if (S.format !== 'safetensors') { box.append(el('p', { class: 'muted', text: 'NumPy .npz files have no metadata header. Pick Safetensors to write one.' })); return box; }
    const tb = el('tbody');
    S.meta.forEach((m, k) => {
      tb.append(el('tr', null, [
        el('td', null, [el('input', { type: 'text', value: m[0], 'aria-label': 'Metadata key ' + (k + 1), oninput: e => { m[0] = e.target.value; summary(); } })]),
        el('td', null, [el('input', { type: 'text', value: m[1], 'aria-label': 'Metadata value ' + (k + 1), oninput: e => { m[1] = e.target.value; summary(); } })]),
        el('td', null, [el('button', { text: 'Remove', onclick: () => { S.meta.splice(k, 1); rerenderMeta(); } })]),
      ]));
    });
    box.append(el('table', { class: 'meta' }, [el('thead', null, [el('tr', null, [el('th', { text: 'Key' }), el('th', { text: 'Value (text)' }), el('th')])]), tb]));
    box.append(el('div', { class: 'bar' }, [el('button', { id: 'meta-add', text: 'Add a field', onclick: () => { S.meta.push(['', '']); rerenderMeta(); } }), el('span', { class: 'muted', text: 'Safetensors keeps text keys and text values in "__metadata__", for example format = pt.' })]));
    return box;
  }
  function rerenderMeta() { document.getElementById('meta').replaceWith(metaView()); summary(); }
  function render() {
    const fmt = el('div', { class: 'group' }, [el('strong', { text: 'Save as' }),
      ...['safetensors', 'npz'].map(f => el('label', null, [el('input', { type: 'radio', name: 'fmt', id: 'fmt-' + f, value: f, checked: S.format === f, onchange: () => setFormat(f) }), ' ' + (f === 'npz' ? 'NumPy .npz' : 'Safetensors')]))]);
    const filter = el('input', { type: 'search', id: 'filter', placeholder: 'Filter by name', value: S.filter, 'aria-label': 'Filter tensors', oninput: e => { S.filter = e.target.value; table(); } });
    const castSel = el('select', { id: 'cast-all', 'aria-label': 'Type for float tensors' }, ['keep', 'f32', 'f16', 'bf16'].map(x => el('option', { value: x, text: x === 'keep' ? 'keep type' : LABEL[x] })));
    const cast = el('div', { class: 'group' }, ['Float tensors shown:', castSel, el('button', { id: 'cast-apply', text: 'Apply', onclick: () => {
      const x = castSel.value; let n = 0;
      for (const i of shownIdx()) { const p = per(i); if (D.tensors[i].float && p.targets.includes(x)) { S.rows[i].target = x; n++; } }
      flash(n + ' tensors set to ' + LABEL[x] + '.'); table();
    } })]);
    const find = el('input', { type: 'text', id: 'find', placeholder: 'find, e.g. model.', 'aria-label': 'Text to find in names' });
    const repl = el('input', { type: 'text', id: 'replace', placeholder: 'replace with', 'aria-label': 'Replacement text' });
    const start = el('input', { type: 'checkbox', id: 'only-start', checked: true });
    const ren = el('div', { class: 'group' }, ['Rename:', find, repl, el('label', null, [start, ' only at the start']), el('button', { id: 'rename-apply', text: 'Apply', onclick: () => {
      const f = find.value, r = repl.value; if (!f) return; let n = 0;
      for (const i of shownIdx()) { const row = S.rows[i]; const nm = start.checked ? (row.name.startsWith(f) ? r + row.name.slice(f.length) : row.name) : row.name.split(f).join(r); if (nm !== row.name) { row.name = nm; n++; } }
      flash(n + ' names changed.'); table();
    } })]);
    const keepAll = el('div', { class: 'group' }, [el('button', { id: 'keep-shown', text: 'Keep shown', onclick: () => { for (const i of shownIdx()) if (per(i).writable) S.rows[i].keep = true; table(); } }),
      el('button', { id: 'drop-shown', text: 'Drop shown', onclick: () => { for (const i of shownIdx()) S.rows[i].keep = false; table(); } }),
      el('button', { id: 'reset', text: 'Reset', onclick: () => { S.rows = D.tensors.map(t => ({ keep: t.per[S.format].writable, name: t.name, target: t.per[S.format].dflt })); S.meta = D.metadata.map(m => [m[0], m[1]]); render(); } })]);
    app.replaceChildren(
      el('h1', { text: 'Save an edited copy of ' + D.fileName }),
      el('div', { class: 'sub', text: D.fileName + ' is never changed. Pick what to keep, rename and cast, then save a new file. Values are read and written a run at a time, so big files are not loaded whole.' }),
      el('div', { class: 'bar' }, [fmt, keepAll]),
      el('div', { class: 'bar' }, [filter, cast, ren]),
      el('div', { class: 'wrap', id: 'wrap' }), el('div', { class: 'muted', id: 'count' }),
      el('h2', { text: 'Metadata header' }), metaView(),
      el('div', { id: 'summary' }),
      el('div', { class: 'bar' }, [el('button', { class: 'primary', id: 'save', text: 'Save copy...', onclick: save }), el('button', { id: 'cancel', text: 'Close', onclick: () => vscode.postMessage({ type: 'close' }) })]),
      el('div', { class: 'status ' + S.statusKind, id: 'status', role: 'status', text: S.status }));
    table();
  }
  function flash(t) { setStatus(t, ''); }
  function setStatus(t, kind) { S.status = t; S.statusKind = kind || ''; const s = document.getElementById('status'); if (s) { s.textContent = t; s.className = 'status ' + S.statusKind; } }
  function save() {
    if (S.busy || check().errors.length) return;
    const tensors = []; S.rows.forEach((r, i) => { if (r.keep) tensors.push({ index: i, name: r.name, target: r.target }); });
    vscode.postMessage({ type: 'save', plan: { format: S.format, tensors, metadata: S.format === 'safetensors' ? S.meta.filter(m => m[0].trim() || m[1]) : [] } });
  }
  window.addEventListener('message', ev => {
    const m = ev.data; if (!m || typeof m !== 'object') return;
    if (m.type === 'busy') { S.busy = !!m.on; summary(); if (m.text) setStatus(m.text, ''); }
    else if (m.type === 'result') { S.busy = false; summary(); setStatus(String(m.text || ''), m.ok ? 'ok' : 'err'); }
  });
  render();
})();
</script></body></html>`;
}

/**
 * Opens the editor. onMessage(msg) gets {type:'save', plan} and {type:'close'} from the page.
 * @returns the WebviewPanel
 */
function openEditPanel({ vscode, viewType, title, data, onMessage }) {
  const panel = vscode.window.createWebviewPanel(viewType, title, { viewColumn: vscode.ViewColumn.Active, preserveFocus: false }, { enableScripts: true, localResourceRoots: [], retainContextWhenHidden: true });
  panel.webview.html = editHtml(data);
  panel.webview.onDidReceiveMessage(m => {
    if (!m || typeof m !== 'object' || (m.type !== 'save' && m.type !== 'close')) return undefined;
    return Promise.resolve(onMessage(m)).catch(e => { try { panel.webview.postMessage({ type: 'result', ok: false, text: e.message || String(e) }); } catch (x) { /* closed */ } });
  });
  return panel;
}

module.exports = { editHtml, openEditPanel, MAX_ROWS_SHOWN };
