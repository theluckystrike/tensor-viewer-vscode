'use strict';
// Host side of the Pro tools: the commands, the free tries, the progress notification and the report panel.
// The tools read the files and write only a report file the user picks in a save dialog, or (Save an edited copy)
// a new tensor file the user picks. The open file is never written.
// Free tries (PROVAL3, as for the older tools): every use is checked with pro.allowed() in any file, tab or session;
// a try is used only when the output is there (the summary shown, the copy written and read back). Escape, Cancel,
// an empty file or an error use no try.
const path = require('path');
const { createPro } = require('./pro');
const { compareModels } = require('./pro/compare');
const { scanModel } = require('./pro/scan');
const { describe } = require('./pro/describe');
const { render } = require('./pro/table');
const { openReportPanel } = require('./pro/panel');
const fs = require('fs');
const { checkPlan, writeCopy, verifyCopy, copyName, editorModel } = require('./pro/rewrite');
const { openEditPanel } = require('./pro/editPanel');
const { summarize, renderSummary } = require('./pro/summary');
const { openSummaryPanel } = require('./pro/summaryPanel');

const TENSOR_EXT = ['npy', 'npz', 'safetensors', 'gguf', 'pt', 'pth', 'ckpt', 'bin'];
// Gate builds only (esbuild define); release builds trust only the live key inside src/license.
const TEST_KEY = typeof __ZOVO_TEST_PUBKEY__ === 'string' ? __ZOVO_TEST_PUBKEY__ : ''; // eslint-disable-line no-undef

const isUri = u => !!u && typeof u === 'object' && typeof u.scheme === 'string' && typeof u.path === 'string';
const baseName = uri => path.posix.basename(uri.path);

/**
 * deps: { vscode, context, openSource(uri), openTensorFile(source, name) }
 * Returns { pro, state(), runCompare(modelA, nameA, uriA), runScan(model, name), runEdit(uri), runSummary(uri), onDidChange }
 */
function registerPro({ vscode, context, openSource, openTensorFile, prefix = 'tensorViewer', license }) {
  const pro = createPro({ vscode, context, prefix, testKey: TEST_KEY || undefined, license }); // license: tests only
  const show = () => vscode.workspace.getConfiguration(prefix).get('showProFeatures', true) !== false;
  const state = () => ({ show: show() || pro.licensed, licensed: pro.licensed, trials: pro.trials() });

  function activeUri() {
    const tab = vscode.window.tabGroups.activeTabGroup.activeTab;
    const input = tab && tab.input;
    if (input && isUri(input.uri)) return input.uri;
    const ed = vscode.window.activeTextEditor;
    return ed ? ed.document.uri : null;
  }

  /** The uri when it names a tensor file, else null (then the command asks for a file). */
  const tensorUri = u => (u && TENSOR_EXT.includes(path.posix.extname(u.path).slice(1).toLowerCase()) ? u : null);

  async function pickFile(title, openLabel, near) {
    const r = await vscode.window.showOpenDialog({ canSelectMany: false, openLabel, title, defaultUri: near ? vscode.Uri.joinPath(near, '..') : undefined,
      filters: { 'Tensor files': TENSOR_EXT, 'All files': ['*'] } });
    return r && r[0] ? r[0] : null;
  }

  async function openModel(uri) {
    const source = await openSource(uri);
    try { return { source, model: await openTensorFile(source, baseName(uri)) }; } catch (e) { await source.close(); throw e; }
  }

  async function withProgress(title, fn) {
    return vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title, cancellable: true }, async (progress, token) => {
      let last = 0;
      const report = (f, text) => { const pct = Math.floor(f * 100); if (pct > last) { progress.report({ increment: pct - last, message: text }); last = pct; } };
      return fn({ cancelled: () => token.isCancellationRequested, progress: report });
    });
  }

  function showReport(report, near) {
    const desc = describe(report);
    const title = report.kind === 'compare' ? `Compare: ${report.fileA} vs ${report.fileB}` : `Scan: ${report.file}`;
    const stem = (report.kind === 'compare' ? `compare-${report.fileA}-vs-${report.fileB}` : `scan-${report.file}`).replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 120);
    const sources = [near].concat(report._uris || []).filter(Boolean).map(u => u.toString());
    return openReportPanel({ vscode, viewType: `${prefix}.proReport`, title, desc, onSave: async format => {
      const ext = format === 'md' ? 'md' : format;
      const target = await vscode.window.showSaveDialog({
        defaultUri: near ? vscode.Uri.joinPath(near, '..', `${stem}.${ext}`) : undefined,
        filters: format === 'csv' ? { CSV: ['csv'] } : format === 'md' ? { Markdown: ['md'] } : { JSON: ['json'] },
        saveLabel: 'Save report', title: 'Save the report',
      });
      if (!target) return;
      if (sources.includes(target.toString())) { vscode.window.showErrorMessage('Pick another file name. The report never writes over a tensor file.'); return; }
      await vscode.workspace.fs.writeFile(target, Buffer.from(render(format, desc, report), 'utf8'));
      const a = await vscode.window.showInformationMessage(`Saved ${baseName(target)}.`, 'Open');
      if (a === 'Open') await vscode.commands.executeCommand('vscode.open', target);
    } });
  }

  /** Compare an open model (A) with a file the user picks (B), or two files. */
  async function runCompare(modelA, nameA, uriA, uriB) {
    if (!(await pro.allowed('compare'))) return;
    let a = modelA ? { model: modelA, source: null } : null;
    if (!a) {
      if (!uriA) uriA = await pickFile('Compare: pick the first file (A)', 'Pick A');
      if (!uriA) return;
    }
    if (!uriB) uriB = await pickFile(`Compare ${nameA || baseName(uriA)} with...`, 'Compare', uriA);
    if (!uriB) return;
    let b = null;
    try {
      if (!a) a = await openModel(uriA);
      b = await openModel(uriB);
    } catch (e) {
      if (a && a.source) await a.source.close();
      vscode.window.showErrorMessage(`Could not open the file for the compare. ${e.message || e}`);
      return;
    }
    await pro.useTrial('compare');
    const nA = nameA || baseName(uriA), nB = baseName(uriB);
    try {
      const report = await withProgress(`Comparing ${nA} with ${nB}`, o => compareModels(a.model, b.model, nA, nB, o));
      report._uris = [uriA, uriB];
      showReport(report, uriA);
      return report;
    } catch (e) {
      vscode.window.showErrorMessage(`The compare stopped. ${e.message || e}`);
    } finally {
      if (a.source) await a.source.close();
      await b.source.close();
    }
  }

  /** Scan every tensor of an open model, or of a file. */
  async function runScan(model, name, uri) {
    if (!(await pro.allowed('scan'))) return;
    let opened = null;
    if (!model) {
      if (!uri) uri = await pickFile('Scan all tensors of a file', 'Scan');
      if (!uri) return;
      try { opened = await openModel(uri); } catch (e) { vscode.window.showErrorMessage(`Could not open ${baseName(uri)}. ${e.message || e}`); return; }
      model = opened.model; name = baseName(uri);
    }
    // Nothing readable (a pickle the viewer would not run, a damaged or empty file): say so and keep the free try.
    if (!(model.tensors || []).some(t => t.readable)) {
      if (opened) await opened.source.close();
      vscode.window.showWarningMessage(`${name} has no tensor values this viewer can read, so there is nothing to scan. Your free try was not used.`);
      return;
    }
    await pro.useTrial('scan');
    try {
      const report = await withProgress(`Scanning every tensor of ${name}`, o => scanModel(model, name, o));
      report._uris = uri ? [uri] : [];
      showReport(report, uri);
      return report;
    } catch (e) {
      vscode.window.showErrorMessage(`The scan stopped. ${e.message || e}`);
    } finally {
      if (opened) await opened.source.close();
    }
  }

  const sizeText = n => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : n < 1073741824 ? `${(n / 1048576).toFixed(1)} MB` : `${(n / 1073741824).toFixed(2)} GB`);
  const sameFile = (a, b) => a.toString() === b.toString() || (a.scheme === 'file' && b.scheme === 'file' && path.resolve(a.fsPath) === path.resolve(b.fsPath));

  /** PROVAL3: summary by module and dtype of a file (header data only). */
  async function runSummary(uri) {
    if (!(await pro.allowed('summary'))) return;
    if (!uri) uri = await pickFile('Summary by module and dtype of a file', 'Summarize');
    if (!uri) return;
    let opened;
    try { opened = await openModel(uri); } catch (e) { vscode.window.showErrorMessage(`Could not open ${baseName(uri)}. ${e.message || e}`); return; }
    const name = baseName(uri);
    try {
      if (!(opened.model.tensors || []).length) {
        vscode.window.showWarningMessage(`${name} has no tensors, so there is no summary to show. Your free try was not used.`);
        return;
      }
      const report = summarize(opened.model, name);
      const stem = `summary-${name}`.replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 120);
      openSummaryPanel({ vscode, viewType: `${prefix}.proSummary`, title: `Summary: ${name}`, report, onSave: async format => {
        const ext = format;
        const target = await vscode.window.showSaveDialog({
          defaultUri: vscode.Uri.joinPath(uri, '..', `${stem}.${ext}`),
          filters: format === 'csv' ? { CSV: ['csv'] } : format === 'md' ? { Markdown: ['md'] } : { JSON: ['json'] },
          saveLabel: 'Save summary', title: 'Save the summary',
        });
        if (!target) return;
        if (sameFile(target, uri)) { vscode.window.showErrorMessage('Pick another file name. The summary never writes over a tensor file.'); return; }
        await vscode.workspace.fs.writeFile(target, Buffer.from(renderSummary(format, report), 'utf8'));
        const a = await vscode.window.showInformationMessage(`Saved ${baseName(target)}.`, 'Open');
        if (a === 'Open') await vscode.commands.executeCommand('vscode.open', target);
      } });
      await pro.useTrial('summary');
      return report;
    } catch (e) {
      vscode.window.showErrorMessage(`The summary stopped. ${e.message || e}`);
    } finally {
      await opened.source.close();
    }
  }

  /** Write the copy to target (a temp file renamed at the end on disk; one write elsewhere, up to 512 MB). */
  async function writeTarget(checked, target, token, report) {
    const opts = { cancelled: () => token.isCancellationRequested, progress: report };
    if (target.scheme === 'file') {
      const tmp = `${target.fsPath}.part-${process.pid}-${Date.now()}`;
      const fh = await fs.promises.open(tmp, 'wx');
      let r = { done: false };
      try {
        r = await writeCopy(checked, async b => { await fh.write(b); }, opts);
        await fh.close();
        if (r.done) await fs.promises.rename(tmp, target.fsPath);
      } finally {
        await fh.close().catch(() => {});
        if (!r.done) await fs.promises.unlink(tmp).catch(() => {});
      }
      return r;
    }
    const chunks = [];
    let n = 0;
    const r = await writeCopy(checked, async b => {
      n += b.length;
      if (n > 512 * 1048576) throw new Error('Files outside local disk are written in one piece, up to 512 MB. Save to a local folder instead.');
      chunks.push(Buffer.from(b));
    }, opts);
    if (r.done) await vscode.workspace.fs.writeFile(target, Buffer.concat(chunks));
    return r;
  }

  /** PROVAL3: Save an edited copy. Opens the editor; each Save checks the try again and writes a NEW file. */
  async function runEdit(uri) {
    if (!(await pro.allowed('edit'))) return;
    if (!uri) uri = await pickFile('Save an edited copy of a file', 'Edit a copy');
    if (!uri) return;
    let opened;
    try { opened = await openModel(uri); } catch (e) { vscode.window.showErrorMessage(`Could not open ${baseName(uri)}. ${e.message || e}`); return; }
    const name = baseName(uri);
    const model = opened.model;
    const data = editorModel(model, name);
    if (!data.tensors.some(t => t.per.safetensors.writable || t.per.npz.writable)) {
      await opened.source.close();
      vscode.window.showWarningMessage(`${name} has no tensor this viewer can copy, so there is nothing to save. Your free try was not used.`);
      return;
    }
    let stat0 = null;
    try { stat0 = await vscode.workspace.fs.stat(uri); } catch (e) { stat0 = null; }
    let busy = false, closed = false;
    const panel = openEditPanel({ vscode, viewType: `${prefix}.proEdit`, title: `Edit a copy: ${name}`, data, onMessage: async m => {
      if (m.type === 'close') { panel.dispose(); return; }
      if (busy) return;
      busy = true;
      const post = x => { if (!closed) panel.webview.postMessage(x); };
      try { await saveOnce(m.plan, post); } finally { busy = false; if (closed) opened.source.close(); }
    } });
    // A save in progress keeps the source open until it ends.
    panel.onDidDispose(() => { closed = true; if (!busy) opened.source.close(); });

    async function saveOnce(plan, post) {
      // Every save is a use: checked again here, so a try used in another tab or file is seen.
      if (!(await pro.allowed('edit'))) { post({ type: 'result', ok: false, text: 'Not saved. Save an edited copy is part of Zovo Pro.' }); return; }
      const checked = checkPlan(model, plan);
      if (!checked.ok) { post({ type: 'result', ok: false, text: checked.errors.slice(0, 5).join(' ') }); return; }
      try {
        const st = await vscode.workspace.fs.stat(uri);
        if (stat0 && (st.size !== stat0.size || st.mtime !== stat0.mtime)) { post({ type: 'result', ok: false, text: `${name} changed on disk since this editor opened. Close it and open the editor again.` }); return; }
      } catch (e) { /* a file that cannot be stat'ed is read as it was opened */ }
      const target = await vscode.window.showSaveDialog({
        defaultUri: vscode.Uri.joinPath(uri, '..', copyName(name, checked.format)),
        filters: checked.format === 'npz' ? { 'NumPy .npz': ['npz'] } : { Safetensors: ['safetensors'] },
        saveLabel: 'Save copy', title: `Save the edited copy of ${name}`,
      });
      if (!target) { post({ type: 'result', ok: false, text: 'Not saved. No free try was used.' }); return; }
      if (sameFile(target, uri)) {
        const text = `Pick another file name. Save an edited copy never writes over ${name}.`;
        vscode.window.showErrorMessage(text); post({ type: 'result', ok: false, text }); return;
      }
      const label = baseName(target);
      post({ type: 'busy', on: true, text: `Saving ${label}...` });
      let r;
      try {
        r = await withProgress(`Saving ${label}`, o => writeTarget(checked, target, { get isCancellationRequested() { return o.cancelled(); } }, o.progress));
      } catch (e) {
        const text = `Could not save ${label}. ${e.message || e} Nothing was written; no free try was used.`;
        vscode.window.showErrorMessage(text); post({ type: 'result', ok: false, text }); return;
      }
      if (!r.done) { post({ type: 'result', ok: false, text: 'Saving was stopped. Nothing was written; no free try was used.' }); return; }
      // Read the copy back with the viewer's own reader before the try counts.
      let v;
      try {
        const back = await openModel(target);
        try { v = await verifyCopy(checked, back.model); } finally { await back.source.close(); }
      } catch (e) { v = { ok: false, problems: [e.message || String(e)] }; }
      if (!v.ok) {
        const text = `${label} was written but did not read back as planned: ${v.problems.slice(0, 3).join(' ')} No free try was used.`;
        vscode.window.showErrorMessage(text); post({ type: 'result', ok: false, text }); return;
      }
      await pro.useTrial('edit');
      const inf = r.overflow ? ` ${r.overflow.toLocaleString('en-US')} values were too large for the new type and became Inf (${Object.keys(r.perTensor).slice(0, 3).join(', ')}${Object.keys(r.perTensor).length > 3 ? ', ...' : ''}).` : '';
      const text = `Saved ${label}: ${checked.items.length.toLocaleString('en-US')} tensors, ${sizeText(r.written)}. It reads back in the viewer.${inf}`;
      post({ type: 'result', ok: true, text });
      const a = await (r.overflow ? vscode.window.showWarningMessage(text, 'Open copy') : vscode.window.showInformationMessage(text, 'Open copy'));
      if (a === 'Open copy') await vscode.commands.executeCommand('vscode.openWith', target, 'tensorViewer.view');
      return { target, checked, result: r, verify: v };
    }
    return panel;
  }

  context.subscriptions.push(
    vscode.commands.registerCommand(`${prefix}.saveEditedCopy`, arg => runEdit(isUri(arg) ? arg : tensorUri(activeUri()))),
    vscode.commands.registerCommand(`${prefix}.moduleSummary`, arg => runSummary(isUri(arg) ? arg : tensorUri(activeUri()))),
    vscode.commands.registerCommand(`${prefix}.compareFiles`, (arg, list) => {
      const two = Array.isArray(list) && list.length >= 2 && list.every(isUri) ? list : null;
      if (two) return runCompare(null, null, two[0], two[1]);
      return runCompare(null, null, isUri(arg) ? arg : tensorUri(activeUri()));
    }),
    vscode.commands.registerCommand(`${prefix}.scanTensors`, arg => runScan(null, null, isUri(arg) ? arg : tensorUri(activeUri()))),
    vscode.window.registerUriHandler({ handleUri: uri => pro.handleUri(uri) }),
  );
  return { pro, state, runCompare, runScan, runEdit, runSummary, onDidChange: pro.onDidChange };
}

module.exports = { registerPro, TENSOR_EXT };
