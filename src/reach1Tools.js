'use strict';
// REACH1 (wave18 REACHA): the Pro tools in the viewer's "Pro tools" row and in the Explorer right-click menu.
// id = the feature id of the free tries (src/pro FEATURES). ctx = the command run from the Explorer with the file
// (and the selection), view = the command run from the row on the open file. menu.replace = the older Explorer entry
// of the same tool, so each tool has one entry (same place, same when clause).
const PREFIX = 'tensorViewer';
const TOOLS = [
  { id: 'scan', title: 'Scan Tensors for NaN, Inf and Zeros', ctx: 'tensorViewer.scanTensors', view: 'tensorViewer.scanTensors', menu: { replace: 'tensorViewer.scanTensors' } },
  { id: 'compare', title: 'Compare Two Checkpoints', ctx: 'tensorViewer.compareFiles', view: 'tensorViewer.compareFiles', menu: { replace: 'tensorViewer.compareFiles' } },
  // PROVAL3: the two new tools; their Explorer entries are the zovoPro commands themselves (no older entry).
  { id: 'edit', title: 'Save Edited Copy', ctx: 'tensorViewer.saveEditedCopy', view: 'tensorViewer.saveEditedCopy' },
  { id: 'summary', title: 'Summary by Module and Dtype', ctx: 'tensorViewer.moduleSummary', view: 'tensorViewer.moduleSummary' },
];
module.exports = { PREFIX, TOOLS };
