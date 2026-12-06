// Performance evaluation with the confusion matrix (slides "Performance Evaluation", worked example "a rare class",
// "Which Cells Over Which Cells?", "More performance measures"): 1000 patients, N_1 of them ill (positive).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, fmt, alpha } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'Confusion matrix: which cells over which cells?',
    caption: 'Rows: reference (truth), columns: hypothesis (decision), positive = ill. Dark cells: numerator of the selected ' +
      'measure, light cells: the rest of its denominator. Right: all measures for the current classifier (in %). ' +
      'Set the classifier with the sliders or with the buttons of the worked example.',
  });
  const mat = new Plot(ui.stage, { width: 300, height: 280, xlim: [-0.9, 2.3], ylim: [-0.5, 2.6] });
  const bars = new Plot(ui.stage, { width: 400, height: 280, xlim: [0, 7], ylim: [0, 100], ylabel: '%' });
  const n1 = slider(ui.controls, 'ill patients N₁ (of 1000)', { min: 1, max: 500, step: 1, value: 10, format: (v) => v.toFixed(0) }, draw);
  const rec = slider(ui.controls, 'recall (share of the ill found)', { min: 0, max: 1, step: 0.01, value: 0.8 }, draw);
  const fpr = slider(ui.controls, 'false alarm rate', { min: 0, max: 1, step: 0.0005, value: 50 / 990, format: (v) => fmt(v, 3) }, draw);
  const meas = sel(ui.controls, 'highlight', [['recall', 'recall'], ['spec', 'specificity'], ['prec', 'precision'], ['acc', 'accuracy'], ['f', 'F-measure']], 'recall', draw);
  const set = (a, b, c) => { n1.set(a); rec.set(b); fpr.set(c); draw(); };
  button(ui.controls, 'A: always "healthy"', () => set(10, 0, 0));
  button(ui.controls, 'B: worked example', () => set(10, 0.8, 50 / 990));
  button(ui.controls, '"everyone is ill"', () => set(10, 1, 1));
  function draw() {
    const N1 = n1.get(), N2 = 1000 - N1, TP = Math.round(rec.get() * N1), FN = N1 - TP, FP = Math.round(fpr.get() * N2), TN = N2 - FP;
    // cells [row 0 = ref +, row 1 = ref -][col 0 = hyp +, col 1 = hyp -]
    const cell = [[TP, FN], [FP, TN]];
    const H = { recall: [[[0, 0]], [[0, 1]]], spec: [[[1, 1]], [[1, 0]]], prec: [[[0, 0]], [[1, 0]]],
      acc: [[[0, 0], [1, 1]], [[0, 1], [1, 0]]], f: [[[0, 0]], [[0, 1], [1, 0]]] }[meas.get()];
    mat.clear();
    for (let r = 0; r < 2; r++) for (let c = 0; c < 2; c++) {
      const dark = H[0].some(([a, b]) => a === r && b === c), light = H[1].some(([a, b]) => a === r && b === c);
      const x0 = c, y0 = 1 - r;
      mat.line([[x0, y0], [x0 + 1, y0], [x0 + 1, y0 + 1], [x0, y0 + 1]], { color: C.gray, width: 1, fill: dark ? C.base : light ? alpha(C.base, 0.25) : '#fff' });
      mat.text(x0 + 0.5, y0 + 0.6, String(cell[r][c]), { align: 'center', size: 18, color: dark ? '#fff' : C.black });
      mat.text(x0 + 0.5, y0 + 0.25, [['TP', 'FN'], ['FP', 'TN']][r][c], { align: 'center', size: 11, color: dark ? '#fff' : C.gray });
    }
    mat.text(1, 2.35, 'hypothesis', { align: 'center', color: C.gray }); mat.text(0.5, 2.1, '+ (ill)', { align: 'center', size: 11 }); mat.text(1.5, 2.1, '− (healthy)', { align: 'center', size: 11 });
    mat.text(-0.05, 1.5, '+ (ill)', { align: 'right', size: 11 }); mat.text(-0.05, 0.5, '−', { align: 'right', size: 11 });
    mat.text(-0.55, 1.0, 'ref.', { align: 'center', color: C.gray });
    mat.text(2.05, 1.5, String(N1), { size: 11, color: C.gray }); mat.text(2.05, 0.5, String(N2), { size: 11, color: C.gray });
    mat.text(0.5, -0.25, String(TP + FP), { align: 'center', size: 11, color: C.gray }); mat.text(1.5, -0.25, String(FN + TN), { align: 'center', size: 11, color: C.gray });
    const q = (a, b) => (b > 0 ? a / b : 0);
    const r = q(TP, TP + FN), sp = q(TN, TN + FP), p = q(TP, TP + FP), acc = (TP + TN) / 1000, uar = (r + sp) / 2, F = q(2 * r * p, r + p);
    const vals = [['RR/acc', acc], ['UAR', uar], ['recall', r], ['specif.', sp], ['precision', p], ['F', F], ['(r+p)/2', (r + p) / 2]];
    bars.clear().axes({ xticks: [], yticks: [0, 25, 50, 75, 100] });
    vals.forEach(([name, v], i) => {
      bars.line([[i + 0.15, 0], [i + 0.15, 100 * v], [i + 0.85, 100 * v], [i + 0.85, 0]], { color: i === 6 ? C.gray : C.base, width: 1, fill: alpha(i === 6 ? C.gray : C.base, 0.6) });
      bars.text(i + 0.5, Math.min(100 * v + 4, 96), fmt(100 * v, 3), { align: 'center', size: 11 });
      bars.text(i + 0.5, -6, name, { align: 'center', size: 10, color: C.black });
    });
    // the highlighted measure as a fraction of cell counts (one short line)
    ui.readout.textContent = {
      recall: `recall = TP/(TP + FN) = ${TP}/${TP + FN} = ${fmt(r, 3)}`,
      spec: `specificity = TN/(TN + FP) = ${TN}/${TN + FP} = ${fmt(sp, 3)}`,
      prec: `precision = TP/(TP + FP) = ${TP}/${TP + FP} = ${fmt(p, 3)}`,
      acc: `accuracy (RR) = (TP + TN)/1000 = ${TP + TN}/1000 = ${fmt(acc, 3)}`,
      f: `F = 2·TP/(2·TP + FP + FN) = ${2 * TP}/${2 * TP + FP + FN} = ${fmt(F, 3)}`,
    }[meas.get()];
  }
  draw();
}
