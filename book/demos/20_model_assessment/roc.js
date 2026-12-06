// Estimating and comparing classifiers (slides "Estimating and Comparing Classifiers", "Cross-Validation (cont.)" --
// binomial uncertainty; ROC/TPR/FPR from "Introduction"): a classifier score with a threshold, its ROC curve, and the
// statistical uncertainty σ = √(e(1 − e)/m_t) of an error rate measured on m_t test samples.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, gaussPdf, trace } = PR;
  const ui = layout(el, {
    title: 'Threshold, ROC curve and the error bar of a test error',
    caption: 'Left: score densities of class −1 (orange) and class +1 (blue), equal priors; decide +1 right of the threshold. ' +
      'Shaded: false positives (orange) and misses (blue). Right: the ROC curve (true-positive rate over false-positive rate); ' +
      'the dot is the current threshold. Bottom: the test error e of this threshold with its 95 % error bar ±1.96σ, ' +
      'σ = √(e(1 − e)/m_t), over the number of test samples m_t (dashed: the current m_t).',
  });
  const L = new Plot(ui.stage, { width: 360, height: 260, xlim: [-4, 6], ylim: [0, 0.45], xlabel: 'score', ylabel: 'density' });
  const R = new Plot(ui.stage, { width: 280, height: 280, xlim: [0, 1], ylim: [0, 1], equal: true, xlabel: 'FPR', ylabel: 'TPR' });
  const eb = trace(ui.stage, { width: 460, height: 190, xlabel: 'test samples m_t', ylabel: 'measured error e ± 1.96σ' });
  const dp = slider(ui.controls, 'class distance d′', { min: 0, max: 4, step: 0.1, value: 2 }, draw);
  const th = slider(ui.controls, 'threshold', { min: -3, max: 5, step: 0.05, value: 1 }, draw);
  const mt = slider(ui.controls, 'test samples m_t', { min: 20, max: 2000, step: 10, value: 100, format: (v) => v.toFixed(0) }, draw);
  const erfc = (z) => { const t = 1 / (1 + 0.3275911 * Math.abs(z)); const y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z); return z >= 0 ? y : 2 - y; };
  const up = (t) => 0.5 * erfc(t / Math.SQRT2);          // P(N(0,1) > t)
  function draw() {
    const d = dp.get(), t = th.get(), m = mt.get();
    const tpr = up(t - d), fpr = up(t), e = 0.5 * (1 - tpr) + 0.5 * fpr, s = Math.sqrt(e * (1 - e) / m);
    L.clear();
    L.field((x, y) => (x > t && y < gaussPdf(x, 0, 1) ? alpha(C.orange, .4) : x <= t && y < gaussPdf(x, d, 1) ? alpha(C.base, .4) : null), 3);
    L.axes();
    L.fn((x) => gaussPdf(x, 0, 1), { color: C.orange, width: 2 });
    L.fn((x) => gaussPdf(x, d, 1), { color: C.base, width: 2 });
    L.line([[t, 0], [t, 0.45]], { color: C.black, width: 2 });
    R.clear().axes();
    R.line([[0, 0], [1, 1]], { color: C.lightgray, width: 1, dash: [4, 4] });
    const roc = []; for (let u = 8; u >= -6; u -= 0.05) roc.push([up(u), up(u - d)]);
    R.line(roc, { color: C.blue, width: 2.5 });
    R.point(fpr, tpr, { color: C.red, r: 5 });
    const auc = 1 - up(d / Math.SQRT2);
    R.tag(Math.min(fpr + 0.04, 0.46), Math.max(tpr - 0.04, 0.2), `TPR ${fmt(tpr, 3)}, FPR ${fmt(fpr, 3)}`, { baseline: 'top', size: 10, color: C.red });
    R.tag(0.98, 0.02, `AUC = ${fmt(auc, 3)}`, { align: 'right', baseline: 'bottom', size: 10, color: C.blue });
    // error bar band over m_t
    const ms = Array.from({ length: 100 }, (_, i) => 20 + i * 1980 / 99), band = (k) => ms.map((mm) => [mm, e + k * 1.96 * Math.sqrt(e * (1 - e) / mm)]);
    eb.update([{ points: band(1), color: C.light }, { points: band(-1), color: C.light }, { points: [[20, e], [2000, e]], color: C.black }],
      { mark: m, xlim: [0, 2000], ylim: [Math.max(0, e - 0.3), Math.min(1, e + 0.3) + 0.08] });
    eb.plot.line(band(1).concat(band(-1).reverse()), { color: C.light, width: 0, fill: alpha(C.light, 0.25) });
    eb.plot.line([[m, e - 1.96 * s], [m, e + 1.96 * s]], { color: C.red, width: 3 });
    eb.plot.point(m, e, { color: C.red, r: 4 });
    eb.plot.tag(m + (m > 1300 ? -30 : 30), e + 1.96 * s, `e = ${fmt(e, 2)} ± ${fmt(1.96 * s, 2)}`, { align: m > 1300 ? 'right' : 'left', baseline: 'bottom', color: C.red, size: 11 });
    ui.readout.textContent = '';
  }
  draw();
}
