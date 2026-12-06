// Estimating and comparing classifiers (slides "Estimating and Comparing Classifiers", "Cross-Validation (cont.)" --
// binomial uncertainty; ROC/TPR/FPR from "Introduction"): a classifier score with a threshold, its ROC curve, and the
// statistical uncertainty σ = √(e(1 − e)/m_t) of an error rate measured on m_t test samples.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Threshold, ROC curve and the error bar of a test error',
    caption: 'Left: score densities of class −1 (orange) and class +1 (blue), equal priors; decide +1 right of the threshold. ' +
      'Shaded: false positives (orange) and misses (blue). Right: the ROC curve (true-positive rate over false-positive rate); ' +
      'the dot is the current threshold.',
  });
  const L = new Plot(ui.stage, { width: 360, height: 260, xlim: [-4, 6], ylim: [0, 0.45], xlabel: 'score', ylabel: 'density' });
  const R = new Plot(ui.stage, { width: 280, height: 280, xlim: [0, 1], ylim: [0, 1], equal: true, xlabel: 'FPR', ylabel: 'TPR' });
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
    ui.readout.textContent = `TPR = ${fmt(tpr, 3)},  FPR = ${fmt(fpr, 3)},  error e = ${fmt(e, 3)};  AUC = ${fmt(auc, 3)}  --  ` +
      `measured on m_t = ${m} test samples: σ = √(e(1−e)/m_t) = ${fmt(s, 2)}, i.e. e ≈ ${fmt(e, 2)} ± ${fmt(1.96 * s, 2)} (95 %)`;
  }
  draw();
}
