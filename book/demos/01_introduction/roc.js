// From threshold to ROC curve (slides "Which mistake is worse? (1/2), (2/2)", "Performance Evaluation (cont.)",
// "From Threshold to ROC Curve"): negatives N(0, 1), positives N(d, 1), decide "positive" if x > θ.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, trace, bars } = PR;
  const ui = layout(el, {
    title: 'One threshold, two errors -- and the ROC curve',
    caption: 'Left: densities of the negatives (orange, healthy) and the positives (blue, ill), threshold θ. Blue area: false ' +
      'negatives (ill, but x ≤ θ), orange area: false positives (healthy, but x > θ). Right: the ROC curve (true positive ' +
      'rate over false positive rate) for all θ; the black dot is the current θ, the shaded area the AUC. Bottom left: expected ' +
      'cost (equal priors) of every θ for the chosen cost ratio, green ring: the cheapest θ. Bottom right: the two error rates.',
  });
  const dens = new Plot(ui.stage, { width: 380, height: 250, xlim: [-3, 6], ylim: [0, 0.45], xlabel: 'x (e.g. eye pressure)', ylabel: 'p(x|y)' });
  const roc = new Plot(ui.stage, { width: 280, height: 250, xlim: [0, 1], ylim: [0, 1], equal: true, xlabel: 'FPR = 1 − specificity', ylabel: 'TPR' });
  const costT = trace(ui.stage, { width: 380, height: 170, xlabel: 'θ', ylabel: 'expected cost' });
  const errB = bars(ui.stage, { width: 280, height: 170, ylabel: '%', ymax: 115, format: (v) => fmt(v, 3) + ' %' });
  const th = slider(ui.controls, 'threshold θ', { min: -2, max: 5, step: 0.01, value: 1.6 }, draw);
  const d = slider(ui.controls, 'separation d (mean of positives)', { min: 0, max: 4, step: 0.05, value: 2.5 }, draw);
  const lc = slider(ui.controls, 'cost of a miss : false alarm', { min: -1, max: 1.5, step: 0.05, value: 0, format: (v) => fmt(10 ** v, 3) + ' : 1' }, draw);
  button(ui.controls, 'θ with minimal cost', () => { const dd = d.get(); if (dd > 0.01) th.set(Math.max(-2, Math.min(5, dd / 2 - Math.log(10 ** lc.get()) / dd))); draw(); });
  const Phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), q = 0.3989422804 * Math.exp(-x * x / 2); const p = q * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x > 0 ? 1 - p : p; };
  const g = (x, m) => Math.exp(-0.5 * (x - m) ** 2) / Math.sqrt(2 * Math.PI);
  const area = (f, a, b) => [[a, 0], ...Array.from({ length: 61 }, (_, i) => { const x = a + (b - a) * i / 60; return [x, f(x)]; }), [b, 0]];
  function draw() {
    const t = th.get(), m = d.get(), c = 10 ** lc.get();
    const tpr = 1 - Phi(t - m), fpr = 1 - Phi(t), fnr = 1 - tpr;
    dens.clear();
    if (t > -3) dens.line(area((x) => g(x, m), -3, Math.min(t, 6)), { fill: alpha(C.base, 0.35), width: 0 });
    if (t < 6) dens.line(area((x) => g(x, 0), Math.max(t, -3), 6), { fill: alpha(C.orange, 0.35), width: 0 });
    dens.axes({ yticks: [0, 0.2, 0.4] });
    dens.fn((x) => g(x, 0), { color: C.orange, width: 2.5 });
    dens.fn((x) => g(x, m), { color: C.base, width: 2.5 });
    dens.line([[t, 0], [t, 0.43]], { color: C.black, width: 2, dash: [6, 4] });
    dens.text(t, 0.44, 'θ', { align: 'center' });
    roc.clear();
    const curve = Array.from({ length: 201 }, (_, i) => { const s = 8 - i * 0.065; return [1 - Phi(s), 1 - Phi(s - m)]; });
    roc.line([[1, 0], [0, 0], ...curve, [1, 1]], { fill: alpha(C.base, 0.15), width: 0 });
    roc.axes();
    roc.line([[0, 0], [1, 1]], { color: C.gray, width: 1, dash: [4, 4] });
    roc.line(curve, { color: C.base, width: 2.5 });
    roc.point(fpr, tpr, { color: C.black, r: 5 });
    const auc = Phi(m / Math.SQRT2);
    roc.text(0.55, 0.3, 'AUC = ' + fmt(auc, 3), { size: 12 });
    roc.tag(fpr + 0.03, tpr - 0.03, `(${fmt(fpr, 2)}, ${fmt(tpr, 2)})`, { baseline: 'top', size: 11 });
    // expected cost of every threshold (equal priors): 0.5 (c · P(miss) + P(false alarm))
    const costOf = (u) => 0.5 * (c * Phi(u - m) + 1 - Phi(u));
    const TS = Array.from({ length: 141 }, (_, i) => -2 + i * 0.05), cs = TS.map(costOf);
    const best = m > 0.01 ? Math.max(-2, Math.min(5, m / 2 - Math.log(c) / m)) : (c > 1 ? -2 : 5);
    const cmax = Math.max(...cs) * 1.35;
    costT.update([{ points: TS.map((u, i) => [u, cs[i]]), color: C.black }], { xlim: [-2, 5], ylim: [0, cmax], mark: t });
    costT.plot.point(t, costOf(t), { color: C.black, r: 4.5 });
    costT.plot.point(best, costOf(best), { color: C.green, shape: 'ring', r: 7 });
    costT.plot.tag(5, cmax, `θ = ${fmt(t)}: cost ${fmt(costOf(t), 3)} (best θ = ${fmt(best, 2)})`, { align: 'right', baseline: 'top', size: 10 });
    errB.update([{ label: 'missed ill (FNR)', value: 100 * fnr, color: C.base }, { label: 'false alarms (FPR)', value: 100 * fpr, color: C.orange }]);
    ui.readout.textContent = '';
  }
  draw();
}
