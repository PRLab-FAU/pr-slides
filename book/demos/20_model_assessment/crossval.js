// K-fold cross-validation (slides "Cross-Validation", "Cross-Validation (cont.)"): k-NN on m = 60 samples; each sample is
// tested exactly once by a classifier trained on the other K − 1 folds. The CV error tracks the true error, the
// training (resubstitution) error does not; K = m is leave-one-out (the jackknife of the accuracy).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Choosing k of k-NN by cross-validation',
    caption: 'Left: training data (blue dots y = +1, orange squares y = −1) and the k-NN decision regions for the current k; ' +
      'rings: the test fold of the first CV run. Right, over k: training error (black), K-fold CV estimate (orange) and the ' +
      'true error on 2000 fresh test samples (blue); orange band: ± one binomial σ = √(e(1 − e)/m) of the CV estimate; ' +
      'green ring: the k that CV picks. Values: the current k (dashed).',
  });
  const L = new Plot(ui.stage, { width: 340, height: 320, xlim: [-3.5, 3.5], ylim: [-3.5, 3.5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { width: 340, height: 320, xlim: [0, 30], ylim: [0, 0.62], xlabel: 'k (neighbours)', ylabel: 'error' });
  const Ks = select(ui.controls, 'folds K', [['2', '2'], ['5', '5'], ['10', '10'], ['m', 'm (leave-one-out)']], '5', () => { cv(); draw(); }); Ks.set('5');
  const kk = slider(ui.controls, 'k', { min: 1, max: 29, step: 2, value: 1, format: (v) => v.toFixed(0) }, draw);
  let seed = 1;
  button(ui.controls, 'New training sample', () => { seed++; data(); cv(); draw(); });
  const KS = Array.from({ length: 15 }, (_, i) => 2 * i + 1), m = 60;
  const gen = (r, y) => [0.8 * y + 1.1 * r.normal(), 0.8 * y + 1.1 * r.normal(), y];
  let X = [], T = [], fold = [], curves = [];
  function data() {
    const r = rng(seed); X = Array.from({ length: m }, (_, i) => gen(r, i % 2 ? 1 : -1));
    const rt = rng(999); T = Array.from({ length: 2000 }, (_, i) => gen(rt, i % 2 ? 1 : -1));
  }
  // predictions of k-NN for all k in KS: labels of the neighbours sorted by distance, cumulative votes
  function predictAll(p, train) {
    const d = train.map((q) => [(q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2, q[2]]).sort((a, b) => a[0] - b[0]);
    const out = []; let v = 0, j = 0;
    for (const k of KS) { while (j < k && j < d.length) v += d[j++][1]; out.push(v >= 0 ? 1 : -1); }
    return out;
  }
  function cv() {
    const K = Ks.get() === 'm' ? m : +Ks.get(), order = rng(seed + 50).shuffle([...Array(m).keys()]);
    fold = new Array(m); order.forEach((i, pos) => { fold[i] = pos % K; });
    const eCV = new Array(KS.length).fill(0), eTr = new Array(KS.length).fill(0), eTe = new Array(KS.length).fill(0);
    X.forEach((p, i) => {
      predictAll(p, X.filter((_, j) => fold[j] !== fold[i])).forEach((y, k) => { if (y !== p[2]) eCV[k]++; });
      predictAll(p, X).forEach((y, k) => { if (y !== p[2]) eTr[k]++; });
    });
    for (const p of T) predictAll(p, X).forEach((y, k) => { if (y !== p[2]) eTe[k]++; });
    curves = KS.map((k, i) => [k, eTr[i] / m, eCV[i] / m, eTe[i] / T.length]);
  }
  function draw() {
    const k = kk.get(), ki = KS.indexOf(k);
    L.clear();
    L.field((u, v) => (predictAll([u, v], X)[ki] > 0 ? alpha(C.base, .18) : alpha(C.orange, .18)), 7);
    L.axes();
    X.forEach((p, i) => L.point(p[0], p[1], { color: p[2] > 0 ? C.base : C.orange, shape: p[2] > 0 ? 'o' : 's', r: 4, ring: fold[i] === 0 ? C.black : null }));
    R.clear().axes({ xticks: [1, 5, 9, 13, 17, 21, 25, 29], yticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5] });
    const sd = (e) => Math.sqrt(e * (1 - e) / m);
    R.line(curves.map((q) => [q[0], q[2] + sd(q[2])]).concat(curves.map((q) => [q[0], Math.max(0, q[2] - sd(q[2]))]).reverse()), { color: C.orange, width: 0, fill: alpha(C.orange, 0.18) });
    [[1, C.black], [2, C.orange], [3, C.base]].forEach(([c, col]) => R.line(curves.map((q) => [q[0], q[c]]), { color: col, width: 2.2 }));
    R.line([[k, 0], [k, 0.52]], { color: C.gray, width: 1, dash: [4, 4] });
    const [, tr, e, te] = curves[ki], s = sd(e);
    const best = curves.reduce((b, q) => (q[2] < b[2] ? q : b));
    R.point(k, tr, { color: C.black, r: 3.5 }).point(k, e, { color: C.orange, r: 3.5 }).point(k, te, { color: C.base, r: 3.5 });
    R.point(best[0], best[2], { color: C.orange, r: 3, ring: C.green });
    R.tag(0.5, 0.61, `training ${fmt(tr, 2)}`, { baseline: 'top', size: 10 });
    R.tag(15, 0.61, `CV ${fmt(e, 2)} ± ${fmt(s, 1)}`, { align: 'center', baseline: 'top', size: 10, color: C.orange });
    R.tag(29.5, 0.61, `true ${fmt(te, 2)}`, { align: 'right', baseline: 'top', size: 10, color: C.base });
    R.tag(best[0], Math.max(0.01, best[2] - 0.035), `CV picks k = ${best[0]}`, { align: best[0] > 20 ? 'right' : 'center', baseline: 'top', size: 10, color: C.darkgreen });
    ui.readout.textContent = '';
  }
  data(); cv(); draw();
}
