// AdaBoost in 2-D (slides "AdaBoost (cont.)" -- the Matas/Šochman example, Geek Break "Error bound (1/3)-(3/3)",
// "Boosting and overfitting (1/2)-(2/2)"): weak learners are single lines (a threshold on one of 36 directions) or
// axis-parallel stumps. Training error ≤ ∏ Z_t with Z_t = 2√(err_t(1 − err_t)); with flipped labels the weight piles up
// on the wrong labels and the test error rises.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Boosting weak linear classifiers: a round class border',
    caption: 'Left: training data (blue dots y = +1, orange squares y = −1); marker size ∝ current weight w_i, black cross: ' +
      'flipped (wrong) label, shaded: sign of f_T; the last weak learner is drawn as a dashed line. Right, over the rounds: ' +
      'training error (black), the bound ∏ Z_t (orange, dashed) and the error on 2000 clean test samples (blue), with the ' +
      'current values.',
  });
  const L = new Plot(ui.stage, { width: 340, height: 340, xlim: [-2.6, 2.6], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { width: 340, height: 340, xlim: [0, 50], ylim: [0, 1], xlabel: 'round T', ylabel: 'error' });
  const weak = select(ui.controls, 'weak learner', [['lines', 'lines (36 directions)'], ['stumps', 'stumps (x₁ or x₂)']], 'lines', reset); weak.set('lines');
  const noise = slider(ui.controls, 'flipped labels', { min: 0, max: 0.3, step: 0.05, value: 0, format: (v) => Math.round(100 * v) + ' %' }, reset);
  const m = 120;
  const gen = (r, y) => { if (y > 0) return [0.45 * r.normal(), 0.45 * r.normal(), 1]; const a = r.uniform(0, 2 * Math.PI), rad = 1.55 + 0.3 * r.normal(); return [rad * Math.cos(a), rad * Math.sin(a), -1]; };
  const r0 = rng(4), X = Array.from({ length: m }, (_, i) => gen(r0, i % 2 ? 1 : -1));
  const rt = rng(77), T = Array.from({ length: 2000 }, (_, i) => gen(rt, i % 2 ? 1 : -1));
  const flipOrder = rng(5).shuffle([...Array(m).keys()]);
  // grid of the decision-region field (same cell order as Plot.field)
  const res = 6, grid = [];
  for (let px = L.m; px < L.W - L.m; px += res) for (let py = L.m; py < L.H - L.m; py += res) grid.push([L.invX(px + res / 2), L.invY(py + res / 2)]);
  let y, w, learners, fTr, fTe, fGr, hist, logZ, dirs, orders;
  function reset() {
    anim && anim.stop();
    const nf = Math.round(noise.get() * m), flip = new Set(flipOrder.slice(0, nf));
    y = X.map((p, i) => (flip.has(i) ? -p[2] : p[2]));
    w = new Array(m).fill(1 / m); learners = []; logZ = 0;
    fTr = new Float64Array(m); fTe = new Float64Array(T.length); fGr = new Float64Array(grid.length);
    const nd = weak.get() === 'lines' ? 36 : 2;
    dirs = Array.from({ length: nd }, (_, k) => (nd === 2 ? (k ? [0, 1] : [1, 0]) : [Math.cos(k * Math.PI / nd), Math.sin(k * Math.PI / nd)]));
    orders = dirs.map((u) => { const pr = X.map((p) => u[0] * p[0] + u[1] * p[1]); return [...Array(m).keys()].sort((a, b) => pr[a] - pr[b]).map((i) => [i, pr[i]]); });
    hist = [[0, 1, 1, 1]];
    draw();
  }
  const G = (h, p) => h.s * (h.u[0] * p[0] + h.u[1] * p[1] > h.th ? 1 : -1);
  function fit() {                   // best threshold on the best direction for the current weights
    let best = null;
    dirs.forEach((u, k) => {
      let e = 0; for (let i = 0; i < m; i++) if (y[i] < 0) e += w[i];   // threshold below all samples: everything +1
      const ord = orders[k];
      for (let j = 0; j <= m; j++) {
        const th = j === 0 ? ord[0][1] - 1e-6 : j === m ? ord[m - 1][1] + 1e-6 : (ord[j - 1][1] + ord[j][1]) / 2;
        for (const [s, err] of [[1, e], [-1, 1 - e]]) if (!best || err < best.err) best = { u, th, s, err };
        if (j < m) { const i = ord[j][0]; e += y[i] > 0 ? w[i] : -w[i]; }
      }
    });
    return best;
  }
  function step() {
    if (learners.length >= 400) return false;
    const h = fit(), err = Math.min(Math.max(h.err, 1e-10), 1 - 1e-10);
    if (err >= 0.5) return false;
    h.alpha = Math.log((1 - err) / err); learners.push(h);
    const b = h.alpha / 2;
    X.forEach((p, i) => { const g = G(h, p); fTr[i] += b * g; if (g !== y[i]) w[i] *= Math.exp(h.alpha); });
    const Z = w.reduce((a, c) => a + c, 0); w = w.map((v) => v / Z);
    T.forEach((p, i) => { fTe[i] += b * G(h, p); });
    grid.forEach((p, i) => { fGr[i] += b * G(h, p); });
    logZ += Math.log(2 * Math.sqrt(err * (1 - err)));
    const trE = fTr.reduce((s, v, i) => s + (Math.sign(v) !== y[i] ? 1 : 0), 0) / m;
    const teE = fTe.reduce((s, v, i) => s + (Math.sign(v) !== T[i][2] ? 1 : 0), 0) / T.length;
    hist.push([learners.length, trE, teE, Math.exp(logZ)]);
    return learners.length < 400;
  }
  function draw() {
    const n = learners.length;
    L.clear();
    if (n) { let k = 0; L.field(() => (fGr[k++] > 0 ? alpha(C.base, .2) : alpha(C.orange, .2)), res); }
    L.axes({ origin: true });
    X.forEach((p, i) => {
      const r = Math.max(2, Math.min(13, 4 * Math.sqrt(w[i] * m)));
      L.point(p[0], p[1], { color: y[i] > 0 ? C.base : C.orange, shape: y[i] > 0 ? 'o' : 's', r });
      if (y[i] !== p[2]) L.point(p[0], p[1], { shape: 'x', color: C.black, r: r + 2 });
    });
    if (n) { const h = learners[n - 1]; L.hyperplane(h.u, -h.th, { color: C.black, width: 1.5, dash: [5, 4] }); }
    const tmax = Math.max(50, n);
    R.setLimits([0, tmax], [0, 1]);
    R.clear().axes();
    R.line(hist.map((q) => [q[0], Math.min(1, q[3])]), { color: C.orange, width: 2, dash: [5, 4] });
    R.line(hist.map((q) => [q[0], q[2]]), { color: C.base, width: 2 });
    R.line(hist.map((q) => [q[0], q[1]]), { color: C.black, width: 2 });
    const [, trE, teE, bd] = hist[hist.length - 1];
    const flipped = X.reduce((s, p, i) => s + (y[i] !== p[2] ? w[i] : 0), 0);
    R.point(n, trE, { color: C.black, r: 3.5 }).point(n, teE, { color: C.base, r: 3.5 }).point(n, Math.min(1, bd), { color: C.orange, r: 3.5 });
    R.tag(tmax, 0.98, `T = ${n}:  training error ${fmt(trE, 3)}`, { align: 'right', baseline: 'top', size: 10 });
    R.tag(tmax, 0.9, `≤ bound ∏ Z_t = ${fmt(bd, 3)}`, { align: 'right', baseline: 'top', size: 10, color: C.orange });
    R.tag(tmax, 0.82, `test error ${fmt(teE, 3)}`, { align: 'right', baseline: 'top', size: 10, color: C.base });
    if (noise.get() > 0) L.tag(-2.5, -2.5, `flipped labels hold ${fmt(100 * flipped, 3)} % of the weight`, { baseline: 'bottom', size: 10, border: C.gray });
    ui.readout.textContent = '';
  }
  let anim = null;
  anim = PR.animator(() => { const go = step() && learners.length % 400 !== 0; draw(); return go && learners.length < 300; }, 60);
  button(ui.controls, 'Next round', () => { anim.stop(); step(); draw(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, '+100 rounds', () => { anim.stop(); for (let k = 0; k < 100; k++) if (!step()) break; draw(); });
  button(ui.controls, 'Reset', reset);
  reset();
}
