// The log-likelihood and the separable-data caveat (slides "Log-Likelihood Function (cont.)", "Notes for the expert"):
// 1-D, no intercept, p(y=1|x) = g(θx); x = −2, −1 | 1, 2 with y = 0, 0 | 1, 1: L(θ) increases forever;
// plus the overlapping sample x = 1.5, y = 0: finite maximum θ* = 0.87. Penalty −λθ² keeps θ finite.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, button, fmt, sigmoid, bars } = PR;
  const ui = layout(el, {
    title: 'L(θ) = Σᵢ [yᵢ log g(θxᵢ) + (1 − yᵢ) log(1 − g(θxᵢ))]',
    caption: 'Left: the samples (blue dots y = 1 at height 1, orange squares y = 0 at height 0) and the model g(θx); a red ' +
      'ring marks a misclassified sample. Click into the left plot to add a sample (upper half: y = 1, lower half: y = 0). ' +
      'Right: the (penalized) log-likelihood as a function of θ, the dot is the current θ, the orange line the maximizer. ' +
      'Below: the loss −log p(yᵢ|xᵢ) of every sample at the current θ (red: misclassified); L(θ) is minus their sum.',
  });
  const Lp = new Plot(ui.stage, { width: 340, height: 250, xlim: [-3, 3], ylim: [-0.1, 1.3], xlabel: 'x', ylabel: 'g(θx)' });
  const Rp = new Plot(ui.stage, { width: 340, height: 250, xlim: [-1, 6], ylim: [-4, 0.3], xlabel: 'θ', ylabel: 'L(θ) − λθ²' });
  const per = bars(ui.stage, { width: 340, height: 170, ylabel: 'loss per sample' });
  const BASE = [[-2, 0], [-1, 0], [1, 1], [2, 1]];
  let extra = [];
  const th = slider(ui.controls, 'θ', { min: -1, max: 6, step: 0.01, value: 2 }, draw);
  const lam = slider(ui.controls, 'penalty λ', { min: 0, max: 0.5, step: 0.01, value: 0 }, draw);
  const ov = checkbox(ui.controls, 'add the overlapping sample x = 1.5, y = 0', false, draw);
  button(ui.controls, 'Reset', () => { extra = []; ov.set(false); lam.set(0); th.set(2); draw(); });
  button(ui.controls, 'θ ← θ*', () => { const b = best(); if (isFinite(b)) th.set(+Math.min(6, Math.max(-1, b)).toFixed(2)); draw(); });
  Lp.onClick((x, y) => { extra.push([+x.toFixed(2), y > 0.5 ? 1 : 0]); draw(); });
  const sp = (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)));         // log(1 + e^z), stable
  const data = () => [...BASE, ...(ov.get() ? [[1.5, 0]] : []), ...extra];
  // per sample: y log g(z) + (1 − y) log(1 − g(z)) = −sp(−z) or −sp(z)
  const term = (t, [x, y]) => (y ? -sp(-t * x) : -sp(t * x));
  const obj = (t, D) => D.reduce((s, p) => s + term(t, p), 0) - lam.get() * t * t;
  // maximizer by Newton on the concave objective (start 0); null if it runs away (separable, λ = 0)
  function best() {
    const D = data(); let t = 0;
    for (let k = 0; k < 100; k++) {
      let g1 = -2 * lam.get() * t, g2 = -2 * lam.get();
      for (const [x, y] of D) { const s = sigmoid(t * x); g1 += (y - s) * x; g2 -= s * (1 - s) * x * x; }
      if (g2 > -1e-12) return Infinity;
      const st = -g1 / g2; t += st;
      if (Math.abs(t) > 50) return Infinity;
      if (Math.abs(st) < 1e-12) break;
    }
    return t;
  }
  function draw() {
    const D = data(), t = th.get(), ts = best();
    Lp.clear().axes();
    Lp.hyperplane([0, 1], -0.5, { color: C.lightgray, width: 1, dash: [4, 4] });
    Lp.fn((x) => sigmoid(t * x), { color: C.blue, width: 2.5 });
    for (const [x, y] of D) Lp.point(x, y, { color: y ? C.base : C.orange, shape: y ? 'o' : 's', ring: (t * x > 0 ? 1 : 0) !== y ? C.red : null });
    let lo = 0; for (let u = -1; u <= 6; u += 0.05) lo = Math.min(lo, obj(u, D));
    const ylo = Math.max(lo, -12) - 0.3, yhi = 0.3 + 0.18 * (0.3 - ylo);   // headroom for the tags
    Rp.setLimits([-1, 6], [ylo, yhi]);
    Rp.clear().axes({ origin: true });
    Rp.fn((u) => { const v = obj(u, D); return v < ylo ? NaN : v; }, { color: ov.get() || extra.length ? C.orange : C.base, width: 2.5 });
    if (isFinite(ts) && ts > -1 && ts < 6) Rp.hyperplane([1, 0], -ts, { color: C.orange, width: 1.5, dash: [4, 3] });
    Rp.point(t, obj(t, D), { color: C.black });
    Rp.tag(0.1, yhi, `L(θ) = ${fmt(obj(t, D) + lam.get() * t * t, 4)}`, { baseline: 'top' });
    Rp.tag(5.95, yhi, isFinite(ts) ? `θ* = ${fmt(ts, 3)}` : 'θ* = ∞ (separable)', { baseline: 'top', align: 'right', color: C.orange });
    const wrong = D.map(([x, y]) => (t * x > 0 ? 1 : 0) !== y), errs = wrong.filter(Boolean).length;
    Lp.tag(-2.95, 1.28, `${errs} misclassified`, { baseline: 'top', color: errs ? C.red : C.black });
    per.update(D.map((p, i) => ({ label: `x = ${fmt(p[0], 2)}`, sub: `y = ${p[1]}`, value: -term(t, p), color: wrong[i] ? C.red : p[1] ? C.base : C.orange })));
    ui.readout.textContent = '';
  }
  draw();
}
