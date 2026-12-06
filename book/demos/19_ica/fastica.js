// Finding one independent component (slides "ICA Estimation Algorithm", "Kurtosis (cont.)" -- maximizing in practice,
// Geek Break "Skipping the learning rate (1/3)-(3/3)", "Why Kurtosis Hates Outliers"): whitened data x̃ = Ã s, unit
// vector w. Gradient ascent on |kurt(wᵀx̃)| needs a step size η; the fixed point w ← E{x̃ (wᵀx̃)³} − 3w (FastICA) does not.
export function mount(el, PR) {
  const { C, Plot, layout, select, checkbox, button, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'One ICA direction: gradient steps vs. the FastICA fixed point',
    caption: 'Left: whitened data (dots), the true source directions (dashed) and the current w (orange arrow, its history ' +
      'as small rings). Start: 30° away from a source axis, as on the slide. Right: angle between w and the nearest source ' +
      'axis per iteration (log scale), the current value written next to it. "exact expectations" uses E{s⁴} = 9/5 of the uniform sources instead of samples.',
  });
  const L = new Plot(ui.stage, { width: 340, height: 340, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x̃₁', ylabel: 'x̃₂' });
  const R = new Plot(ui.stage, { width: 340, height: 340, xlim: [0, 12], ylim: [-5, 2.2], xlabel: 'iteration', ylabel: 'log₁₀ angle [°]' });
  const data = select(ui.controls, 'data', [['exact', 'uniform sources, exact expectations'], ['u', 'uniform sources, m = 1000'], ['l', 'Laplace sources, m = 1000']], 'exact', reset); data.set('exact');
  const meth = select(ui.controls, 'method', [['g05', 'gradient ascent, η = 0.05'], ['g2', 'gradient ascent, η = 0.2'], ['fp', 'fixed point, g = u³ (kurtosis)'], ['th', 'fixed point, g = tanh']], 'g05', reset); meth.set('g05');
  const out = checkbox(ui.controls, 'add one outlier at distance 10', false, reset);
  // Ã of the slide example A = [[2, 3], [2, 1]] after whitening
  const A = [[2, 3], [2, 1]], { values, vectors } = la.eigSym(la.matmul(A, la.T(A)));
  const At = la.matmul([1, 0].map((k) => vectors[k].map((v) => -v / Math.sqrt(values[k]))), A);   // rotation by -138.6°
  const std = (v) => { const m = v.reduce((s, a) => s + a, 0) / v.length; const sd = Math.sqrt(v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length); return v.map((a) => (a - m) / sd); };
  function sample(type, m, seed) {
    const r = rng(seed), one = type === 'l' ? () => { const u = r() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); } : () => r.uniform(-1, 1);
    const s = [std(Array.from({ length: m }, one)), std(Array.from({ length: m }, one))];
    // whiten the sample exactly (symmetric Cov^(-1/2)), so that the sample covariance is I
    const S2 = s[0].map((_, n) => [s[0][n], s[1][n]]), { values: ev, vectors: V } = la.eigSym(la.cov(S2));
    const Wz = la.matmul(la.T(V), V.map((v, k) => v.map((x) => x / Math.sqrt(ev[k]))));
    return S2.map((p) => la.matvec(At, la.matvec(Wz, p)));
  }
  const BIG = sample('u', 20000, 4);
  let X = [], w = [1, 0], hist = [], it = 0;
  const toZ = (v) => la.matvec(la.T(At), v);
  const angle = (v) => { const z = toZ(v), n = Math.hypot(...z); return Math.min(...z.map((zk) => Math.acos(Math.min(1, Math.abs(zk) / n)))) * 180 / Math.PI; };
  const mean = (f) => { const g = [0, 0]; let c = 0; for (const x of X) { const y = w[0] * x[0] + w[1] * x[1], [a, b] = f(y); g[0] += x[0] * a; g[1] += x[1] * a; c += b; } return [g[0] / X.length, g[1] / X.length, c / X.length]; };
  function kurtNow() {
    if (data.get() === 'exact') { const z = toZ(w); return -1.2 * (z[0] ** 4 + z[1] ** 4); }
    let m4 = 0; for (const x of X) m4 += (w[0] * x[0] + w[1] * x[1]) ** 4; return m4 / X.length - 3;
  }
  function step() {
    if (it >= 12) return false;
    const m = meth.get(), exact = data.get() === 'exact' && m !== 'th';
    let Exy3;                                        // E{x̃ (wᵀx̃)³}
    if (exact) { const z = toZ(w); Exy3 = la.matvec(At, z.map((zk) => -1.2 * zk ** 3 + 3 * zk)); }
    else Exy3 = mean((y) => [y * y * y, 0]);
    let nw;
    if (m === 'g05' || m === 'g2') { const eta = m === 'g05' ? 0.05 : 0.2, sg = Math.sign(kurtNow()) || 1; nw = [w[0] + sg * eta * 4 * Exy3[0], w[1] + sg * eta * 4 * Exy3[1]]; }
    else if (m === 'fp') nw = [Exy3[0] - 3 * w[0], Exy3[1] - 3 * w[1]];
    else { const [g0, g1, dg] = mean((y) => { const t = Math.tanh(y); return [t, 1 - t * t]; }); nw = [g0 - dg * w[0], g1 - dg * w[1]]; }
    const n = Math.hypot(...nw); w = [nw[0] / n, nw[1] / n];
    it++; hist.push(w); draw();
    return it < 12;
  }
  function reset() {
    anim.stop();
    const d = data.get();
    X = d === 'exact' ? BIG : sample(d, 1000, 9);
    if (meth.get() === 'th' && d === 'exact') X = BIG;
    if (out.get()) X = [...X, la.matvec(At, [10 * Math.SQRT1_2, 10 * Math.SQRT1_2])];   // outlier in the worst direction (45°)
    w = la.matvec(At, [Math.cos(Math.PI / 6), Math.sin(Math.PI / 6)]);
    it = 0; hist = [w]; draw();
  }
  function draw() {
    L.clear().axes({ origin: true });
    for (let n = 0; n < Math.min(X.length, 1500); n++) L.point(X[n][0], X[n][1], { r: 1.6, color: alpha(C.base, .45) });
    if (out.get()) { const o = X[X.length - 1]; L.text(o[0] * 0.28, o[1] * 0.28, `outlier at ${fmt(o[0])}, ${fmt(o[1])} →`, { size: 10, color: C.red }); }
    for (const k of [0, 1]) L.line([[-3 * At[0][k], -3 * At[1][k]], [3 * At[0][k], 3 * At[1][k]]], { color: C.gray, width: 1.5, dash: [5, 4] });
    hist.forEach((h) => L.point(2.2 * h[0], 2.2 * h[1], { shape: 'ring', r: 3, color: C.orange }));
    L.arrow([0, 0], [2.2 * w[0], 2.2 * w[1]], { color: C.orange, label: 'w' });
    R.clear().axes({ yticks: [-5, -4, -3, -2, -1, 0, 1, 2] });
    R.line(hist.map((h, k) => [k, Math.log10(Math.max(angle(h), 1e-5))]), { color: C.orange, width: 2.5 });
    hist.forEach((h, k) => R.point(k, Math.log10(Math.max(angle(h), 1e-5)), { color: C.orange, shape: 's', r: 3 }));
    const ly = Math.log10(Math.max(angle(w), 1e-5));
    R.tag(it + (it > 8 ? -0.3 : 0.3), ly, `${fmt(angle(w), 3)}°`, { align: it > 8 ? 'right' : 'left', baseline: ly > -4 ? 'bottom' : 'top', color: C.orange, border: C.orange });
    R.line([[0, Math.log10(45)], [12, Math.log10(45)]], { color: C.gray, width: 1, dash: [4, 3] });
    R.text(11.9, Math.log10(45) + 0.08, '45°: worst direction', { size: 10, color: C.gray, align: 'right', baseline: 'bottom' });
    L.tag(-2.9, 2.9, `kurt(wᵀx̃) = ${fmt(kurtNow(), 3)}`, { baseline: 'top', color: C.orange });
    ui.readout.textContent = `iteration ${it}: angle to the nearest source axis ${fmt(angle(w), 3)}°`;
  }
  const anim = PR.animator(step, 500);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', reset);
  reset();
}
