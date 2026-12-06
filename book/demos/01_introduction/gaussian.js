// Reading the multivariate Gaussian (Geek Break "Memorize equations? (1/3) An equation is an algorithm" and
// "(2/3) Run the algorithm by hand"): center, normalize by Σ, squared distance r², exp(-r²/2), scale.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, bars } = PR;
  const ui = layout(el, {
    title: 'N(x; μ, Σ) step by step: center, normalize, distance, exp, scale',
    caption: 'Left: original feature space with the ellipses r = 1 and r = 2 around μ (drag x and μ). Right: the same after ' +
      'normalization z = L⁻¹(x − μ) with Σ = L Lᵀ -- the ellipses become circles and r is the ordinary length of z. ' +
      'Bottom left: steps 4 and 5, the density as a function of r (orange: your x; its height at r = 0 is 1/√det(2πΣ)). ' +
      'Bottom right: the Euclidean length of x − μ against r.',
  });
  const L = new Plot(ui.stage, { width: 380, height: 280, xlim: [-5, 5], ylim: [-3.5, 3.5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { width: 280, height: 280, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'z₁', ylabel: 'z₂' });
  const D = new Plot(ui.stage, { width: 380, height: 180, xlim: [0, 4], ylim: [0, 1], xlabel: 'r', ylabel: 'N = e^(−r²/2) / √det(2πΣ)' });
  const B = bars(ui.stage, { width: 280, height: 180, ylabel: 'distance', format: (v) => fmt(v, 3) });
  let x = [2, 1], mu = [0, 0];
  const s1 = slider(ui.controls, 'σ₁', { min: 0.3, max: 3, step: 0.05, value: 2 }, draw);
  const s2 = slider(ui.controls, 'σ₂', { min: 0.3, max: 3, step: 0.05, value: 1 }, draw);
  const rho = slider(ui.controls, 'correlation ρ', { min: -0.9, max: 0.9, step: 0.05, value: 0 }, draw);
  button(ui.controls, 'Slide example', () => { x = [2, 1]; mu = [0, 0]; s1.set(2); s2.set(1); rho.set(0); draw(); });
  L.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  L.draggable(() => mu, (u, v) => { mu = [u, v]; draw(); });
  // draw only inside the axes box
  const clipped = (P, f) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); f(); c.restore(); };
  function draw() {
    const a = s1.get(), b = s2.get(), p = rho.get();
    const S = [[a * a, p * a * b], [p * a * b, b * b]];
    const l11 = a, l21 = p * b, l22 = b * Math.sqrt(1 - p * p);          // Cholesky factor L
    const c = [x[0] - mu[0], x[1] - mu[1]];                                // 1. center
    const z = [c[0] / l11, (c[1] - l21 * c[0] / l11) / l22];               // 2. normalize: z = L^-1 (x - mu)
    const r2 = z[0] ** 2 + z[1] ** 2;                                      // 3. squared distance
    const e = Math.exp(-r2 / 2);                                           // 4. distance -> similarity
    const det = S[0][0] * S[1][1] - S[0][1] ** 2, k = 1 / (2 * Math.PI * Math.sqrt(det));   // 5. 1/sqrt(det(2πΣ))
    L.clear().axes();
    clipped(L, () => { L.ellipse(mu, S, 1, { color: C.base, width: 2 }); L.ellipse(mu, S, 2, { color: C.light, width: 1.5 }); });
    L.arrow(mu, x, { color: C.orange, width: 2 });
    L.point(mu[0], mu[1], { color: C.base, r: 5, label: 'μ' });
    L.point(x[0], x[1], { color: C.orange, r: 6, label: 'x' });
    R.clear().axes({ origin: true });
    R.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.base, width: 2 }); R.ellipse([0, 0], [[1, 0], [0, 1]], 2, { color: C.light, width: 1.5 });
    const zc = z.map((v) => Math.max(-2.9, Math.min(2.9, v)));
    R.arrow([0, 0], zc, { color: C.orange, width: 2 });
    R.point(zc[0], zc[1], { color: C.orange, r: 6, label: 'r = ' + fmt(Math.sqrt(r2)) });
    L.tag(L.xlim[0], L.ylim[1], `1. x − μ = (${fmt(c[0], 3)}, ${fmt(c[1], 3)})`, { baseline: 'top', size: 11, color: C.orange });
    R.tag(R.xlim[0], R.ylim[1], `2. z = (${fmt(z[0], 3)}, ${fmt(z[1], 3)}), 3. r² = ${fmt(r2, 3)}`, { baseline: 'top', size: 11, color: C.orange });
    // ---- steps 4 and 5: the density along r
    const r = Math.sqrt(r2), top = k * 1.3;
    D.setLimits([0, 4], [0, top]);
    D.clear();
    D.line([[0, 0], ...PR.linspace(0, Math.min(r, 4), 60).map((u) => [u, k * Math.exp(-u * u / 2)]), [Math.min(r, 4), 0]], { width: 0, fill: alpha(C.orange, 0.15) });
    D.axes();
    D.fn((u) => k * Math.exp(-u * u / 2), { color: C.base, width: 2.5 });
    D.line([[0, k], [4, k]], { color: C.gray, width: 1, dash: [4, 3] });
    if (r <= 4) { D.line([[r, 0], [r, k * e]], { color: C.orange, width: 1.5, dash: [4, 3] }); D.point(r, k * e, { color: C.orange, r: 5 }); }
    D.tag(4, top, `4. e^(−r²/2) = ${fmt(e, 3)}   5. × ${fmt(k, 3)} = ${fmt(k * e, 3)}`, { align: 'right', baseline: 'top', size: 11 });
    B.update([{ label: '‖x − μ‖ (Euclid)', value: Math.hypot(c[0], c[1]), color: C.gray }, { label: 'r (normalized)', value: r, color: C.orange, highlight: true }]);
    ui.readout.textContent = `N(x; μ, Σ) = ${fmt(k, 3)} · ${fmt(e, 3)} = ${fmt(k * e, 3)}`;
  }
  draw();
}
