// PCA: spread on the unit circle (slide "PCA: Spread on the Unit Circle", Geek Break "The Rayleigh quotient (1/4)").
// Maximize r^T Σ r subject to r^T r = 1: the level sets of the quadratic form touch the unit circle at the eigenvectors.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'The spread rᵀΣr of the data along a unit direction r',
    caption: 'Left: gray samples with covariance Σ, blue: level sets rᵀΣr = 0.4, 1, 2.5 of the quadratic form (not density contours!), ' +
      'orange dashed: the constraint rᵀr = 1. Drag the tip of r. Right: the Rayleigh quotient R(φ) = rᵀΣr for every direction angle φ.',
  });
  const L = new Plot(ui.stage, { width: 340, height: 340, xlim: [-2.6, 2.6], ylim: [-2.6, 2.6], equal: true, xlabel: 'r₁', ylabel: 'r₂' });
  const R = new Plot(ui.stage, { width: 340, height: 340, xlim: [0, 180], ylim: [0, 4.2], xlabel: 'φ (°)', ylabel: 'rᵀΣr' });
  const l1 = slider(ui.controls, 'λ₁', { min: 0.2, max: 4, step: 0.05, value: 2.5 }, draw);
  const l2 = slider(ui.controls, 'λ₂', { min: 0.2, max: 4, step: 0.05, value: 0.4 }, draw);
  const a1 = slider(ui.controls, 'angle of u₁ (°)', { min: 0, max: 180, step: 1, value: 30 }, draw);
  const r0 = rng(7), Z = Array.from({ length: 60 }, () => [r0.normal(), r0.normal()]);
  let phi = 75;
  L.draggable(() => [Math.cos(phi * Math.PI / 180), Math.sin(phi * Math.PI / 180)], (x, y) => { phi = ((Math.atan2(y, x) * 180 / Math.PI) % 180 + 180) % 180; draw(); });
  button(ui.controls, 'r = top eigenvector', () => { phi = a1.get(); draw(); });
  function Sigma() {
    const t = a1.get() * Math.PI / 180, u = [Math.cos(t), Math.sin(t)], v = [-u[1], u[0]];
    // Σ = λ₁ u₁u₁ᵀ + λ₂ u₂u₂ᵀ
    const S = [0, 1].map((i) => [0, 1].map((j) => l1.get() * u[i] * u[j] + l2.get() * v[i] * v[j]));
    return { S, u, v };
  }
  function draw() {
    const { S, u, v } = Sigma();
    const q = (x, y) => S[0][0] * x * x + 2 * S[0][1] * x * y + S[1][1] * y * y;
    L.clear(); L.axes({ origin: true, grid: false });
    for (const z of Z) {   // samples x = U diag(sqrt λ) z
      const x = la.add(la.scale(u, Math.sqrt(l1.get()) * z[0]), la.scale(v, Math.sqrt(l2.get()) * z[1]));
      L.point(x[0], x[1], { color: alpha(C.gray, .7), r: 2.5 });
    }
    for (const c of [0.4, 1, 2.5]) L.contour(q, c, { color: C.blue, width: 1.5, n: 80 });
    L.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.orange, width: 2, dash: [5, 4] });
    const t = phi * Math.PI / 180, r = [Math.cos(t), Math.sin(t)], val = q(r[0], r[1]);
    L.arrow([0, 0], r, { color: C.red, label: 'r' });
    R.clear(); R.axes();
    R.fn((p) => q(Math.cos(p * Math.PI / 180), Math.sin(p * Math.PI / 180)), { color: C.blue, width: 2.5 });
    R.line([[0, l1.get()], [180, l1.get()]], { color: C.orange, width: 1, dash: [4, 4] });
    R.line([[0, l2.get()], [180, l2.get()]], { color: C.green, width: 1, dash: [4, 4] });
    R.point(phi, val, { color: C.red });
    const Sr = la.matvec(S, r), res = Math.hypot(Sr[0] - val * r[0], Sr[1] - val * r[1]);
    ui.readout.textContent = `φ = ${fmt(phi)}°:  rᵀΣr = ${fmt(val)}  (between λ₂ = ${fmt(l2.get())} and λ₁ = ${fmt(l1.get())});  ` +
      `‖Σr − (rᵀΣr) r‖ = ${fmt(res)}` + (res < 0.02 ? '  →  r is an eigenvector: Σr = λr' : '');
  }
  draw();
}
