// Quadratic L_P norm and Mahalanobis distance (slides "Norms (cont.)": ‖x‖_P = √(xᵀPx) = ‖P^(1/2) x‖₂, Mahalanobis distance,
// "Unit Balls (cont.)" L_P ball). P = U diag(λ₁, λ₂) Uᵀ; the unit ball is an ellipse with semi-axes 1/√λᵢ.
export function mount(el, PR) {
  const { C, Plot, layout, slider, la, fmt, alpha, bars } = PR;
  const ui = layout(el, {
    title: 'The quadratic norm ‖x‖_P is the L₂ norm after the change of coordinates P^(1/2)',
    caption: 'Left: the unit ball {x : xᵀPx ≤ 1} (shaded) of a symmetric positive definite P with eigenvalues λ₁, λ₂ along the rotated ' +
      'axes; gray dashed: the L₂ unit circle. Drag x. Right: the same picture after the map x ↦ P^(1/2)x: the ellipse becomes the unit ' +
      'circle and ‖x‖_P becomes an ordinary Euclidean length. Bars: ‖x‖_P and ‖P^½x‖₂ are always equal; the plain ‖x‖₂ is not.',
  });
  const opt = { width: 270, height: 270, xlim: [-2.2, 2.2], ylim: [-2.2, 2.2], equal: true };
  const L = new Plot(ui.stage, { ...opt, xlabel: 'x₁', ylabel: 'x₂' }), R = new Plot(ui.stage, { ...opt, xlabel: '(P^½x)₁', ylabel: '(P^½x)₂' });
  const bq = bars(ui.stage, { width: 220, height: 270, ylabel: 'length' });
  const l1 = slider(ui.controls, 'λ₁', { min: 0.1, max: 4, step: 0.05, value: 0.4 }, draw);
  const l2 = slider(ui.controls, 'λ₂', { min: 0.1, max: 4, step: 0.05, value: 2.5 }, draw);
  const ang = slider(ui.controls, 'angle (°)', { min: 0, max: 180, step: 1, value: 30 }, draw);
  let x = [1.2, 0.3];
  L.draggable(() => x, (a, b) => { x = [a, b]; draw(); });
  function draw() {
    const t = ang.get() * Math.PI / 180, u = [Math.cos(t), Math.sin(t)], v = [-u[1], u[0]], lam = [l1.get(), l2.get()];
    const mk = (f) => [0, 1].map((i) => [0, 1].map((j) => f(lam[0]) * u[i] * u[j] + f(lam[1]) * v[i] * v[j]));
    const P = mk((l) => l), Ph = mk(Math.sqrt), Pinv = mk((l) => 1 / l);
    const q = (a, b) => P[0][0] * a * a + 2 * P[0][1] * a * b + P[1][1] * b * b;
    L.clear(); L.field((a, b) => (q(a, b) <= 1 ? alpha(C.base, .22) : null), 4); L.axes({ origin: true, grid: false });
    L.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.gray, width: 1, dash: [4, 4] });
    L.ellipse([0, 0], Pinv, 1, { color: C.base, width: 2.5 });   // {x : xᵀPx = 1} = 1σ ellipse of covariance P⁻¹
    L.arrow([0, 0], la.scale(u, 1 / Math.sqrt(lam[0])), { color: C.green, width: 1.5, label: '1/√λ₁' });
    L.arrow([0, 0], la.scale(v, 1 / Math.sqrt(lam[1])), { color: C.orange, width: 1.5, label: '1/√λ₂' });
    L.point(x[0], x[1], { color: C.red, label: 'x' });
    const y = la.matvec(Ph, x);
    R.clear(); R.field((a, b) => (a * a + b * b <= 1 ? alpha(C.base, .22) : null), 4); R.axes({ origin: true, grid: false });
    R.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.base, width: 2.5 });
    R.arrow([0, 0], y, { color: C.red, width: 2, label: 'P^½x' });
    const nP = Math.sqrt(q(x[0], x[1]));
    L.tag(x[0] + 0.15, x[1] - 0.25, `‖x‖_P = ${fmt(nP, 3)}`, { size: 11, color: C.red });
    bq.update([
      { label: '‖x‖_P', value: nP, color: C.base, sub: '√(xᵀPx)' },
      { label: '‖P^½x‖₂', value: Math.hypot(...y), color: C.red },
      { label: '‖x‖₂', value: Math.hypot(...x), color: C.gray },
    ]);
    ui.readout.textContent = 'Mahalanobis distance: P = Σ⁻¹, the ball is the 1σ ellipse of N(0, Σ)';
  }
  draw();
}
