// Active vs. idle constraints and the worth of a multiplier (slide "Active vs. Idle Constraints", Geek Breaks
// "Worth of a multiplier (1/3)" and "(2/3)"): minimize (x - a)² s.t. f₁(x) = b - x ≤ 0. Defaults a = 0, b = 1:
// x* = 1, λ* = 2; loosening the wall by u gives p*(u) = (1 - u)², slope -λ* = -2 at u = 0.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Complementary slackness: a wall either pushes (λ* > 0) or is idle (λ* = 0)',
    caption: 'Left: f₀(x) = (x - a)² (blue), infeasible region x < b (gray, the "wall"). Move the unconstrained minimum a and the ' +
      'wall b. Right: the optimal value p*(u) when the wall is loosened to f₁(x) ≤ u (i.e. x ≥ b - u); dashed: the tangent ' +
      'at u = 0, its slope is -λ*.',
  });
  const P = new Plot(ui.stage, { width: 340, height: 300, xlim: [-1.5, 3.5], ylim: [-0.5, 5], xlabel: 'x', ylabel: 'f₀' });
  const Q = new Plot(ui.stage, { width: 320, height: 300, xlim: [-1, 1], ylim: [-0.3, 5], xlabel: 'u (extra room)', ylabel: 'p*(u)' });
  const a = slider(ui.controls, 'minimum a', { min: -1, max: 3, step: 0.05, value: 0 }, draw);
  const b = slider(ui.controls, 'wall b', { min: -1, max: 3, step: 0.05, value: 1 }, draw);
  function clipped(R, f) { const c = R.ctx; c.save(); c.beginPath(); c.rect(R.m, R.m, R.W - 2 * R.m, R.H - 2 * R.m); c.clip(); f(); c.restore(); }
  function draw() {
    const av = a.get(), bv = b.get();
    const xs = Math.max(av, bv), lam = 2 * Math.max(0, bv - av), ps = (xs - av) ** 2, f1 = bv - xs;
    P.clear();
    P.field((x) => (x < bv ? alpha(C.gray, 0.18) : null), 5);
    P.axes({ origin: true });
    clipped(P, () => P.fn((x) => (x - av) ** 2, { color: C.base, width: 2.5 }));
    P.line([[bv, -0.5], [bv, 5]], { color: C.black, width: 2 });
    P.point(av, 0, { color: C.base, shape: 'ring', r: 5, label: 'a' });
    P.point(xs, ps, { color: C.black, r: 5, label: 'x*' });
    const pu = (u) => Math.max(0, bv - u - av) ** 2;
    Q.clear().axes();
    Q.line([[0, -0.3], [0, 5]], { color: '#999', width: 1 });
    clipped(Q, () => {
      Q.fn(pu, { color: C.base, width: 2.5 });
      Q.fn((u) => ps - lam * u, { color: C.orange, width: 1.8, dash: [6, 4] });
    });
    Q.point(0, ps, { color: C.black, r: 5 });
    Q.tag(0.05, ps + 0.1, `p*(0) = ${fmt(ps)}`, { baseline: 'bottom', size: 10 });
    Q.tag(0.98, 4.9, lam > 0 ? `active wall: λ* = 2(b - a) = ${fmt(lam)}` : 'idle wall: λ* = 0', { align: 'right', baseline: 'top', color: lam > 0 ? C.red : C.darkgreen, border: lam > 0 ? C.red : C.green });
    Q.tag(0.98, 4.45, `x* = ${fmt(xs)},  f₁(x*) = ${fmt(f1)}`, { align: 'right', baseline: 'top', size: 10 });
    Q.tag(0.98, 4.05, `slope at u = 0: -λ* = ${fmt(-lam)}`, { align: 'right', baseline: 'top', size: 10, color: C.orange });
    ui.readout.textContent = `λ* f₁(x*) = ${fmt(lam)} · ${fmt(f1)} = 0  (complementary slackness)`;
  }
  draw();
}
