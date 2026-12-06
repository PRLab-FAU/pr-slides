// Weak duality on a non-convex problem (slides "Optimal Value and Lower Bound (cont.)"): every Lagrangian
// L(x, λ) = f₀(x) + λ f₁(x) lies below f₀ on the feasible set, so g(λ) = min_x L(x, λ) ≤ p*; g is concave although
// f₀ and f₁ are not convex. The functions are our own example in the spirit of the slide figure.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, linspace } = PR;
  const ui = layout(el, {
    title: 'Every λ ≥ 0 gives a lower bound: g(λ) ≤ p* (non-convex example)',
    caption: 'Left: objective f₀ (blue) and constraint function f₁ (orange dashed), both not convex; feasible set f₁(x) ≤ 0 ' +
      'between the vertical lines; p* = smallest f₀ there (black dot). Black curve: L(x, λ) = f₀(x) + λ f₁(x) for the chosen λ, ' +
      'its minimum over all x is g(λ) (orange dot). Right: g(λ) over λ (concave), the best bound d* against p*, and the ' +
      'duality gap (red).',
  });
  const P = new Plot(ui.stage, { width: 340, height: 320, xlim: [-1, 1], ylim: [-1, 2.5], xlabel: 'x', ylabel: 'value' });
  const D = new Plot(ui.stage, { width: 340, height: 320, xlim: [0, 3], ylim: [-1, 0.8], xlabel: 'λ', ylabel: 'g(λ)' });
  const f0 = (x) => 0.9 + 0.6 * x + 0.35 * Math.sin(7 * x) - 0.3 * x * x;
  const f1 = (x) => x * x - 0.2 + 0.08 * Math.sin(9 * x + 1);
  const xs = linspace(-1, 1, 2001);
  const feas = xs.filter((x) => f1(x) <= 0), lo = Math.min(...feas), hi = Math.max(...feas);
  let ps = Infinity, xp = 0;
  for (const x of feas) if (f0(x) < ps) { ps = f0(x); xp = x; }
  const g = (l) => { let best = Infinity, arg = 0; for (const x of xs) { const v = f0(x) + l * f1(x); if (v < best) { best = v; arg = x; } } return [best, arg]; };
  const lams = linspace(0, 3, 241), gs = lams.map((l) => g(l)[0]);
  let ds = -Infinity, ld = 0;
  gs.forEach((v, k) => { if (v > ds) { ds = v; ld = lams[k]; } });
  const lam = slider(ui.controls, 'λ', { min: 0, max: 3, step: 0.02, value: 0.3 }, draw);
  function clipped(Q, f) { const c = Q.ctx; c.save(); c.beginPath(); c.rect(Q.m, Q.m, Q.W - 2 * Q.m, Q.H - 2 * Q.m); c.clip(); f(); c.restore(); }
  function draw() {
    const l = lam.get(), [gv, xg] = g(l);
    P.clear();
    P.field((x) => (x >= lo && x <= hi ? alpha(C.green, 0.1) : null), 5);
    P.axes({ origin: true });
    clipped(P, () => {
      P.fn(f0, { color: C.base, width: 2.5 });
      P.fn(f1, { color: C.orange, width: 2, dash: [6, 4] });
      P.fn((x) => f0(x) + l * f1(x), { color: C.black, width: 1.8 });
    });
    for (const x of [lo, hi]) P.line([[x, -1], [x, 2.5]], { color: C.gray, width: 1, dash: [4, 4] });
    P.point(xp, ps, { color: C.black, r: 4, label: 'p*' });
    P.point(xg, gv, { color: C.orange, r: 5, label: 'g(λ)' });
    D.clear().axes();
    D.line([[0, ps], [3, ps]], { color: C.base, width: 2 });
    D.line(lams.map((t, k) => [t, gs[k]]), { color: C.orange, width: 2.5 });
    D.line([[ld, ds], [ld, ps]], { color: C.red, width: 4 });   // the duality gap
    D.line([[l, -1], [l, 0.8]], { color: C.gray, width: 1, dash: [3, 3] });
    D.point(ld, ds, { color: C.black, r: 4 });
    D.point(l, gv, { color: C.orange, r: 5 });
    D.tag(2.95, ps + 0.04, `p* = ${fmt(ps)}`, { color: C.base, align: 'right', baseline: 'bottom', size: 10 });
    D.tag(0.05, 0.77, `d* = ${fmt(ds)} at λ = ${fmt(ld)}`, { baseline: 'top', size: 10 });
    D.tag(0.05, 0.63, `gap p* - d* = ${fmt(ps - ds)} > 0`, { baseline: 'top', size: 10, color: C.red, border: C.red });
    D.tag(0.05, -0.95, `g(${fmt(l)}) = ${fmt(gv)} ≤ p*`, { baseline: 'bottom', color: C.orange, border: C.orange });
    ui.readout.textContent = '';
  }
  draw();
}
