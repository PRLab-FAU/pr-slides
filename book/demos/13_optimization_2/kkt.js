// KKT conditions geometrically (slide "Karush-Kuhn-Tucker Optimality Conditions (cont.)"): minimize ‖x - c‖₂² over the
// triangle f₁ = x₁ + x₂ - 1 ≤ 0, f₂ = -x₁ ≤ 0, f₃ = -x₂ ≤ 0. At x*, -∇f₀(x*) = Σ λᵢ ∇fᵢ(x*) with λᵢ ≥ 0 on the active
// constraints and λᵢ = 0 on the inactive ones. Slide cases: c = (2, 1.5) -> λ₁ = 2.5; c = (2, -0.5) -> λ₁ = 2, λ₃ = 3.
export function mount(el, PR) {
  const { C, Plot, layout, button, fmt, alpha, la, bars, column } = PR;
  const ui = layout(el, {
    title: 'KKT: the pull of the objective is balanced by the active walls',
    caption: 'Shaded: feasible triangle. Gray circles: level sets of f₀(x) = ‖x - c‖₂². Drag the target c (orange). ' +
      'Black dot: optimum x*. Blue arrow: -∇f₀(x*) = 2(c - x*); green arrows: λᵢ ∇fᵢ of the active constraints (all arrows ' +
      'scaled by ¼), green region: cone of the active constraint gradients. -∇f₀ always lies in this cone. Right: the ' +
      'multipliers λᵢ* (green: active constraint fᵢ(x*) = 0, gray: inactive) and the slacks -fᵢ(x*) ≥ 0 -- in every column one of ' +
      'the two is zero (complementary slackness λᵢ* fᵢ(x*) = 0).',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 400, xlim: [-1.2, 2.8], ylim: [-1.4, 2.4], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const lamBars = bars(col, { width: 300, height: 190, ylabel: 'λᵢ*', format: (v) => fmt(v, 3) });
  const fBars = bars(col, { width: 300, height: 170, ylabel: 'slack -fᵢ(x*) ≥ 0', format: (v) => fmt(v, 3) });
  let c = [2, 1.5];
  plot.draggable(() => c, (u, v) => { c = [u, v]; draw(); });
  button(ui.controls, 'c = (2, 1.5)', () => { c = [2, 1.5]; draw(); });
  button(ui.controls, 'c = (2, -0.5)', () => { c = [2, -0.5]; draw(); });
  button(ui.controls, 'c inside', () => { c = [0.3, 0.3]; draw(); });
  const V = [[0, 0], [1, 0], [0, 1]];
  const F = [(x) => x[0] + x[1] - 1, (x) => -x[0], (x) => -x[1]], GR = [[1, 1], [-1, 0], [0, -1]];
  // Euclidean projection onto the triangle: c itself, or the closest point on one of the three edges
  function project(p) {
    if (F.every((f) => f(p) <= 0)) return p;
    let best = null, bd = Infinity;
    for (let k = 0; k < 3; k++) {
      const a = V[k], b = V[(k + 1) % 3], d = la.sub(b, a);
      const t = Math.max(0, Math.min(1, la.dot(la.sub(p, a), d) / la.dot(d, d))), q = la.add(a, la.scale(d, t));
      const dist = Math.hypot(p[0] - q[0], p[1] - q[1]);
      if (dist < bd) { bd = dist; best = q; }
    }
    return best;
  }
  function draw() {
    const xs = project(c), ng = [2 * (c[0] - xs[0]), 2 * (c[1] - xs[1])];
    const active = [0, 1, 2].filter((k) => F[k](xs) > -1e-9);
    // multipliers on the active set: -∇f₀ = Σ λ_k ∇f_k
    const lam = [0, 0, 0];
    if (Math.hypot(...ng) > 1e-12) {
      if (active.length === 1) { const g = GR[active[0]]; lam[active[0]] = la.dot(ng, g) / la.dot(g, g); }
      else if (active.length >= 2) {
        const [i, j] = active, sol = la.solve([[GR[i][0], GR[j][0]], [GR[i][1], GR[j][1]]], ng);
        lam[i] = sol[0]; lam[j] = sol[1];
      }
    }
    plot.clear();
    plot.line([...V, V[0]], { color: C.base, width: 2, fill: alpha(C.base, 0.15) });
    plot.axes({ origin: true });
    const r0 = Math.hypot(c[0] - xs[0], c[1] - xs[1]), cx = plot.ctx;
    cx.save(); cx.beginPath(); cx.rect(plot.m, plot.m, plot.W - 2 * plot.m, plot.H - 2 * plot.m); cx.clip();   // only inside the plot area
    for (const k of [0.5, 1, 1.5, 2, 2.5, 3]) { const rr = r0 * k; if (rr > 0.02) plot.ellipse(c, [[rr * rr, 0], [0, rr * rr]], 1, { color: alpha(C.gray, 0.5), width: 1 }); }
    if (r0 > 1e-9) plot.ellipse(c, [[r0 * r0, 0], [0, r0 * r0]], 1, { color: C.gray, width: 1.5 });
    const s = 0.25;
    if (active.length === 2) {
      const [i, j] = active;
      plot.line([xs, la.add(xs, la.scale(GR[i], 3)), la.add(xs, la.scale(GR[j], 3)), xs], { color: alpha(C.green, 0), width: 0, fill: alpha(C.green, 0.15) });
    }
    cx.restore();
    active.forEach((k) => { if (lam[k] > 1e-9) plot.arrow(xs, la.add(xs, la.scale(GR[k], s * lam[k])), { color: C.darkgreen, width: 2, label: `λ${k + 1}∇f${k + 1}` }); });
    if (Math.hypot(...ng) > 1e-9) plot.arrow(xs, la.add(xs, la.scale(ng, s)), { color: C.blue, label: '-∇f₀' });
    plot.point(c[0], c[1], { color: C.orange, r: 6, label: 'c' });
    plot.point(xs[0], xs[1], { color: C.black, r: 5, label: 'x*' });
    const names = ['f₁', 'f₂', 'f₃'];
    plot.tag(plot.xlim[0] + 0.05, plot.ylim[0] + 0.05, `x* = (${fmt(xs[0])}, ${fmt(xs[1])}),  p* = ${fmt(r0 * r0)}`, { baseline: 'bottom' });
    barsUpdate(lamBars, [0, 1, 2].map((k) => ({ label: ['λ₁*', 'λ₂*', 'λ₃*'][k], sub: active.includes(k) ? 'active' : 'inactive', value: lam[k], color: active.includes(k) ? C.darkgreen : C.gray, highlight: lam[k] > 1e-9 })), 1, C, (v) => fmt(v, 3));
    // the slack -f_i(x*) >= 0 of every constraint: zero exactly for the active ones
    const fv = [0, 1, 2].map((k) => Math.max(0, -F[k](xs)));
    const fItems = fv.map((v, k) => ({ label: `-${names[k]}(x*)`, value: v < 1e-9 ? 0 : v, color: C.orange }));
    barsUpdate(fBars, fItems, 1, C, (v) => fmt(v, 3));
    ui.readout.textContent = active.length ? `active: ${active.map((k) => names[k]).join(', ')};  λᵢ* fᵢ(x*) = 0 for all i` : 'no active constraint: c is feasible, all λᵢ* = 0';
  }
  draw();
}

// bars(...).update with a minimum height of the value axis (the library scales the axis to the largest value, which
// fails when all values are 0)
function barsUpdate(B, items, minTop, C, format) {
  const top = Math.max(...items.map((it) => it.value)) * 1.25;
  if (top >= minTop) { B.update(items); return; }
  const P = B.plot;
  P.setLimits([0, items.length], [0, minTop]);
  P.clear().axes({ xticks: [] });
  items.forEach((it, i) => {
    const v = Math.max(0, it.value), col = it.color || C.base;
    if (v > 0) P.line([[i + 0.18, 0], [i + 0.18, v], [i + 0.82, v], [i + 0.82, 0]], { color: col, width: 1, fill: col + 'bf' });
    P.text(i + 0.5, v + minTop * 0.02, format(v), { align: 'center', baseline: 'bottom', size: it.highlight ? 13 : 12, color: it.highlight ? C.darkgreen : C.black });
    P.text(i + 0.5, -minTop * 0.02, it.label, { align: 'center', baseline: 'top', size: 10, color: C.gray });
    if (it.sub) P.text(i + 0.5, -minTop * 0.11, it.sub, { align: 'center', baseline: 'top', size: 9, color: C.gray });
  });
}
