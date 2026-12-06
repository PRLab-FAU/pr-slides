// Steepest descent in different norms (slides "Steepest Descent Methods" ..., "L2-Norm", "L1-Norm", "Coordinate Descent in
// Pictures", "L_inf-Norm", "L_P-Norm"). Normalized direction: argmin { grad^T u : ||u|| = 1 }.
export function mount(el, PR) {
  const { C, Plot, layout, select, fmt, la, bars } = PR;
  const ui = layout(el, {
    title: 'The steepest direction depends on the norm',
    caption: 'Left: the unit ball of the chosen norm. Drag the tip of −∇f (orange). Blue: the steepest descent direction Δx, the ' +
      'point of the ball that lies furthest in the direction of −∇f; dashed: the line ∇fᵀu = const touching the ball there. ' +
      'Right: steepest descent with exact line search on f(x) = ½xᵀQx, Q = diag(1, 10) rotated by 30°, in the chosen norm ' +
      '(blue) and with the L₂ norm, i.e. gradient descent (gray). Bottom: the steps every norm needs until f < 10⁻⁶ f(x⁽⁰⁾).',
  });
  const left = new Plot(ui.stage, { width: 300, height: 300, xlim: [-1.6, 1.6], ylim: [-1.6, 1.6], equal: true, xlabel: 'u₁', ylabel: 'u₂' });
  const right = new Plot(ui.stage, { width: 380, height: 300, xlim: [-1, 4.3], ylim: [-0.6, 2.4], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const cnt = bars(ui.stage, { width: 380, height: 170, ylabel: 'steps to 10⁻⁶', format: (v) => v.toFixed(0) });
  const ns = select(ui.controls, 'norm', [['l2', 'L₂ (gradient descent)'], ['l1', 'L₁ (coordinate descent)'], ['linf', 'L∞ (sign of the gradient)'],
    ['pdiag', 'L_P, P = diag of the Hessian'], ['phess', 'L_P, P = Hessian (Newton)']], 'l1', draw); ns.set('l1');
  const a = Math.PI / 6, R = [[Math.cos(a), -Math.sin(a)], [Math.sin(a), Math.cos(a)]];
  const Q = la.matmul(la.matmul(R, [[1, 0], [0, 10]]), la.T(R));
  const Pof = { pdiag: [[Q[0][0], 0], [0, Q[1][1]]], phess: Q };
  const x0 = [3.664, 1.654];
  let mg = [0.35, 0.95];                      // -grad f, draggable
  left.draggable(() => mg, (u, v) => { mg = [u, v]; draw(); });
  // normalized steepest descent direction for the gradient g
  function nsd(g, norm) {
    if (norm === 'l2') { const n = Math.hypot(...g) || 1; return [-g[0] / n, -g[1] / n]; }
    if (norm === 'l1') { const i = Math.abs(g[0]) >= Math.abs(g[1]) ? 0 : 1, u = [0, 0]; u[i] = -Math.sign(g[i]); return u; }
    if (norm === 'linf') return [-Math.sign(g[0]), -Math.sign(g[1])];
    const P = Pof[norm], v = la.solve(P, g), n = Math.sqrt(Math.max(la.dot(g, v), 1e-300));
    return [-v[0] / n, -v[1] / n];
  }
  const f = (x) => 0.5 * la.dot(x, la.matvec(Q, x));
  function run(norm, max = 200) {
    const path = [x0];
    let x = x0;
    for (let k = 0; k < max; k++) {
      const g = la.matvec(Q, x), d = nsd(g, norm), den = la.dot(d, la.matvec(Q, d));
      if (!(den > 0) || Math.hypot(...g) < 1e-12) break;
      const t = -la.dot(g, d) / den;            // exact line search for a quadratic
      x = la.add(x, la.scale(d, t)); path.push(x);
      if (f(x) < 1e-6 * f(x0)) break;
    }
    return path;
  }
  function ball(norm) {
    if (norm === 'l2') return PR.linspace(0, 2 * Math.PI, 100).map((t) => [Math.cos(t), Math.sin(t)]);
    if (norm === 'l1') return [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]];
    if (norm === 'linf') return [[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]];
    const P = Pof[norm], { values, vectors } = la.eigSym(P);
    return PR.linspace(0, 2 * Math.PI, 100).map((t) => { const c = Math.cos(t) / Math.sqrt(values[0]), s = Math.sin(t) / Math.sqrt(values[1]); return [c * vectors[0][0] + s * vectors[1][0], c * vectors[0][1] + s * vectors[1][1]]; });
  }
  function draw() {
    const norm = ns.get(), g = [-mg[0], -mg[1]], d = nsd(g, norm);
    left.clear().axes({ origin: true, grid: false });
    left.line(ball(norm), { color: C.base, width: 2, fill: PR.alpha(C.base, 0.08) });
    const perp = [-g[1], g[0]], pn = Math.hypot(...perp) || 1;
    left.line([la.add(d, la.scale(perp, 3 / pn)), la.sub(d, la.scale(perp, 3 / pn))], { color: C.gray, width: 1, dash: [5, 4] });
    left.arrow([0, 0], mg, { color: C.orange, label: '−∇f' });
    left.arrow([0, 0], d, { color: C.blue, label: 'Δx' });
    const p = run(norm), pg = run('l2');
    right.clear().axes();
    for (const c of [0.244, 0.671, 1.844, 5.073, 17.6]) right.ellipse([0, 0], la.inv(Q), Math.sqrt(c), { color: C.lightgray, width: 1 });
    right.point(0, 0, { color: C.green, r: 5 });
    right.line(pg, { color: C.gray, width: 1.5 });
    right.line(p, { color: C.base, width: 2.5 });
    p.forEach((q, i) => right.point(q[0], q[1], { color: i ? C.base : C.black, r: i ? 2.5 : 4.5, label: i ? null : 'x⁽⁰⁾' }));
    const NAMES = { l2: 'L₂', l1: 'L₁', linf: 'L∞', pdiag: 'L_P diag', phess: 'L_P Hessian' };
    cnt.update(Object.keys(NAMES).map((n) => { const k = run(n).length - 1; return { label: NAMES[n], value: k, color: n === norm ? C.base : C.lightgray, highlight: n === norm, sub: k >= 200 ? '≥ 200' : '' }; }));
    right.tag(4.3, 2.4, `${p.length - 1} steps (L₂: ${pg.length - 1})`, { align: 'right', baseline: 'top', color: C.base });
    ui.readout.textContent = `−∇f = (${fmt(mg[0])}, ${fmt(mg[1])}) → Δx = (${fmt(d[0])}, ${fmt(d[1])}), ∇fᵀΔx = ${fmt(la.dot(g, d))}`;
  }
  draw();
}
