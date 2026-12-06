// Descent directions and the Taylor approximation (slides "Descent Methods", "Descent Directions", "Taylor Approximation").
export function mount(el, PR) {
  const { C, Plot, layout, select, fmt, alpha, la } = PR;
  const ui = layout(el, {
    title: 'Which directions go downhill?',
    caption: 'Left: level sets of f. Drag the black point x and the tip of the search direction Δx. Orange: the gradient ∇f(x) ' +
      '(shortened), shaded: the half-plane ∇f(x)ᵀΔx < 0 of descent directions; Δx is blue if it is a descent direction, red ' +
      'otherwise. Right: f along the ray, φ(t) = f(x + tΔx) (black), with the first order (orange) and second order (green) ' +
      'Taylor approximations; green dot: the best t in [0, 2].',
  });
  const e = Math.exp;
  const F = {
    quad: {
      name: 'quadratic ½(x₁² + 4x₂²)', xlim: [-3.5, 3.5], ylim: [-2, 2.2], x: [2, 1], dx: [0.6, -1.15], levels: [0.5, 1.25, 2.5, 4, 5.5],
      f: (p) => 0.5 * (p[0] ** 2 + 4 * p[1] ** 2), g: (p) => [p[0], 4 * p[1]], H: () => [[1, 0], [0, 4]], xs: [0, 0],
    },
    boyd: {
      name: 'e^(x₁+3x₂−0.1) + e^(x₁−3x₂−0.1) + e^(−x₁−0.1)', xlim: [-1.6, 0.6], ylim: [-0.9, 0.95], x: [-1, 0.7], dx: [0.5, -0.5],
      f: (p) => e(p[0] + 3 * p[1] - 0.1) + e(p[0] - 3 * p[1] - 0.1) + e(-p[0] - 0.1),
      g: (p) => { const a = e(p[0] + 3 * p[1] - 0.1), b = e(p[0] - 3 * p[1] - 0.1), c = e(-p[0] - 0.1); return [a + b - c, 3 * a - 3 * b]; },
      H: (p) => { const a = e(p[0] + 3 * p[1] - 0.1), b = e(p[0] - 3 * p[1] - 0.1), c = e(-p[0] - 0.1); return [[a + b + c, 3 * a - 3 * b], [3 * a - 3 * b, 9 * a + 9 * b]]; },
      xs: [-Math.log(2) / 2, 0],
    },
  };
  F.boyd.levels = [0.15, 0.5, 1, 2, 4, 8].map((v) => F.boyd.f(F.boyd.xs) + v);
  const fs = select(ui.controls, 'f', Object.entries(F).map(([k, v]) => [k, v.name]), 'quad', reset); fs.set('quad');
  const left = new Plot(ui.stage, { width: 380, height: 300, xlim: [-3.5, 3.5], ylim: [-2, 2.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const right = new Plot(ui.stage, { width: 300, height: 300, xlim: [0, 2], ylim: [0, 5], xlabel: 't', ylabel: 'φ(t)' });
  let x, dx;
  left.draggable(() => x, (a, b) => { x = [a, b]; draw(); });
  left.draggable(() => la.add(x, dx), (a, b) => { dx = [a - x[0], b - x[1]]; draw(); });
  function reset() { const c = F[fs.get()]; left.setLimits(c.xlim, c.ylim, true); x = [...c.x]; dx = [...c.dx]; draw(); }
  function draw() {
    const c = F[fs.get()], g = c.g(x), H = c.H(x), gn = Math.hypot(...g) || 1;
    const R = 0.35 * (left.xlim[1] - left.xlim[0]);
    const slope = la.dot(g, dx), curv = la.dot(dx, la.matvec(H, dx));
    left.clear();
    left.field((a, b) => ((a - x[0]) * g[0] + (b - x[1]) * g[1] < 0 && Math.hypot(a - x[0], b - x[1]) < R ? alpha(C.base, 0.13) : null), 4);
    left.axes();
    for (const lv of c.levels) left.contour((a, b) => c.f([a, b]), lv, { color: C.gray, width: 1, n: 90 });
    left.point(c.xs[0], c.xs[1], { color: C.green, r: 5 });
    const tdir = [-g[1] / gn * R, g[0] / gn * R];      // tangent of the level set through x
    left.line([la.sub(x, tdir), la.add(x, tdir)], { color: C.black, width: 1, dash: [5, 4] });
    left.arrow(x, la.add(x, la.scale(g, 0.6 * R / gn)), { color: C.orange, label: '∇f' });
    left.arrow(x, la.add(x, dx), { color: slope < 0 ? C.blue : C.red });
    const tip = la.add(x, dx);
    left.tag(tip[0], tip[1], ` Δx: ∇fᵀΔx = ${fmt(slope)} ${slope < 0 ? '< 0' : '≥ 0'}`, { baseline: 'bottom', color: slope < 0 ? C.blue : C.red,
      align: left.X(tip[0]) > left.W * 0.55 ? 'right' : 'left' });
    left.point(x[0], x[1], { color: C.black, r: 5 });
    // right: phi(t) and its Taylor approximations
    const phi = (t) => c.f(la.add(x, la.scale(dx, t))), f0 = phi(0);
    const ts = PR.linspace(0, 2, 120), vals = ts.map(phi);
    const lo = Math.min(...vals, f0 + 2 * slope), hi = Math.max(...vals.filter((v) => v < f0 + 4 * Math.abs(f0) + 5));
    right.setLimits([0, 2], [Math.min(lo, f0) - 0.1 * (hi - lo + 0.1), Math.max(hi, f0) + 0.1 * (hi - lo + 0.1)]);
    right.clear().axes();
    right.fn((t) => f0 + t * slope, { color: C.orange, width: 2, dash: [6, 4] });
    right.fn((t) => f0 + t * slope + 0.5 * t * t * curv, { color: C.green, width: 2, dash: [3, 3] });
    right.fn((t) => Math.min(phi(t), right.ylim[1] + 1), { color: C.black, width: 2.5 });
    let tb = 0; ts.forEach((t, i) => { if (vals[i] < vals[Math.round(tb / 2 * 119)]) tb = t; });
    right.point(tb, phi(tb), { color: C.green, r: 5 });
    right.point(0, f0, { color: C.black, r: 4 });
    right.tag(tb, phi(tb) - 0.03 * (right.ylim[1] - right.ylim[0]), `t = ${fmt(tb)}: f = ${fmt(phi(tb))}`, { align: tb > 1 ? 'right' : tb < 0.3 ? 'left' : 'center', baseline: 'top', color: C.darkgreen, size: 10 });
    right.tag(0, f0, ` f = ${fmt(f0)}`, { baseline: 'bottom', size: 10 });
    ui.readout.textContent = `${slope < 0 ? 'descent direction' : 'not a descent direction'};  ∇f(x) = (${fmt(g[0])}, ${fmt(g[1])}),  ΔxᵀHΔx = ${fmt(curv)}`;
  }
  reset();
}
