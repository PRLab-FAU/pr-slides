// Backtracking (Armijo-Goldstein) line search (slides "Backtracking Line Search" and "(cont.)"; example of the
// Geek Break "Quadratic convergence (3/3)": Newton direction for f(x) = sqrt(1 + x^2), alpha = 0.25, beta = 0.5).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha, linspace, column } = PR;
  const ui = layout(el, {
    title: 'Backtracking: shrink t until f drops enough',
    caption: 'Black: f along the search direction, φ(t) = f(x + tΔx). Orange: the tangent f(x) + t∇f(x)ᵀΔx. Red: the relaxed ' +
      'line f(x) + αt∇f(x)ᵀΔx. Green band: all acceptable t (φ below the red line). The dots are the trials t = 1, β, β², … ' +
      '(red: rejected, green: accepted). Right: f itself; the arrow is the accepted step from x to x + tΔx.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [0, 1.1], ylim: [0, 4], xlabel: 't', ylabel: 'φ(t)' });
  const fx = new Plot(column(ui.stage), { width: 300, height: 220, xlim: [-2, 2], ylim: [0, 4], xlabel: 'x', ylabel: 'f(x)' });
  const P = {
    soft: { name: '√(1 + x²), Newton direction', f: (x) => Math.sqrt(1 + x * x), d: (x) => x / Math.sqrt(1 + x * x), dir: (x) => -x * (1 + x * x), x0: 1.5, r: [-2, 2] },
    quart: { name: 'x⁴ − 3x² + x, gradient direction', f: (x) => x ** 4 - 3 * x * x + x, d: (x) => 4 * x ** 3 - 6 * x + 1, dir: (x) => -(4 * x ** 3 - 6 * x + 1), x0: -1.8, r: [-2, 2] },
    par: { name: 'x²/2, gradient direction', f: (x) => x * x / 2, d: (x) => x, dir: (x) => -x, x0: 1.5, r: [-2, 2] },
  };
  const ps = select(ui.controls, 'f, Δx', Object.entries(P).map(([k, v]) => [k, v.name]), 'soft', () => { const p = P[ps.get()]; x0.set(p.x0); draw(); }); ps.set('soft');
  const x0 = slider(ui.controls, 'x', { min: -2, max: 2, step: 0.05, value: 1.5 }, draw);
  const al = slider(ui.controls, 'α', { min: 0.01, max: 0.5, step: 0.01, value: 0.25 }, draw);
  const be = slider(ui.controls, 'β', { min: 0.1, max: 0.9, step: 0.05, value: 0.5 }, draw);
  function draw() {
    const p = P[ps.get()], x = Math.max(p.r[0], Math.min(p.r[1], x0.get())), dx = p.dir(x);
    const phi = (t) => p.f(x + t * dx), f0 = p.f(x), slope = p.d(x) * dx, a = al.get(), b = be.get();
    // backtracking
    const trials = [];
    let t = 1;
    while (phi(t) > f0 + a * t * slope && trials.length < 40) { trials.push([t, false]); t *= b; }
    trials.push([t, true]);
    const ts = linspace(0, 1.1, 300), vals = ts.map(phi);
    const lo = Math.min(...vals, f0 + slope * 1.1 * a), hi = Math.max(...vals, f0, lo + 0.5);
    plot.setLimits([0, 1.1], [Math.min(lo, f0 + slope) - 0.05 * (hi - lo), hi + 0.22 * (hi - lo)]);   // headroom for the trial labels
    plot.clear();
    plot.field((s) => (phi(s) <= f0 + a * s * slope ? alpha(C.green, 0.15) : null), 3);
    plot.axes();
    plot.fn((s) => f0 + s * slope, { color: C.orange, width: 2 });
    plot.fn((s) => f0 + a * s * slope, { color: C.red, width: 2 });
    plot.fn(phi, { color: C.black, width: 2.5 });
    trials.forEach(([s, ok], i) => {
      plot.line([[s, f0 + a * s * slope], [s, phi(s)]], { color: ok ? C.green : C.red, width: 1, dash: [3, 3] });
      plot.point(s, phi(s), { color: ok ? C.green : C.red, r: 5 });
      // label the first few trials with their t (later ones crowd near t = 0)
      if (i < 4 && s > 0.06) plot.tag(s, plot.ylim[1], `t = ${fmt(s)} ${ok ? '✓' : '✗'}`, { align: s > 1 ? 'right' : 'center', baseline: 'top', color: ok ? C.darkgreen : C.red, size: 10 });
    });
    plot.point(0, f0, { color: C.black, r: 4, label: 'f(x)' });
    const xn = x + t * dx;
    // f in x-space with the step x -> x + t dx
    const ys = linspace(p.r[0], p.r[1], 200).map(p.f), ylo = Math.min(...ys), yhi = Math.max(...ys), yp = 0.12 * (yhi - ylo);
    fx.setLimits(p.r, [ylo - yp, yhi + 2 * yp]);
    fx.clear().axes();
    fx.fn(p.f, { color: C.black, width: 2 });
    if (Math.abs(xn - x) > 1e-9 && xn >= p.r[0] - 1 && xn <= p.r[1] + 1) fx.arrow([x, f0], [Math.max(p.r[0], Math.min(p.r[1], xn)), p.f(xn)], { color: C.green, width: 2 });
    fx.point(x, f0, { color: C.black, r: 4 });
    fx.tag(p.r[1], fx.ylim[1], `x + tΔx = ${fmt(xn)},  f: ${fmt(f0)} → ${fmt(p.f(xn))}`, { align: 'right', baseline: 'top', size: 10, color: C.darkgreen });
    ui.readout.textContent = `x = ${fmt(x)}, Δx = ${fmt(dx)}, ∇f(x)ᵀΔx = ${fmt(slope)};  ${trials.length} evaluation${trials.length > 1 ? 's' : ''} of f`;
  }
  draw();
}
