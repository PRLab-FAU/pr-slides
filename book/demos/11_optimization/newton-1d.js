// Newton in one dimension and quadratic convergence (slide "Newton's Method", Geek Breaks "Quadratic convergence (1/3)-(3/3)").
// x_(k+1) = x_k - t f'(x_k) / f''(x_k); damped: t from backtracking (alpha = 0.25, beta = 0.5).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, button, fmt } = PR;
  const ui = layout(el, {
    title: 'Newton: jump to the minimum of the local parabola',
    caption: 'Left: f (black) and the second order Taylor parabola at the current iterate (dashed); orange dots: Newton iterates. ' +
      'Right: log₁₀ of the error |x_k − x*| for Newton (orange) and gradient descent with t = 0.25 (blue). Press “Step” to add ' +
      'one Newton iteration; the tag shows the current iterate.',
  });
  const left = new Plot(ui.stage, { width: 360, height: 300, xlim: [0.3, 2.5], ylim: [-2, 2], xlabel: 'x', ylabel: 'f(x)' });
  const right = new Plot(ui.stage, { width: 300, height: 300, xlim: [0, 8], ylim: [-16, 3], xlabel: 'k', ylabel: 'log₁₀|x_k − x*|' });
  const F = {
    heron: { name: 'x³/3 − 2x (Heron)', f: (x) => x ** 3 / 3 - 2 * x, d1: (x) => x * x - 2, d2: (x) => 2 * x, xs: Math.SQRT2, x0: 1, r: [0.3, 2.5], s: [0.3, 3] },
    soft: { name: '√(1 + x²) (needs damping)', f: (x) => Math.sqrt(1 + x * x), d1: (x) => x / Math.sqrt(1 + x * x), d2: (x) => (1 + x * x) ** -1.5, xs: 0, x0: 1.5, r: [-4, 4], s: [-3, 3] },
    quart: { name: '0.001 x⁴ (f″(x*) = 0)', f: (x) => 0.001 * x ** 4, d1: (x) => 0.004 * x ** 3, d2: (x) => 0.012 * x * x, xs: 0, x0: -8, r: [-10, 10], s: [-10, 10] },
  };
  const fs = select(ui.controls, 'f', Object.entries(F).map(([k, v]) => [k, v.name]), 'heron', () => { x0.set(F[fs.get()].x0); reset(); }); fs.set('heron');
  const x0 = slider(ui.controls, 'x₀', { min: -10, max: 10, step: 0.05, value: 1 }, reset);
  const damp = checkbox(ui.controls, 'damped (backtracking)', false, reset);
  let it = [], shown = 1;
  function newton(x, p) {
    const d = -p.d1(x) / p.d2(x);
    if (!isFinite(d)) return NaN;
    let t = 1;
    if (damp.get()) while (p.f(x + t * d) > p.f(x) + 0.25 * t * p.d1(x) * d && t > 1e-10) t *= 0.5;
    return x + t * d;
  }
  function reset() {
    const p = F[fs.get()];
    let x = Math.min(p.s[1], Math.max(p.s[0], x0.get()));
    it = [x];
    for (let k = 0; k < 8; k++) { x = newton(x, p); if (!isFinite(x) || Math.abs(x) > 1e12) break; it.push(x); }
    shown = 1; draw();
  }
  function draw() {
    const p = F[fs.get()], [a, b] = p.r, n = Math.min(shown, it.length);
    const ys = PR.linspace(a, b, 200).map(p.f), lo = Math.min(...ys), hi = Math.max(...ys);
    left.setLimits(p.r, [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)]);
    left.clear().axes();
    left.fn(p.f, { color: C.black, width: 2.5 });
    const xk = it[n - 1];
    if (Math.abs(xk) < 1e6) left.fn((x) => p.f(xk) + p.d1(xk) * (x - xk) + 0.5 * p.d2(xk) * (x - xk) ** 2, { color: C.gray, width: 1.5, dash: [6, 4] });
    left.point(p.xs, p.f(p.xs), { color: C.green, r: 5 });
    for (let k = 0; k < n; k++) if (it[k] >= a && it[k] <= b) left.point(it[k], p.f(it[k]), { color: k === n - 1 ? C.red : C.orange, r: 4.5, label: `x${'₀₁₂₃₄₅₆₇₈'[k]}` });
    // right: errors; gradient descent x <- x - 0.25 f'(x)
    right.clear().axes();
    const err = (x) => Math.max(-16, Math.log10(Math.max(Math.abs(x - p.xs), 1e-17)));
    const gdx = [Math.min(p.s[1], Math.max(p.s[0], x0.get()))];
    for (let k = 0; k < 8; k++) { const v = gdx[k] - 0.25 * p.d1(gdx[k]); gdx.push(isFinite(v) ? v : gdx[k]); }
    right.line(gdx.map((v, k) => [k, Math.min(1, err(v))]), { color: C.base, width: 2 });
    gdx.forEach((v, k) => right.point(k, Math.min(1, err(v)), { color: C.base, shape: 's', r: 3 }));
    const nv = it.slice(0, n).map((v, k) => [k, Math.min(1, err(v))]);
    right.line(nv, { color: C.orange, width: 2 });
    nv.forEach((q) => right.point(q[0], q[1], { color: C.orange, r: 3.5 }));
    const diverged = it.length < 9 && n === it.length && Math.abs(it[it.length - 1]) > 1e3;
    const show = (v) => (Math.abs(v) < 1e6 ? v.toPrecision(12).replace(/\.?0+$/, '') : v.toExponential(2));
    right.tag(8, 3, `x${'₀₁₂₃₄₅₆₇₈'[n - 1]} = ${show(xk)}`, { align: 'right', baseline: 'top', color: C.orange, border: C.orange });
    ui.readout.textContent = diverged ? 'Newton diverges -- try “damped”' : '';
  }
  button(ui.controls, 'Step', () => { shown = Math.min(shown + 1, it.length); draw(); });
  button(ui.controls, 'Reset', () => { shown = 1; draw(); });
  reset();
}
