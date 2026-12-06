// Newton-Raphson in 1-D (slides "Newton-Raphson Iteration" (Taylor parabola, x₁ = x₀ − f'(x₀)/f''(x₀)), "automatic step
// size control" for f(x) = 0.001x⁴ from x₀ = −10, and the Geek Break "No Newton for deep nets? (2/2)": −L(θ) of the 1-D
// data x = −2, −1, 1, 1.5, 2, y = 0, 0, 1, 0, 1 with θ* = 0.8743; gradient descent with fixed η for comparison.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, fmt, sigmoid } = PR;
  const ui = layout(el, {
    title: 'Newton-Raphson vs. gradient descent in one dimension',
    caption: 'Left: f (black), the second-order Taylor parabola at the current Newton iterate (orange) and its minimum; ' +
      'blue dots: Newton iterates, gray squares: gradient descent iterates. Drag the start point. Right: the error ' +
      '|x_k − x*| on a log scale over the iterations k (blue: Newton, gray: gradient descent with step size η).',
  });
  const Lp = new Plot(ui.stage, { width: 380, height: 280, xlim: [-12, 12], ylim: [-1, 21], xlabel: 'x' });
  const Rp = new Plot(ui.stage, { width: 300, height: 280, xlim: [0, 12], ylim: [-14, 1.5], xlabel: 'iteration k', ylabel: 'log₁₀ |x_k − x*|' });
  const DX = [[-2, 0], [-1, 0], [1, 1], [1.5, 0], [2, 1]];
  const sp = (t) => Math.max(t, 0) + Math.log1p(Math.exp(-Math.abs(t)));
  const FUN = {
    quart: { name: 'f(x) = 0.001 x⁴', f: (x) => 0.001 * x ** 4, d1: (x) => 0.004 * x ** 3, d2: (x) => 0.012 * x * x, xs: 0, x0: -10, eta: 1, xl: [-12, 12], yl: [-1, 21] },
    nll: { name: '−L(θ), 1-D data (θ* = 0.874)', f: (t) => DX.reduce((s, [x, y]) => s + (y ? sp(-t * x) : sp(t * x)), 0),
      d1: (t) => -DX.reduce((s, [x, y]) => s + (y - sigmoid(t * x)) * x, 0),
      d2: (t) => DX.reduce((s, [x]) => s + sigmoid(t * x) * (1 - sigmoid(t * x)) * x * x, 0), xs: null, x0: 0, eta: 0.3, xl: [-1.5, 3], yl: [2, 5] },
  };
  let key = 'quart', fn = FUN[key], x0 = fn.x0, k = 0, newt = [], gd = [];
  select(ui.controls, 'function', Object.entries(FUN).map(([k2, v]) => [k2, v.name]), key, (v) => {
    key = v; fn = FUN[v]; x0 = fn.x0; eta.set(fn.eta); Lp.setLimits(fn.xl, fn.yl); reset();
  });
  const eta = slider(ui.controls, 'GD step size η', { min: 0.05, max: 6, step: 0.05, value: 1 }, () => reset());
  const anim = PR.animator(() => step(), 600);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  Lp.draggable(() => [x0, Math.min(fn.f(x0), Lp.ylim[1])], (x) => { x0 = x; reset(); });
  // x* of −L by Newton with many iterations
  for (let i = 0, t = 0; i < 60; i++) { t -= FUN.nll.d1(t) / FUN.nll.d2(t); FUN.nll.xs = t; }
  function reset() {
    newt = [x0]; gd = [x0]; k = 0;
    for (let i = 0; i < 12; i++) {
      const a = newt[i], b = gd[i];
      newt.push(fn.d2(a) > 1e-300 ? a - fn.d1(a) / fn.d2(a) : a);
      gd.push(Math.abs(b) < 1e6 ? b - eta.get() * fn.d1(b) : b);
    }
    draw();
  }
  function step() { if (k >= 12) return false; k++; draw(); return k < 12; }
  const err = (x) => Math.log10(Math.max(Math.abs(x - fn.xs), 1e-10));
  function draw() {
    const xk = newt[k], f0 = fn.f(xk), f1 = fn.d1(xk), f2 = fn.d2(xk);
    Lp.clear().axes({ origin: true });
    Lp.fn((x) => { const v = fn.f(x); return v > Lp.ylim[1] ? NaN : v; }, { color: C.black, width: 2.5 });
    if (f2 > 1e-300) {
      const h = -f1 / f2, xm = xk + h;
      Lp.fn((x) => { const v = f0 + f1 * (x - xk) + 0.5 * f2 * (x - xk) ** 2; return v > Lp.ylim[1] || v < Lp.ylim[0] ? NaN : v; }, { color: C.orange, width: 2 });
      Lp.line([[xm, f0 + 0.5 * f1 * h], [xm, fn.f(xm)]], { color: C.orange, width: 1.5, dash: [3, 3] });
      Lp.point(xm, f0 + 0.5 * f1 * h, { color: C.orange, r: 4 });
      const [ya, yb] = Lp.ylim, [xa, xb] = Lp.xlim;
      Lp.tag(0.01 * (xb - xa), yb - 0.01 * (yb - ya), `step −f'/f'' = ${fmt(h, 4)}`, { color: C.orange, baseline: 'top' });   // right of the y axis
    }
    const inView = (x) => x >= Lp.xlim[0] && x <= Lp.xlim[1];
    for (let i = 0; i <= k; i++) if (inView(gd[i]) && fn.f(gd[i]) <= Lp.ylim[1]) Lp.point(gd[i], fn.f(gd[i]), { color: C.gray, shape: 's', r: 4 });
    for (let i = 0; i <= k; i++) Lp.point(newt[i], fn.f(newt[i]), { color: C.base, r: i === k ? 6 : 4, label: i === k ? `x_${k}` : null });
    Rp.clear().axes();
    Rp.line(newt.slice(0, k + 1).map((x, i) => [i, err(x)]), { color: C.base, width: 2 });
    Rp.line(gd.slice(0, k + 1).filter((x) => Math.abs(x) < 1e6).map((x, i) => [i, Math.min(err(x), 1.5)]), { color: C.gray, width: 2 });
    newt.slice(0, k + 1).forEach((x, i) => Rp.point(i, err(x), { color: C.base, r: 3 }));
    gd.slice(0, k + 1).forEach((x, i) => { if (Math.abs(x) < 1e6) Rp.point(i, Math.min(err(x), 1.5), { color: C.gray, shape: 's', r: 3 }); });
    const gdTxt = Math.abs(gd[k]) < 1e6 ? fmt(gd[k], 5) : 'diverged';
    Rp.tag(0.2, -10.4, `Newton:  x_${k} = ${fmt(xk, 5)}`, { color: C.base, baseline: 'top' });
    Rp.tag(0.2, -12.1, `GD (η = ${fmt(eta.get())}):  x_${k} = ${gdTxt}`, { color: C.gray, baseline: 'top' });
    ui.readout.textContent = `k = ${k},  x* = ${fmt(fn.xs, 4)}`;
  }
  reset();
}
