// Penalty functions (slides "Penalty Function" ... "Penalty Functions (cont.)") and Geek Breaks "Penalty = noise model
// (1/3)-(3/3)": φ(r) = −log p(r); Gaussian ↔ r², Laplace ↔ |r|.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, select, fmt, alpha, column } = PR;
  const ui = layout(el, {
    title: 'Penalty functions and the noise models behind them',
    caption: 'Left: the penalties φ(r) of the slides for the chosen parameter a (switch curves on and off). Right: Gaussian (blue) and ' +
      'Laplace (orange) noise, both with variance 1, as densities p(r) or as penalties −log p(r) without constants (r²/2 and √2|r|). ' +
      'The red marker is the residual r of the slider. Right, bottom: what each switched-on penalty charges for this r.',
  });
  const L = new Plot(ui.stage, { width: 420, height: 380, xlim: [-3, 3], ylim: [-0.2, 4], xlabel: 'r', ylabel: 'φ(r)' });
  const col = column(ui.stage);
  const R = new Plot(col, { width: 310, height: 200, xlim: [-5, 5], ylim: [0, 0.75], xlabel: 'r' });
  const bp = new Plot(col, { width: 310, height: 170, xlim: [0, 1], ylim: [0, 1], ylabel: 'φ(r)' });
  const a = slider(ui.controls, 'a', { min: 0.25, max: 2.5, step: 0.05, value: 1 }, draw);
  const r = slider(ui.controls, 'residual r', { min: -5, max: 5, step: 0.05, value: 2 }, draw);
  const view = select(ui.controls, 'right plot', [['p', 'densities p(r)'], ['nl', 'penalties −log p(r)']], 'p', draw);
  const curves = [
    ['L₁ |r|', C.green, () => (x) => Math.abs(x)],
    ['L₂ r²', C.base, () => (x) => x * x],
    ['log barrier', C.red, (A) => (x) => (Math.abs(x) < A ? -A * A * Math.log(1 - (x / A) ** 2) : NaN)],
    ['dead zone', C.yellow, (A) => (x) => (Math.abs(x) <= A ? 0 : Math.abs(x) - A)],
    ['large error', C.gray, (A) => (x) => (Math.abs(x) <= A ? x * x : A * A)],
    ['Huber', '#7b3f99', (A) => (x) => (Math.abs(x) <= A ? x * x : A * (2 * Math.abs(x) - A))],
  ].map(([n, col, f], i) => ({ n, col, f, on: checkbox(ui.controls, n, i === 0 || i === 1 || i === 5, draw) }));
  // draw f() clipped to the plot area (curves leave the visible range)
  const clipped = (P, f) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); f(); c.restore(); };
  function draw() {
    const A = a.get(), x = r.get();
    L.clear(); L.axes({ origin: true });
    clipped(L, () => curves.forEach((c) => { if (c.on.get()) L.fn(c.f(A), { color: c.col, width: 2.5, dash: c.n === 'large error' ? [6, 4] : null }, 600); }));
    if (curves[2].on.get()) [-A, A].forEach((v) => L.line([[v, -0.2], [v, 4]], { color: alpha(C.red, .4), width: 1, dash: [2, 3] }));
    if (Math.abs(x) <= 3) L.line([[x, -0.2], [x, 4]], { color: C.red, width: 1, dash: [3, 3] });
    const g = (t) => Math.exp(-t * t / 2) / Math.sqrt(2 * Math.PI), lap = (t) => Math.exp(-Math.SQRT2 * Math.abs(t)) / Math.SQRT2;
    R.clear();
    if (view.get() === 'p') {
      R.setLimits([-5, 5], [0, 0.75]); R.axes({ origin: true });
      R.fn(g, { color: C.base, width: 2.5 }); R.fn(lap, { color: C.orange, width: 2.5 }, 600);
      R.point(x, g(x), { color: C.base, r: 4 }); R.point(x, lap(x), { color: C.orange, shape: 's', r: 4 });
    } else {
      R.setLimits([-5, 5], [0, 16]); R.axes({ origin: true });
      R.fn((t) => t * t / 2, { color: C.base, width: 2.5 }); R.fn((t) => Math.SQRT2 * Math.abs(t), { color: C.orange, width: 2.5 });
      R.point(x, x * x / 2, { color: C.base, r: 4 }); R.point(x, Math.SQRT2 * Math.abs(x), { color: C.orange, shape: 's', r: 4 });
    }
    R.line([[x, 0], [x, view.get() === 'p' ? 0.75 : 16]], { color: C.red, width: 1, dash: [3, 3] });
    const pv = view.get() === 'p', yt = pv ? 0.73 : 15.7;
    R.tag(-4.9, yt, pv ? `Gaussian p = ${fmt(g(x), 3)}` : `Gaussian r²/2 = ${fmt(x * x / 2, 3)}`, { size: 10, baseline: 'top', color: C.base });
    R.tag(4.9, yt, pv ? `Laplace p = ${fmt(lap(x), 3)}` : `Laplace √2|r| = ${fmt(Math.SQRT2 * Math.abs(x), 3)}`, { size: 10, align: 'right', baseline: 'top', color: C.orange });
    // what the active penalties charge for r (log barrier: ∞ outside (−a, a))
    const short = { 'L₁ |r|': 'L₁', 'L₂ r²': 'L₂', 'log barrier': 'barrier', 'dead zone': 'dead z.', 'large error': 'large', Huber: 'Huber' };
    const act = curves.filter((c) => c.on.get()).map((c) => ({ c, v: c.f(A)(x) }));
    const top = Math.max(0.5, ...act.map((o) => o.v).filter((v) => isFinite(v))) * 1.3;
    bp.setLimits([0, Math.max(act.length, 1)], [0, top]);
    bp.clear().axes({ xticks: [] });
    act.forEach(({ c, v }, i) => {   // ∞ drawn as a full-height hatched bar
      const h = isFinite(v) ? v : top * 0.88;
      bp.line([[i + 0.18, 0], [i + 0.18, h], [i + 0.82, h], [i + 0.82, 0]], { color: c.col, width: 1, fill: alpha(c.col, isFinite(v) ? 0.75 : 0.3) });
      bp.text(i + 0.5, h + top * 0.02, isFinite(v) ? fmt(v, 3) : '∞', { align: 'center', baseline: 'bottom', size: 12 });
      bp.text(i + 0.5, -top * 0.02, short[c.n], { align: 'center', baseline: 'top', size: 10, color: C.gray });
    });
    ui.readout.textContent = '';
  }
  draw();
}
