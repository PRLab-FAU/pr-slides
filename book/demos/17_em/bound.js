// EM never decreases the likelihood: the E-step builds a lower bound that touches log p(x; theta), the M-step maximizes it
// (slides: "Key Equation", "Entropy Changes with Iterations", "EM Never Decreases the Likelihood",
//  Geek Breaks "EM's guarantee (1/3)-(3/3)").
// Data: the 7 samples of the slide, model 0.5 N(0, 1) + 0.5 N(theta, 1), only theta unknown.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, linspace, trace, bars, column } = PR;
  const ui = layout(el, {
    title: 'The lower bound of EM: E-step touches, M-step climbs',
    caption: 'Black: the log-likelihood log p(x; θ). Coloured parabolas: the bound Q(θ⁽ⁱ⁾; θ) + H(θ⁽ⁱ⁾; θ⁽ⁱ⁾) built in the ' +
      'E-step at θ⁽ⁱ⁾ (dot) -- it touches the curve there and lies below it everywhere else. The M-step jumps to the top of ' +
      'the bound (arrow); the true log-likelihood there is even higher, by the entropy gain H(θ⁽ⁱ⁾; θ⁽ⁱ⁺¹⁾) − H(θ⁽ⁱ⁾; θ⁽ⁱ⁾) ≥ 0. ' +
      'Right: log p(x; θ⁽ⁱ⁾) over the iterations, and the last step split into Δ log p = ΔQ + ΔH.',
  });
  const plot = new Plot(ui.stage, { width: 450, height: 340, xlim: [-1, 5], ylim: [-36, -7], xlabel: 'θ', ylabel: 'log p(x; θ)' });
  const col = column(ui.stage);
  const tr = trace(col, { width: 300, height: 170, xlabel: 'iteration i', ylabel: 'log p(x; θ⁽ⁱ⁾)' });
  const db = bars(col, { width: 300, height: 160, ylabel: 'last step' });
  const X = [-1.2, -0.5, 0.3, 2.5, 3.1, 3.8, 4.4];
  const logN = (x, m) => -0.5 * (x - m) ** 2 - 0.5 * Math.log(2 * Math.PI);
  const logp = (t) => X.reduce((s, x) => { const a = Math.log(0.5) + logN(x, 0), b = Math.log(0.5) + logN(x, t), M = Math.max(a, b); return s + M + Math.log(Math.exp(a - M) + Math.exp(b - M)); }, 0);
  const post = (t) => X.map((x) => 1 / (1 + Math.exp(logN(x, 0) - logN(x, t))));   // q_i = p(y_i = 2 | x_i; theta)
  // Q(theta_i; theta) = sum_i sum_k q_ik log(0.5 N(x_i | m_k(theta)));  H(theta_i; theta) = -sum q_ik log p(k | x_i; theta)
  const Q = (q, t) => X.reduce((s, x, i) => s + (1 - q[i]) * (Math.log(0.5) + logN(x, 0)) + q[i] * (Math.log(0.5) + logN(x, t)), 0);
  const sp = (z) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));   // log(1 + e^z), stable
  const ent = (q, t) => X.reduce((s, x, i) => { const d = logN(x, 0) - logN(x, t); return s + q[i] * sp(d) + (1 - q[i]) * sp(-d); }, 0);
  const COLS = [C.base, C.orange, C.green, C.med, C.yellow, C.red];
  let hist = [];
  const s0 = slider(ui.controls, 'start θ⁽⁰⁾', { min: -1, max: 5, step: 0.05, value: 0.5 }, reset);
  function reset() { hist = [s0.get()]; draw(); }
  function step() {
    const t = hist[hist.length - 1], q = post(t), n = q.reduce((a, b) => a + b, 0);
    const tn = q.reduce((s, v, i) => s + v * X[i], 0) / n;         // argmax of the bound (weighted mean)
    hist.push(tn); draw();
    return Math.abs(tn - t) > 1e-6 && hist.length < 60;
  }
  const anim = PR.animator(step, 600);
  button(ui.controls, 'EM step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  const grid = linspace(-1, 5, 241), curve = grid.map((t) => [t, logp(t)]);
  function draw() {
    plot.clear(); plot.axes();
    plot.line(curve, { color: C.black, width: 2.5 });
    const shown = hist.slice(Math.max(0, hist.length - 6));
    shown.forEach((t, j) => {
      const idx = hist.length - shown.length + j, col = COLS[idx % COLS.length], q = post(t), H0 = ent(q, t);
      plot.line(grid.map((u) => [u, Q(q, u) + H0]).filter((p) => p[1] > plot.ylim[0]), { color: col, width: idx === hist.length - 1 ? 2 : 1.2, dash: idx === hist.length - 1 ? null : [4, 3] });
      plot.point(t, logp(t), { color: col, r: 5 });
      if (idx + 1 < hist.length) {
        const tn = hist[idx + 1], b = Q(q, tn) + H0;
        plot.point(tn, b, { color: col, shape: 'ring', r: 4 });
        if (logp(tn) - b > 0.4) plot.arrow([tn, b], [tn, logp(tn)], { color: col, width: 1.5, head: 7 });
      }
    });
    const i = hist.length - 1, t = hist[i], lp = hist.map(logp);
    plot.tag(plot.xlim[0], plot.ylim[1], `i = ${i}:  θ⁽ⁱ⁾ = ${fmt(t, 3)},  log p = ${fmt(logp(t), 4)}`, { baseline: 'top', size: 12 });
    const lo = Math.min(...lp), hi = Math.max(...lp), pad = Math.max(1, (hi - lo) * 0.15);
    tr.update([{ points: lp.map((v, j) => [j, v]), color: C.black }], { xlim: [0, Math.max(5, i)], ylim: [lo - pad, hi + pad] });
    lp.forEach((v, j) => tr.plot.point(j, v, { color: COLS[j % COLS.length], r: 3.5 }));
    if (i > 0) {
      const tp = hist[i - 1], q = post(tp);
      const dQ = Q(q, t) - Q(q, tp), dH = ent(q, t) - ent(q, tp);
      db.update([
        { label: 'ΔQ', value: dQ, color: C.base },
        { label: 'ΔH = KL ≥ 0', value: dH, color: C.orange },
        { label: 'Δ log p = ΔQ + ΔH', parts: [[dQ, C.base], [dH, C.orange]] },
      ]);
    } else db.update([{ label: 'ΔQ', value: 0 }, { label: 'ΔH = KL ≥ 0', value: 0 }, { label: 'Δ log p', value: 0 }]);
    ui.readout.textContent = '';
  }
  reset();
}
