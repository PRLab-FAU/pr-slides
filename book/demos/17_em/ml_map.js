// ML vs. MAP estimate of the mean of a 1-D Gaussian with known sigma = 1
// (slides: "Parameter Estimation", "Parameter Estimation (cont.)").
// Prior N(mu0, tau^2), m samples with mean xbar: posterior precision m/sigma^2 + 1/tau^2.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, legend, trace, bars, column } = PR;
  const ui = layout(el, {
    title: 'ML vs. MAP: estimating a mean with a prior',
    caption: 'Black ticks: the m samples. Gray dashed: prior p(μ). Blue: likelihood p(x₁,…,x_m|μ), peak = ML estimate. ' +
      'Orange: posterior p(μ|x₁,…,x_m), peak = MAP estimate. All curves are scaled to height 1. Known σ = 1. Right, top: the ' +
      'posterior precision as the sum of data and prior precision; right, bottom: the MAP estimate for every m (dashed: the ' +
      'current m) approaching the ML estimate x̄ (blue).',
  });
  const left = column(ui.stage);
  const plot = new Plot(left, { width: 440, height: 300, xlim: [-1, 4], ylim: [0, 1.2], xlabel: 'μ' });
  legend(left, [['#8a8a8a', 'prior', '-'], [C.base, 'likelihood', '-'], [C.orange, 'posterior', '-']]);
  const col = column(ui.stage);
  const pb = bars(col, { width: 300, height: 150, ylabel: 'precision' });
  const tr = trace(col, { width: 300, height: 150, xlabel: 'samples m', ylabel: 'estimate of μ' });
  const SLIDE = [1.8, 2.6, 1.1, 2.9, 2.1];            // the five samples of the slide, mean 2.1
  const base = (() => { const r = rng(7); return Array.from({ length: 200 }, () => r.normal()); })();
  const sm = slider(ui.controls, 'samples m', { min: 1, max: 200, step: 1, value: 5, format: (v) => v.toFixed(0) }, draw);
  const sx = slider(ui.controls, 'sample mean x̄', { min: -0.5, max: 3.5, step: 0.05, value: 2.1 }, draw);
  const st = slider(ui.controls, 'prior std τ', { min: 0.1, max: 3, step: 0.05, value: 0.5 }, draw);
  const s0 = slider(ui.controls, 'prior mean μ₀', { min: -1, max: 3, step: 0.05, value: 0 }, draw);
  button(ui.controls, 'Slide example', () => { sm.set(5); sx.set(2.1); st.set(0.5); s0.set(0); draw(); });
  button(ui.controls, 'm = 50', () => { sm.set(50); draw(); });

  function samples(m, xbar) {
    if (m === 5) return SLIDE.map((v) => v - 2.1 + xbar);
    const s = base.slice(0, m), mean = s.reduce((a, b) => a + b, 0) / m;
    return s.map((v) => v - mean + xbar);            // exactly mean xbar
  }
  function draw() {
    const m = sm.get(), xbar = sx.get(), tau = st.get(), mu0 = s0.get();
    const prec = m / 1 + 1 / (tau * tau), map = (m * xbar + mu0 / (tau * tau)) / prec;
    plot.clear(); plot.axes();
    plot.fn((u) => Math.exp(-((u - mu0) ** 2) / (2 * tau * tau)), { color: C.gray, width: 2, dash: [6, 4] });
    plot.fn((u) => Math.exp(-((u - xbar) ** 2) * m / 2), { color: C.base, width: 2.5 }, 600);
    plot.fn((u) => Math.exp(-((u - map) ** 2) * prec / 2), { color: C.orange, width: 2.5 }, 600);
    for (const v of samples(m, xbar)) plot.line([[v, 0], [v, 0.07]], { color: C.black, width: 1.5 });
    plot.line([[xbar, 0], [xbar, 1.05]], { color: C.base, width: 1.5 });
    plot.line([[map, 0], [map, 1.05]], { color: C.orange, width: 1.5 });
    plot.text(xbar, 1.12, `ML ${fmt(xbar)}`, { color: C.base, align: 'center' });
    plot.text(map, 1.12, `MAP ${fmt(map)}`, { color: C.orange, align: map < xbar ? 'right' : 'left' });
    pb.update([
      { label: 'data m/σ²', value: m, color: C.base },
      { label: 'prior 1/τ²', value: 1 / (tau * tau), color: C.gray },
      { label: 'posterior', parts: [[m, C.base], [1 / (tau * tau), C.gray]], highlight: true },
    ]);
    const curve = [];
    for (let mm = 1; mm <= 200; mm++) curve.push([mm, (mm * xbar + mu0 / (tau * tau)) / (mm + 1 / (tau * tau))]);
    const lo = Math.min(mu0, xbar, map), hi = Math.max(mu0, xbar, map), pad = Math.max(0.2, (hi - lo) * 0.15);
    tr.update([{ points: [[1, xbar], [200, xbar]], color: C.base, dash: [5, 4] }, { points: curve, color: C.orange }], { mark: m, xlim: [0, 200], ylim: [lo - pad, hi + pad] });
    tr.plot.point(m, map, { color: C.orange, r: 4 });
    ui.readout.textContent = `μ̂_MAP = (m x̄ + μ₀/τ²) / (m + 1/τ²) = ${fmt(m * xbar + mu0 / (tau * tau))} / ${fmt(prec)} = ${fmt(map)}`;
  }
  draw();
}
