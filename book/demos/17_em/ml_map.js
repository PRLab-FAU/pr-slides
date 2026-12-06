// ML vs. MAP estimate of the mean of a 1-D Gaussian with known sigma = 1
// (slides: "Parameter Estimation", "Parameter Estimation (cont.)").
// Prior N(mu0, tau^2), m samples with mean xbar: posterior precision m/sigma^2 + 1/tau^2.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, legend } = PR;
  const ui = layout(el, {
    title: 'ML vs. MAP: estimating a mean with a prior',
    caption: 'Black ticks: the m samples. Gray dashed: prior p(μ). Blue: likelihood p(x₁,…,x_m|μ), peak = ML estimate. ' +
      'Orange: posterior p(μ|x₁,…,x_m), peak = MAP estimate. All curves are scaled to height 1. Known σ = 1.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-1, 4], ylim: [0, 1.2], xlabel: 'μ' });
  legend(ui.stage, [['#8a8a8a', 'prior', '-'], [C.base, 'likelihood', '-'], [C.orange, 'posterior', '-']]);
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
    ui.readout.textContent = `posterior precision m/σ² + 1/τ² = ${fmt(m)} + ${fmt(1 / (tau * tau))} = ${fmt(prec)};  ` +
      `μ̂_MAP = (m x̄ + μ₀/τ²) / ${fmt(prec)} = ${fmt(map)},  μ̂_ML = ${fmt(xbar)}`;
  }
  draw();
}
