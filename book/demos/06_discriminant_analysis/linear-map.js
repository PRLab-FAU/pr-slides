// Linear maps of Gaussians in 1-D (Geek Break "Linear maps of Gaussians (1/3)"): x ~ N(0,1), x' = a x ~ N(0, a^2).
// The interval [c, c + 0.5] is mapped to [a c, a (c + 0.5)]; both hold the same probability, so the density of x'
// is p'(x') = p(x'/a) / |a|. Slide: a = 2, [0.5, 1] -> [1, 2], probability 0.150, peaks 0.399 and 0.199.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, gaussPdf, bars, column } = PR;
  const ui = layout(el, {
    title: 'Stretching by a divides the density by |a|',
    caption: 'Blue: p(x) = N(0, 1) with the interval [c, c + 0.5] shaded; orange: the density of x′ = a x, which is ' +
      'N(0, a²), with the image interval [a c, a(c + 0.5)] shaded. Both shaded areas are equal. Right: the probability ' +
      'of the interval and the interval width for x and x′, and the two peak heights -- width × a, height ÷ a.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 340, xlim: [-6, 6], ylim: [0, 0.45], xlabel: 'x, x′' });
  const col = column(ui.stage);
  const pb = bars(col, { width: 300, height: 170, ylabel: 'probability of the interval', format: (v) => v.toFixed(3) });
  const hb = bars(col, { width: 300, height: 170, ylabel: 'width and peak height', format: (v) => v.toFixed(3) });
  const a = slider(ui.controls, 'stretch a', { min: 0.25, max: 3, step: 0.05, value: 2 }, draw);
  const c = slider(ui.controls, 'interval start c', { min: -2, max: 2, step: 0.05, value: 0.5 }, draw);
  const erf = (z) => { const t = 1 / (1 + 0.3275911 * Math.abs(z)), y = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z); return Math.sign(z) * y; };
  const Phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
  function area(f, lo, hi, col) {
    const xs = PR.linspace(lo, hi, 40);
    plot.line([[lo, 0], ...xs.map((x) => [x, f(x)]), [hi, 0]], { color: col, width: 0, fill: alpha(col, 0.35) });
  }
  function draw() {
    const A = a.get(), lo = c.get(), hi = lo + 0.5;
    const p = (x) => gaussPdf(x, 0, 1), q = (x) => gaussPdf(x, 0, A);   // q(x') = p(x'/A)/A
    plot.setLimits([-6, 6], [0, Math.max(0.45, 1.15 * q(0))]);
    plot.clear(); plot.axes();
    area(p, lo, hi, C.base); area(q, A * lo, A * hi, C.orange);
    plot.fn(p, { color: C.base, width: 2.5 });
    plot.fn(q, { color: C.orange, width: 2.5 });
    const P = Phi(hi) - Phi(lo);
    pb.update([
      { label: `x ∈ [${fmt(lo)}, ${fmt(hi)}]`, value: P, color: C.base },
      { label: `x′ ∈ [${fmt(A * lo)}, ${fmt(A * hi)}]`, value: P, color: C.orange },
    ]);
    hb.update([
      { label: 'width x', value: 0.5, color: C.base }, { label: 'width x′', value: 0.5 * A, color: C.orange },
      { label: 'peak p', value: p(0), color: C.base }, { label: 'peak p′', value: q(0), color: C.orange },
    ]);
    plot.tag(-6, plot.ylim[1], `peak of p: ${p(0).toFixed(3)}`, { color: C.base, baseline: 'top' });
    plot.tag(6, plot.ylim[1], `peak of p′: ${q(0).toFixed(3)}`, { color: C.orange, align: 'right', baseline: 'top' });
    ui.readout.textContent = `x′ = a x ~ N(0, ${fmt(A * A)})`;
  }
  draw();
}
