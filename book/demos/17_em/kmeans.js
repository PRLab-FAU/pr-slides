// k-means as the sigma -> 0 limit of EM for round, equal clusters
// (slides: Geek Break "k-means and EM (1/2) Equal round clusters", "(2/2) Turning the volume down").
// Sigma_k = sigma^2 I, p_k = 1/2: p_i1 = softmax of -|x_i - mu_k|^2 / (2 sigma^2); M-step = weighted means.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, checkbox, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'From EM to k-means: turning σ down',
    caption: 'Curve: responsibility p(1|x) of component 1 for equal round clusters of width σ. Dots: the six samples, ' +
      'coloured by their responsibilities (blue = component 1, orange = component 2). Drag the black means μ₁, μ₂; ' +
      'the crosses show the means after one EM step. For σ → 0 the curve becomes a step: hard assignments, k-means. ' +
      'Right: the responsibilities p(1|x_i) of the six samples (1 = fully component 1).',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-3, 3], ylim: [-0.45, 1.35], xlabel: 'x', ylabel: 'p(1|x)' });
  const col = column(ui.stage);
  const rb = bars(col, { width: 300, height: 200, ylabel: 'p(1|x_i) at sample x_i', ymax: 1.15, format: (v) => (v < 1e-3 && v > 0 ? v.toExponential(0) : v.toFixed(2)) });
  const X = [-2, -1.4, -0.6, 0.3, 1.1, 2.0];
  let m = [-1, 1];
  const ss = slider(ui.controls, 'log₁₀ σ', { min: -1.5, max: 0.4, step: 0.01, value: 0, format: (v) => `σ = ${fmt(10 ** v)}` }, draw);
  const hard = checkbox(ui.controls, 'hard assignments (σ → 0, k-means)', false, draw);
  button(ui.controls, 'Apply the EM step', () => { m = step(); draw(); });
  button(ui.controls, 'Reset μ = (−1, 1)', () => { m = [-1, 1]; draw(); });
  plot.draggable(() => [m[0], -0.15], (x) => { m[0] = x; });
  plot.draggable(() => [m[1], -0.15], (x) => { m[1] = x; });
  plot.onDrag(draw);
  function p1(x) {
    const d = (x - m[0]) ** 2 - (x - m[1]) ** 2;           // |x - mu1|^2 - |x - mu2|^2
    if (hard.get()) return d < 0 ? 1 : d > 0 ? 0 : 0.5;
    const s2 = (10 ** ss.get()) ** 2, z = d / (2 * s2);
    return z > 700 ? 0 : 1 / (1 + Math.exp(z));
  }
  function step() {
    const w = X.map(p1), n1 = w.reduce((a, b) => a + b, 0), n2 = X.length - n1;
    return [n1 > 1e-12 ? w.reduce((a, v, i) => a + v * X[i], 0) / n1 : m[0], n2 > 1e-12 ? w.reduce((a, v, i) => a + (1 - v) * X[i], 0) / n2 : m[1]];
  }
  function draw() {
    plot.clear(); plot.axes({ yticks: [0, 0.2, 0.4, 0.6, 0.8, 1] });
    plot.fn(p1, { color: C.blue, width: 2.5 }, 600);
    const nm = step();
    X.forEach((x) => {
      const w = p1(x);
      plot.point(x, 0, { color: w >= 0.5 ? C.base : C.orange, r: 6 });
      plot.point(x, 0, { color: alpha(w >= 0.5 ? C.orange : C.base, Math.min(w, 1 - w) * 2), r: 3 });
      plot.point(x, w, { color: C.orange, r: 3.5 });
    });
    m.forEach((v, k) => plot.point(v, -0.15, { color: C.black, r: 6, label: `μ${k ? '₂' : '₁'}` }));
    nm.forEach((v, k) => plot.point(v, -0.15, { color: k ? C.orange : C.base, shape: 'x', r: 7 }));
    nm.forEach((v, k) => plot.tag(v, -0.27, v.toFixed(2), { align: 'center', baseline: 'top', size: 10, color: k ? C.orange : C.base }));
    const w = X.map(p1);
    rb.update(w.map((v, i) => ({ label: String(X[i]), value: v, color: v >= 0.5 ? C.base : C.orange })));
    plot.tag(plot.xlim[0], plot.ylim[1], `one EM step: (${fmt(m[0])}, ${fmt(m[1])}) → (${nm[0].toFixed(2)}, ${nm[1].toFixed(2)})`, { baseline: 'top', size: 11 });
    ui.readout.textContent = '';
  }
  draw();
}
