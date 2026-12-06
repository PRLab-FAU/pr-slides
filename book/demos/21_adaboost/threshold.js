// The weak classifier of Viola-Jones (slide "Face Detection (cont.)" -- G_j(x) = 1 if s_j f_j(x) < s_j θ_j): a threshold
// on one feature value. Schematic densities as on the slide: faces w·N(2, 0.8²), non-faces (1 − w)·N(0, 1), parity
// s_j = −1 (face above θ). Up-weighting the faces (boosting weights) moves the optimal threshold.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'One feature, one threshold: how the boosting weights move θ_j',
    caption: 'Left: weighted densities of the feature value for faces (blue) and non-faces (orange); shaded: missed faces ' +
      '(blue) and false positives (orange); vertical line: θ_j. Right: weighted error over θ, the dot is the current θ, split ' +
      'into missed faces and false positives.',
  });
  const L = new Plot(ui.stage, { width: 360, height: 260, xlim: [-3, 5], ylim: [0, 0.42], xlabel: 'feature value f_j(x)', ylabel: 'weighted density' });
  const R = new Plot(ui.stage, { width: 300, height: 260, xlim: [-3, 5], ylim: [0, 1], xlabel: 'θ', ylabel: 'weighted error' });
  const ws = slider(ui.controls, 'total weight of the faces', { min: 0.05, max: 0.95, step: 0.05, value: 0.5 }, draw);
  const opt = checkbox(ui.controls, 'optimal θ', true, draw);
  const ts = slider(ui.controls, 'θ (if not optimal)', { min: -3, max: 5, step: 0.05, value: 1 }, draw);
  const erfc = (z) => { const t = 1 / (1 + 0.3275911 * Math.abs(z)); const y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z); return z >= 0 ? y : 2 - y; };
  const cdf = (t) => 1 - 0.5 * erfc(t / Math.SQRT2);
  const err = (th, w) => w * cdf((th - 2) / 0.8) + (1 - w) * (1 - cdf(th));
  function argmin(w) { let b = -3; for (let t = -3; t <= 5; t += 0.001) if (err(t, w) < err(b, w)) b = t; return b; }
  function draw() {
    const w = ws.get(), th = opt.get() ? argmin(w) : ts.get();
    const pf = (x) => w * gaussPdf(x, 2, 0.8), pn = (x) => (1 - w) * gaussPdf(x, 0, 1);
    L.clear();
    L.field((x, y) => (x < th && y < pf(x) ? alpha(C.base, .45) : x >= th && y < pn(x) ? alpha(C.orange, .45) : null), 3);
    L.axes();
    L.fn(pf, { color: C.base, width: 2 }); L.fn(pn, { color: C.orange, width: 2 });
    L.line([[th, 0], [th, 0.42]], { color: C.blue, width: 2.5 });
    L.arrow([th, 0.39], [th + 1.2, 0.39], { color: C.blue, label: 'face' });
    R.clear().axes();
    R.fn((t) => err(t, w), { color: C.black, width: 2.5 });
    const e = err(th, w), xt = Math.max(-1.6, Math.min(3.4, th));
    R.point(th, e, { color: C.red, r: 5 });
    R.tag(xt, e - 0.05, `θ_j = ${fmt(th, 3)}: error ${fmt(e, 3)}`, { align: 'center', baseline: 'top', size: 10, color: C.red });
    R.tag(xt, e - 0.13, `missed ${fmt(w * cdf((th - 2) / 0.8), 2)} + FP ${fmt((1 - w) * (1 - cdf(th)), 2)}`, { align: 'center', baseline: 'top', size: 10 });
    ui.readout.textContent = `face weight ${fmt(w)} : non-face weight ${fmt(1 - w)}`;
  }
  draw();
}
