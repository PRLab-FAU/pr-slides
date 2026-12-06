// Statistical shape model (slides "Shape Modeling", "Shape Modeling (cont.)", "Application of PCA: Segmentation"):
// m training outlines with n = 8 landmarks -> shape vectors in R^16, PCA, new shapes x* = x̄ + Σ a_i e_i.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Shape model: mean shape plus a few eigenvector modes',
    caption: 'Thirty synthetic training outlines (faint) with 8 corresponding landmarks p₁ … p₈, i.e. shape vectors in R¹⁶. ' +
      'Black dashed: the mean shape x̄. Blue: x* = x̄ + a₁e₁ + a₂e₂ + a₃e₃; the sliders give aᵢ in units of the standard deviation √λᵢ.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 340, xlim: [-2, 2], ylim: [-1.5, 1.5], equal: true });
  const angles = [0, 45, 90, 135, 180, 225, 270, 315].map((a) => a * Math.PI / 180);
  const base = angles.map((t) => [1.2 * Math.cos(t), 0.8 * Math.sin(t)]);      // mean outline of the slide
  const r = rng(4);
  // training shapes: width / height variation, a bulge at the top, a small shear, landmark noise
  const train = Array.from({ length: 30 }, () => {
    const w = 1 + 0.15 * r.normal(), h = 1 + 0.08 * r.normal(), bulge = 0.12 * r.normal(), sh = 0.05 * r.normal();
    return base.flatMap(([x, y], k) => [w * x + sh * y + 0.015 * r.normal(), h * y + (k >= 1 && k <= 3 ? bulge * (k === 2 ? 1 : 0.5) : 0) + 0.015 * r.normal()]);
  });
  const mean = la.mean(train), { values: lam, vectors: E } = la.eigSym(la.cov(train, mean));
  const a = [0, 1, 2].map((i) => slider(ui.controls, `a${'₁₂₃'[i]} / √λ${'₁₂₃'[i]}`, { min: -3, max: 3, step: 0.1, value: i === 0 ? 2 : 0 }, draw));
  const showTrain = checkbox(ui.controls, 'show training shapes', true, draw);
  const pts = (v) => Array.from({ length: 8 }, (_, k) => [v[2 * k], v[2 * k + 1]]);
  const closed = (P) => [...P, P[0]];
  function draw() {
    plot.clear(); plot.axes({ grid: false });
    if (showTrain.get()) train.forEach((v) => plot.line(closed(pts(v)), { color: alpha(C.gray, .25), width: 1 }));
    plot.line(closed(pts(mean)), { color: C.black, width: 1.5, dash: [5, 4] });
    let x = [...mean];
    a.forEach((s, i) => { x = la.add(x, la.scale(E[i], s.get() * Math.sqrt(Math.max(lam[i], 0)))); });
    const P = pts(x);
    plot.line(closed(P), { color: C.blue, width: 2.5 });
    P.forEach((p, k) => plot.point(p[0], p[1], { color: C.blue, r: 4, label: `p${k + 1}` }));
    const tot = lam.reduce((s, v) => s + Math.max(v, 0), 0);
    ui.readout.textContent = `variance explained: e₁ ${fmt(100 * lam[0] / tot)} %, e₂ ${fmt(100 * lam[1] / tot)} %, e₃ ${fmt(100 * lam[2] / tot)} %` +
      `  -- three of 16 numbers describe ${fmt(100 * (lam[0] + lam[1] + lam[2]) / tot)} % of the shape variation`;
  }
  draw();
}
