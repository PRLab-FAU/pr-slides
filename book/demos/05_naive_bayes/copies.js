// Copying a feature (Geek Break "Copying a feature (1/3)-(3/3)" and "An idiot's model? (1/2)"): naive Bayes with k
// copies of the same feature claims p = 1/(1+e^{-2kx}); the true posterior stays 1/(1+e^{-2x}).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, sigmoid, bars, column } = PR;
  const ui = layout(el, {
    title: 'Naive Bayes counts a copied feature k times',
    caption: 'Left: posterior p(y=0|x) for p(x|y=0) = N(x; 1, 1), p(x|y=1) = N(x; −1, 1), equal priors. Gray: the true ' +
      'posterior, blue: what naive Bayes claims when x is fed k times. Top right: reliability diagram, claimed vs. true ' +
      'probability; the diagonal means calibrated. Bottom right: claimed and true probability at the current x, and the ' +
      'decision of each. Drag the orange point or use the sliders.',
  });
  const A = new Plot(ui.stage, { width: 460, height: 370, xlim: [-2, 2], ylim: [0, 1.15], xlabel: 'x', ylabel: 'p(y=0|x)' });
  const col = column(ui.stage);
  const B = new Plot(col, { width: 300, height: 180, xlim: [0, 1], ylim: [0, 1], xlabel: 'claimed', ylabel: 'true' });
  const cmp = bars(col, { width: 300, height: 180, ylabel: 'p(y=0|x)', ymax: 1.25, format: (v) => v.toFixed(3) });
  const k = slider(ui.controls, 'copies k', { min: 1, max: 10, step: 1, value: 4 }, draw);
  const xs = slider(ui.controls, 'x', { min: -2, max: 2, step: 0.05, value: 0.5 }, draw);
  A.draggable(() => [xs.get(), sigmoid(2 * k.get() * xs.get())], (u) => { xs.set(Math.round(u * 20) / 20); draw(); });
  function draw() {
    const K = k.get(), x = xs.get(), claim = sigmoid(2 * K * x), truth = sigmoid(2 * x);
    A.clear(); A.axes();
    A.line([[0, 0], [0, 1.15]], { color: C.gray, width: 1, dash: [4, 4] });
    A.line([[-2, 0.5], [2, 0.5]], { color: C.lightgray, width: 1 });
    A.fn((t) => sigmoid(2 * t), { color: C.gray, width: 2 });
    A.fn((t) => sigmoid(2 * K * t), { color: C.base, width: 2.5 });
    A.line([[x, 0], [x, Math.max(claim, truth)]], { color: C.gray, width: 1, dash: [2, 3] });
    A.point(x, truth, { color: C.gray, r: 4 });
    A.point(x, claim, { color: C.orange, r: 5 });
    // labels: the one above its point to the left, the one below to the right (both curves rise, so they stay free)
    const up = claim > truth, cl = (v) => Math.min(1.08, Math.max(0.06, v));
    const lab = (y, above, s, color) => {
      const left = above ? x > -1.2 : x > 1.2;
      A.tag(x + (left ? -0.06 : 0.06), cl(y + (above ? 0.065 : -0.065)), s, { align: left ? 'right' : 'left', color });
    };
    lab(claim, up, `claims ${claim.toFixed(2)}`, C.orange);
    lab(truth, !up, `true ${truth.toFixed(2)}`, C.gray);
    B.clear(); B.axes();
    B.line([[0, 0], [1, 1]], { color: C.gray, width: 1.5 });
    // true = 1 / (1 + ((1-p)/p)^(1/k)) for the claim p
    B.fn((p) => 1 / (1 + Math.pow((1 - p) / p, 1 / K)), { color: C.base, width: 2.5, domain: [0.0005, 0.9995] });
    B.line([[0, 0.5], [1, 0.5]], { color: C.lightgray, width: 1 }); B.line([[0.5, 0], [0.5, 1]], { color: C.lightgray, width: 1 });
    B.point(claim, truth, { color: C.orange, r: 5 });
    const dec = (p) => `decides ${p >= 0.5 ? 0 : 1}`;
    cmp.update([
      { label: 'true', value: truth, color: C.gray, sub: dec(truth) },
      { label: `naive Bayes, k = ${K}`, value: claim, color: C.base, sub: dec(claim), highlight: true },
    ]);
    ui.readout.textContent = `log-ratio 2kx = ${fmt(2 * K * x)}`;
  }
  draw();
}
