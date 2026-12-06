// Copying a feature (Geek Break "Copying a feature (1/3)-(3/3)" and "An idiot's model? (1/2)"): naive Bayes with k
// copies of the same feature claims p = 1/(1+e^{-2kx}); the true posterior stays 1/(1+e^{-2x}).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, sigmoid } = PR;
  const ui = layout(el, {
    title: 'Naive Bayes counts a copied feature k times',
    caption: 'Left: posterior p(y=0|x) for p(x|y=0) = N(x; 1, 1), p(x|y=1) = N(x; −1, 1), equal priors. Gray: the true ' +
      'posterior, blue: what naive Bayes claims when x is fed k times. Right: reliability diagram, claimed vs. true ' +
      'probability; the diagonal means calibrated. Drag the orange point or use the sliders.',
  });
  const A = new Plot(ui.stage, { width: 330, height: 300, xlim: [-2, 2], ylim: [0, 1.05], xlabel: 'x', ylabel: 'p(y=0|x)' });
  const B = new Plot(ui.stage, { width: 300, height: 300, xlim: [0, 1], ylim: [0, 1], equal: true, xlabel: 'claimed', ylabel: 'true' });
  const k = slider(ui.controls, 'copies k', { min: 1, max: 10, step: 1, value: 4 }, draw);
  const xs = slider(ui.controls, 'x', { min: -2, max: 2, step: 0.05, value: 0.5 }, draw);
  A.draggable(() => [xs.get(), sigmoid(2 * k.get() * xs.get())], (u) => { xs.set(Math.round(u * 20) / 20); draw(); });
  function draw() {
    const K = k.get(), x = xs.get(), claim = sigmoid(2 * K * x), truth = sigmoid(2 * x);
    A.clear(); A.axes();
    A.line([[0, 0], [0, 1.05]], { color: C.gray, width: 1, dash: [4, 4] });
    A.line([[-2, 0.5], [2, 0.5]], { color: C.lightgray, width: 1 });
    A.fn((t) => sigmoid(2 * t), { color: C.gray, width: 2 });
    A.fn((t) => sigmoid(2 * K * t), { color: C.base, width: 2.5 });
    A.line([[x, 0], [x, Math.max(claim, truth)]], { color: C.gray, width: 1, dash: [2, 3] });
    A.point(x, truth, { color: C.gray, r: 4 });
    A.point(x, claim, { color: C.orange, r: 5 });
    B.clear(); B.axes();
    B.line([[0, 0], [1, 1]], { color: C.gray, width: 1.5 });
    // true = 1 / (1 + ((1-p)/p)^(1/k)) for the claim p
    B.fn((p) => 1 / (1 + Math.pow((1 - p) / p, 1 / K)), { color: C.base, width: 2.5, domain: [0.0005, 0.9995] });
    B.line([[0, 0.5], [1, 0.5]], { color: C.lightgray, width: 1 }); B.line([[0.5, 0], [0.5, 1]], { color: C.lightgray, width: 1 });
    B.point(claim, truth, { color: C.orange, r: 5 });
    const same = (claim > 0.5) === (truth > 0.5) || x === 0;
    ui.readout.textContent = `x = ${fmt(x)}, k = ${K}: log-ratio 2kx = ${fmt(2 * K * x)}; naive Bayes claims p(y=0|x) = ${claim.toFixed(3)}, ` +
      `true ${truth.toFixed(3)}  --  ${same ? 'same decision' : 'decision differs'} (class ${x >= 0 ? 0 : 1})`;
  }
  draw();
}
