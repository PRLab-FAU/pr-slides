// EM for the class priors only: known class-conditional densities, unknown priors
// (slides: "EM Algorithm: Example" and its continuations, "Initialization of Priors").
// p_k^(i+1) = (1/m) sum_j p_k^(i) p(x_j|k) / sum_l p_l^(i) p(x_j|l)  (average responsibility).
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, select, checkbox, rng, fmt, gauss2Pdf } = PR;
  const ui = layout(el, {
    title: 'Estimating priors with EM',
    caption: 'Left: m = 300 samples drawn from three known 2-D Gaussians (ellipses) with the true priors; gray when the labels ' +
      'are hidden. Right: the prior estimates p̂_k⁽ⁱ⁾ over the iterations (solid), the true priors (dashed) and the label ' +
      'frequencies of this sample (dotted, numbers at the right). ' +
      'Step / Run iterate the fixed-point formula; try a different start.',
  });
  const plot = new Plot(ui.stage, { width: 340, height: 340, xlim: [-4, 4.5], ylim: [-3.5, 4.5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const hp = new Plot(ui.stage, { width: 340, height: 340, xlim: [0, 20], ylim: [0, 1], xlabel: 'iteration i', ylabel: 'p̂_k' });
  const MU = [[-1.2, -0.6], [1.4, 0.2], [0.2, 2.0]];
  const SIG = [[[0.9, 0.3], [0.3, 0.7]], [[0.6, -0.2], [-0.2, 0.9]], [[1.0, 0], [0, 0.5]]];
  let X = [], Y = [], seed = 1, hist = [], dens = [];
  const sp1 = slider(ui.controls, 'true p₁', { min: 0.05, max: 0.9, step: 0.05, value: 0.5 }, newSample);
  const sp2 = slider(ui.controls, 'true p₂', { min: 0.05, max: 0.9, step: 0.05, value: 0.3 }, newSample);
  const start = select(ui.controls, 'start', [['u', 'uniform (1/3 each)'], ['s', 'skewed (0.05, 0.05, 0.9)']], 'u', reset);
  const lab = checkbox(ui.controls, 'show true labels', false, draw);
  const truth = () => { const a = sp1.get(), b = Math.min(sp2.get(), 0.95 - a); return [a, b, 1 - a - b]; };   // p3 >= 0.05
  function newSample() {
    const r = rng(seed), pi = truth();
    X = []; Y = [];
    for (let j = 0; j < 300; j++) {
      const u = r(), k = u < pi[0] ? 0 : u < pi[0] + pi[1] ? 1 : 2;
      X.push(r.gauss2(MU[k], SIG[k])); Y.push(k);
    }
    dens = X.map((x) => MU.map((m, k) => gauss2Pdf(x, m, SIG[k])));   // known p(x_j | k), precomputed
    reset();
  }
  function reset() { hist = [start.get() === 'u' ? [1 / 3, 1 / 3, 1 / 3] : [0.05, 0.05, 0.9]]; draw(); }
  function step() {
    const p = hist[hist.length - 1], a = [0, 0, 0];
    for (const d of dens) { const s = d[0] * p[0] + d[1] * p[1] + d[2] * p[2]; for (let k = 0; k < 3; k++) a[k] += p[k] * d[k] / s; }
    hist.push(a.map((v) => v / X.length)); draw();
    return hist.length <= 20;
  }
  const anim = PR.animator(step, 300);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  button(ui.controls, 'New sample', () => { anim.stop(); seed++; newSample(); });
  function draw() {
    plot.clear(); plot.axes();
    X.forEach((x, j) => plot.point(x[0], x[1], { color: lab.get() ? CLASS[Y[j]] : C.gray, r: 2.5 }));
    MU.forEach((m, k) => plot.ellipse(m, SIG[k], 2, { color: CLASS[k], width: 2 }));
    hp.setLimits([0, Math.max(20, hist.length - 1)], [0, 1]);
    hp.clear(); hp.axes();
    const pi = truth(), xe = Math.max(20, hist.length - 1);
    const freq = [0, 1, 2].map((k) => Y.filter((y) => y === k).length / Y.length), p = hist[hist.length - 1];
    for (let k = 0; k < 3; k++) {
      hp.line([[0, pi[k]], [xe, pi[k]]], { color: CLASS[k], width: 1.5, dash: [6, 4] });
      hp.line([[0, freq[k]], [xe, freq[k]]], { color: CLASS[k], width: 1, dash: [1, 3] });
      hp.line(hist.map((q, i) => [i, q[k]]), { color: CLASS[k], width: 2.5 });
      hist.forEach((q, i) => hp.point(i, q[k], { color: CLASS[k], r: 2.5 }));
    }
    // values at the right edge, spread apart so that the tags do not overlap
    const ys = p.map((v, k) => [v, k]).sort((u, v) => u[0] - v[0]);
    let last = -1;
    ys.forEach(([v, k]) => { const y = Math.max(v, last + 0.07); last = y; hp.tag(xe, y, `p̂${'₁₂₃'[k]} = ${p[k].toFixed(3)} (freq. ${freq[k].toFixed(3)})`, { align: 'right', baseline: 'bottom', size: 10, color: CLASS[k] }); });
    hp.tag(0.3, 0.98, `i = ${hist.length - 1}`, { baseline: 'top', size: 11 });
    ui.readout.textContent = `true priors (${pi.map((v) => v.toFixed(2)).join(', ')})`;
  }
  newSample();
}
