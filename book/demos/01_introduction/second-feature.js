// Why a second feature helps (slide "Why a Second Feature Helps"): two correlated Gaussian classes with means
// (-0.5, 0.5) and (0.5, -0.5) and covariance [[1, ρ], [ρ, 1]]. Each marginal is N(∓0.5, 1) and overlaps strongly,
// jointly the classes are separated by the line x_2 = x_1 (for every ρ).
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Two overlapping features, one good feature vector',
    caption: 'Blue dots: class 1, orange squares: class 2 (60 samples each), ellipses: one and two standard deviations. ' +
      'The curves on top and on the right are the marginal densities p(x₁|y) and p(x₂|y) -- the projections of the cloud ' +
      'onto each axis. Black: the best decision boundary x₂ = x₁. Move ρ to change the correlation of the features.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 440, xlim: [-3, 4.9], ylim: [-3, 4.9], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const rho = slider(ui.controls, 'correlation ρ', { min: -0.5, max: 0.95, step: 0.05, value: 0.9 }, draw);
  const reg = checkbox(ui.controls, 'show decision regions', true, draw);
  const r = rng(4), Z = Array.from({ length: 120 }, () => [r.normal(), r.normal()]);
  const mu = [[-0.5, 0.5], [0.5, -0.5]];
  const g = (x, m) => Math.exp(-0.5 * (x - m) ** 2) / Math.sqrt(2 * Math.PI);
  const Phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989422804 * Math.exp(-x * x / 2); const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x > 0 ? 1 - p : p; };
  function draw() {
    const p = rho.get(), S = [[1, p], [p, 1]], l22 = Math.sqrt(1 - p * p);
    const X = Z.map(([a, b], i) => { const k = i < 60 ? 0 : 1; return [mu[k][0] + a, mu[k][1] + p * a + l22 * b, k]; });
    plot.clear();
    if (reg.get()) plot.field((u, v) => (u > 3 || v > 3 ? null : alpha(v > u ? C.base : C.orange, 0.1)), 6);
    plot.axes({ xticks: [-3, -2, -1, 0, 1, 2, 3], yticks: [-3, -2, -1, 0, 1, 2, 3] });
    plot.line([[-3, -3], [3, 3]], { color: C.black, width: 2.5 });
    for (let k = 0; k < 2; k++) for (const s of [1, 2]) plot.ellipse(mu[k], S, s, { color: PR.CLASS[k], width: s === 1 ? 2 : 1 });
    for (const [a, b, k] of X) if (Math.max(Math.abs(a), Math.abs(b)) < 3) plot.point(a, b, { color: PR.CLASS[k], shape: k ? 's' : 'o', r: 3 });
    // marginal densities above (x_1) and right (x_2), scaled by 4 as on the slide
    plot.line([[-3, 3.2], [3, 3.2]], { color: C.gray, width: 1 }); plot.line([[3.2, -3], [3.2, 3]], { color: C.gray, width: 1 });
    for (let k = 0; k < 2; k++) {
      const xs = Array.from({ length: 121 }, (_, i) => -3 + i * 0.05);
      plot.line(xs.map((x) => [x, 3.2 + 4 * g(x, mu[k][0])]), { color: PR.CLASS[k], width: 2 });
      plot.line(xs.map((x) => [3.2 + 4 * g(x, mu[k][1]), x]), { color: PR.CLASS[k], width: 2 });
    }
    plot.text(-2.9, 4.45, 'p(x₁|y)', { size: 11 }); plot.text(3.3, -2.8, 'p(x₂|y)', { size: 11 });
    const D = Math.sqrt(2 / (1 - p));                 // Mahalanobis distance of the class means
    const emp = X.filter(([a, b, k]) => (b > a ? 0 : 1) !== k).length;
    ui.readout.textContent = `error with x₁ alone (best threshold 0): Φ(−0.5) = ${fmt(100 * Phi(-0.5), 3)} %;  ` +
      `with both features: Φ(−Δ/2) = ${fmt(100 * Phi(-D / 2), 3)} % (Δ = ${fmt(D)});  errors on the 120 samples shown: ${emp}`;
  }
  draw();
}
