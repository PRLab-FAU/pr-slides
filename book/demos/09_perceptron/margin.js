// Convergence and the margin (slides "Convergence of Learning Algorithm", Geek Break "No d in the bound"):
// separable data with margin ρ inside a ball of radius M = 1; the number of updates stays below (1 + M²)/ρ²,
// whatever the dimension d.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'Number of updates vs. the Novikoff bound',
    caption: 'Data: m = 200 samples with ‖x‖ ≤ M = 1, labelled by the hyperplane x₁ = 0: x₁ = y (ρ + U[0, 0.5]), every sample at least ρ away ' +
      '(all other coordinates random). For each ρ the perceptron (with bias, zero start, random order) runs on 10 data sets; ' +
      'dots: mean number of updates, line: the bound (1 + M²)/ρ². Right: the mean number of updates as a percentage of the bound ' +
      '(below each bar: the mean count) -- always far below 100 %.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 320, xlim: [0.04, 0.5], ylim: [0, 3.2], xlabel: 'margin ρ', ylabel: 'log₁₀ updates' });
  const d = slider(ui.controls, 'dimension d', { min: 2, max: 200, step: 1, value: 2, format: (v) => v.toFixed(0) }, () => {});
  const col = column(ui.stage);
  const ratio = bars(col, { width: 320, height: 240, ylabel: 'updates / bound (%) for each ρ', format: (v) => fmt(v, 2) });
  let results = [], dimRun = 2;
  // x₁ = y (ρ + U[0, 0.5]), the other d - 1 coordinates in a random direction with ‖x‖ ≤ 1 (as in the slide's simulation)
  function data(r, n, dim, rho) {
    const X = [];
    for (let i = 0; i < n; i++) {
      const y = r() < 0.5 ? -1 : 1, x1 = y * Math.min(rho + 0.5 * r(), 1);
      const v = Array.from({ length: dim - 1 }, () => r.normal()), len = Math.hypot(...v) || 1;
      const rad = Math.sqrt(Math.max(0, 1 - x1 * x1)) * Math.pow(r(), 1 / Math.max(1, dim - 1));
      X.push([[x1, ...v.map((t) => t / len * rad)], y]);
    }
    return X;
  }
  function perceptron(X, r) {
    const dim = X[0][0].length; let a = new Array(dim).fill(0), a0 = 0, k = 0;
    for (let pass = 0; pass < 2000; pass++) {
      let mistakes = 0;
      for (const i of r.shuffle(X.map((_, j) => j))) {
        const [x, y] = X[i];
        if (y * (x.reduce((s, xi, j) => s + xi * a[j], 0) + a0) <= 0) { a = a.map((aj, j) => aj + y * x[j]); a0 += y; k++; mistakes++; }
      }
      if (!mistakes) break;
    }
    return k;
  }
  function run() {
    const r = rng(7), dim = d.get(); dimRun = dim;
    results = [];
    for (const rho of [0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.45]) {
      let s = 0; for (let t = 0; t < 10; t++) s += perceptron(data(r, 200, dim, rho), r);
      results.push([rho, s / 10]);
    }
    draw();
  }
  function draw() {
    plot.clear().axes({ yticks: [0, 1, 2, 3] });
    plot.fn((rho) => Math.log10(2 / (rho * rho)), { color: C.base, width: 2.5, domain: [0.04, 0.5] });
    plot.text(0.33, Math.log10(2 / 0.33 ** 2) + 0.25, 'bound (1 + M²)/ρ²', { color: C.base });
    for (const [rho, k] of results) plot.point(rho, Math.log10(Math.max(k, 1)), { color: C.orange, shape: 's' });
    plot.tag(0.5, 3.2, `d = ${dimRun}, mean of 10 data sets per ρ`, { align: 'right', baseline: 'top', color: C.orange });
    ratio.update(results.map(([rho, k]) => ({ label: String(rho), value: 100 * k * rho * rho / 2, color: C.orange, sub: `${fmt(k, 3)}` })));
    ui.readout.textContent = '';
  }
  button(ui.controls, 'Run experiment', run);
  run();
}
