// Why a second feature helps (slide "Why a Second Feature Helps"): two correlated Gaussian classes with means
// (-0.5, 0.5) and (0.5, -0.5) and covariance [[1, ρ], [ρ, 1]]. Each marginal is N(∓0.5, 1) and overlaps strongly --
// for every ρ. Jointly the classes are separated by the line x_2 = x_1; along its normal z = (x_2 - x_1)/√2 the
// classes are N(±1/√2, 1 - ρ), so the overlap (the error Φ(-Δ/2), Δ² = 2/(1 - ρ)) shrinks as ρ grows.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, rng, fmt, alpha, linspace } = PR;
  const ui = layout(el, {
    title: 'Two overlapping features, one good feature vector',
    caption: 'Left: blue dots class 1, orange squares class 2 (60 samples each), ellipses one and two standard deviations, ' +
      'black the best decision boundary x₂ = x₁. The curves on top and on the right are the marginal densities p(x₁|y) and ' +
      'p(x₂|y): they are the same for every ρ. Top right: the same classes projected onto the normal of the boundary -- this ' +
      'is what the 2-D classifier sees; red: the overlap, i.e. the error. Bottom right: error with one feature vs. both.',
  });
  const plot = new Plot(ui.stage, { width: 400, height: 400, xlim: [-3, 4.9], ylim: [-3, 4.9], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = PR.h('div', { class: 'pr-col' });
  col.style.display = 'flex'; col.style.flexDirection = 'column'; col.style.gap = '.6rem';
  ui.stage.append(col);
  const proj = new Plot(col, { width: 330, height: 220, xlim: [-3.5, 3.5], ylim: [0, 1.4], xlabel: 'z = (x₂ − x₁)/√2', ylabel: 'p(z|y)' });
  const bars = new Plot(col, { width: 330, height: 160, xlim: [0, 3], ylim: [0, 35], ylabel: 'error (%)' });
  const rho = slider(ui.controls, 'correlation ρ', { min: -0.5, max: 0.95, step: 0.05, value: 0.9 }, draw);
  const reg = checkbox(ui.controls, 'show decision regions', true, draw);
  const r = rng(4), Z = Array.from({ length: 120 }, () => [r.normal(), r.normal()]);
  const mu = [[-0.5, 0.5], [0.5, -0.5]];
  const g = (x, m, s = 1) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
  const Phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989422804 * Math.exp(-x * x / 2); const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x > 0 ? 1 - p : p; };
  function draw() {
    const p = rho.get(), S = [[1, p], [p, 1]], l22 = Math.sqrt(1 - p * p);
    const X = Z.map(([a, b], i) => { const k = i < 60 ? 0 : 1; return [mu[k][0] + a, mu[k][1] + p * a + l22 * b, k]; });
    // ---- feature space with the marginals
    plot.clear();
    if (reg.get()) plot.field((u, v) => (u > 3 || v > 3 ? null : alpha(v > u ? C.base : C.orange, 0.1)), 6);
    plot.axes({ xticks: [-3, -2, -1, 0, 1, 2, 3], yticks: [-3, -2, -1, 0, 1, 2, 3] });
    plot.line([[-3, -3], [3, 3]], { color: C.black, width: 2.5 });
    for (let k = 0; k < 2; k++) for (const s of [1, 2]) plot.ellipse(mu[k], S, s, { color: PR.CLASS[k], width: s === 1 ? 2 : 1 });
    for (const [a, b, k] of X) if (Math.max(Math.abs(a), Math.abs(b)) < 3) plot.point(a, b, { color: PR.CLASS[k], shape: k ? 's' : 'o', r: 3 });
    // marginal densities above (x_1) and right (x_2), scaled by 4 as on the slide
    plot.line([[-3, 3.2], [3, 3.2]], { color: C.gray, width: 1 }); plot.line([[3.2, -3], [3.2, 3]], { color: C.gray, width: 1 });
    const xs = linspace(-3, 3, 121);
    for (let k = 0; k < 2; k++) {
      plot.line(xs.map((x) => [x, 3.2 + 4 * g(x, mu[k][0])]), { color: PR.CLASS[k], width: 2, fill: alpha(PR.CLASS[k], 0.12) });
      plot.line(xs.map((x) => [3.2 + 4 * g(x, mu[k][1]), x]), { color: PR.CLASS[k], width: 2, fill: alpha(PR.CLASS[k], 0.12) });
    }
    plot.text(-2.9, 4.65, 'p(x₁|y)', { size: 11, color: C.gray });
    plot.text(1.75, 4.6, 'same for every ρ', { size: 11, color: C.gray });
    plot.text(3.3, -2.8, 'p(x₂|y)', { size: 11, color: C.gray });
    plot.arrow([0, 0], [-1.2, 1.2], { color: C.blue, width: 2, label: 'z' });   // normal of the boundary
    // ---- projection onto z: N(+1/√2, 1-ρ) for class 1, N(-1/√2, 1-ρ) for class 2; overlap = error area
    const sz = Math.sqrt(Math.max(1 - p, 1e-6)), m0 = 1 / Math.SQRT2, zs = linspace(-3.5, 3.5, 281);
    const d0 = zs.map((z) => g(z, m0, sz)), d1 = zs.map((z) => g(z, -m0, sz));
    const top = Math.max(0.5, ...d0) * 1.4;
    proj.setLimits([-3.5, 3.5], [0, top]);
    proj.clear().axes({ grid: false });
    const bw = 0.25;   // histogram of the projected samples, scaled to a density
    for (let k = 0; k < 2; k++) {
      const cnt = {};
      for (const [a, b, kk] of X) if (kk === k) { const key = Math.floor((b - a) / Math.SQRT2 / bw); cnt[key] = (cnt[key] || 0) + 1; }
      for (const [key, n] of Object.entries(cnt)) {
        const x0 = key * bw, hgt = n / 60 / bw;
        proj.line([[x0, 0], [x0, hgt], [x0 + bw, hgt], [x0 + bw, 0]], { color: alpha(PR.CLASS[k], 0.5), width: 1, fill: alpha(PR.CLASS[k], 0.15) });
      }
    }
    proj.line(zs.map((z, i) => [z, Math.min(d0[i], d1[i])]).concat([[3.5, 0], [-3.5, 0]]), { color: C.red, width: 0, fill: alpha(C.red, 0.35) });
    proj.line(zs.map((z, i) => [z, d0[i]]), { color: PR.CLASS[0], width: 2.5 });
    proj.line(zs.map((z, i) => [z, d1[i]]), { color: PR.CLASS[1], width: 2.5 });
    proj.line([[0, 0], [0, top]], { color: C.black, width: 1.5, dash: [4, 3] });
    proj.text(-3.4, top * 0.98, `ρ = ${fmt(p, 2)}: spread √(1 − ρ) = ${fmt(sz, 2)}`, { size: 11, color: C.gray, baseline: 'top' });
    // ---- errors: one feature vs. both
    const e1 = 100 * Phi(-0.5), D = Math.sqrt(2 / (1 - p)), e2 = 100 * Phi(-D / 2);
    bars.clear().axes({ xticks: [], yticks: [0, 10, 20, 30] });
    [['x₁ alone', e1, C.gray], ['x₂ alone', e1, C.gray], ['x₁ and x₂', e2, C.green]].forEach(([label, e, color], c) => {
      bars.line([[c + 0.2, 0], [c + 0.2, e], [c + 0.8, e], [c + 0.8, 0]], { color, width: 1, fill: alpha(color, 0.7) });
      bars.text(c + 0.5, e + 1, fmt(e, 3) + ' %', { align: 'center', baseline: 'bottom', size: 12 });
      bars.text(c + 0.5, -1, label, { align: 'center', baseline: 'top', size: 11, color: C.gray });
    });
    ui.readout.textContent = '';
  }
  draw();
}
