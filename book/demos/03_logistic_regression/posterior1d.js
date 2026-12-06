// Decision boundary F(x) = 0 for two 1-D Gaussians (slides "Decision Boundary (cont.)": two Gaussians and their
// posteriors, and the 1-D example with unequal variances: μ₀ = 0, σ₀ = 0.6, μ₁ = 1, σ₁ = 1.6, zeros at -1.17 and 0.84).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha, gaussPdf, sigmoid, column } = PR;
  const ui = layout(el, {
    title: 'Two 1-D Gaussian classes: from class-conditionals to posteriors',
    caption: 'Top: p(y=0)·p(x|y=0) (blue) and p(y=1)·p(x|y=1) (orange). Bottom: posterior p(y=0|x) = g(F(x)) (blue) and ' +
      'p(y=1|x) (orange, dashed). Shaded: decision for class 0 (blue) or class 1 (orange); dashed lines: the zeros of F. ' +
      'Right: F(x) itself, a parabola for σ₀ ≠ σ₁ and a line for σ₀ = σ₁; its zeros are the thresholds.',
  });
  const opts = { width: 440, height: 190, xlim: [-4, 5], xlabel: 'x' };
  const left = column(ui.stage);
  const top = new Plot(left, { ...opts, ylim: [0, 1], ylabel: 'p(y)p(x|y)' });
  const bot = new Plot(left, { ...opts, ylim: [-0.05, 1.08], ylabel: 'p(y|x)' });
  const Fp = new Plot(column(ui.stage), { width: 300, height: 300, xlim: [-4, 5], ylim: [-5, 5], xlabel: 'x', ylabel: 'F(x)' });
  const PRESETS = {
    unequal: [0, 0.6, 1, 1.6, 0.5], narrow: [-2, 0.25, 1, 0.25, 0.5], shared: [0, 1, 2, 1, 0.5], wide: [0, 1, 0, 2, 0.5],
  };
  const pre = select(ui.controls, 'example', [['unequal', 'unequal variances (slide)'], ['narrow', 'σ₀ = σ₁ = 0.25 (slide figure)'],
    ['shared', 'shared σ = 1'], ['wide', 'same mean, σ₁ = 2σ₀']], 'unequal', (v) => { PRESETS[v].forEach((x, i) => S[i].set(x)); draw(); });
  const S = [
    slider(ui.controls, 'μ₀', { min: -3, max: 4, step: 0.05, value: 0 }, draw),
    slider(ui.controls, 'σ₀', { min: 0.2, max: 2.5, step: 0.05, value: 0.6 }, draw),
    slider(ui.controls, 'μ₁', { min: -3, max: 4, step: 0.05, value: 1 }, draw),
    slider(ui.controls, 'σ₁', { min: 0.2, max: 2.5, step: 0.05, value: 1.6 }, draw),
    slider(ui.controls, 'prior p(y=0)', { min: 0.02, max: 0.98, step: 0.01, value: 0.5 }, draw),
  ];
  void pre;
  function draw() {
    const [m0, s0, m1, s1, p0] = S.map((s) => s.get()), p1 = 1 - p0;
    // F(x) = a x² + b x + c  with A = ½(1/σ₁² − 1/σ₀²), α = μ₀/σ₀² − μ₁/σ₁², α₀ = log(p₀/p₁) + log(σ₁/σ₀) + ½(μ₁²/σ₁² − μ₀²/σ₀²)
    const a = 0.5 * (1 / (s1 * s1) - 1 / (s0 * s0)), b = m0 / (s0 * s0) - m1 / (s1 * s1);
    const c = Math.log(p0 / p1) + Math.log(s1 / s0) + 0.5 * (m1 * m1 / (s1 * s1) - m0 * m0 / (s0 * s0));
    const F = (x) => a * x * x + b * x + c;
    let roots = [];
    if (Math.abs(a) < 1e-12) { if (Math.abs(b) > 1e-12) roots = [-c / b]; }
    else { const D = b * b - 4 * a * c; if (D >= 0) roots = [(-b - Math.sqrt(D)) / (2 * a), (-b + Math.sqrt(D)) / (2 * a)].sort((u, v) => u - v); }
    const f0 = (x) => p0 * gaussPdf(x, m0, s0), f1 = (x) => p1 * gaussPdf(x, m1, s1);
    let ymax = 0; for (let x = -4; x <= 5; x += 0.01) ymax = Math.max(ymax, f0(x), f1(x));
    top.setLimits([-4, 5], [0, ymax * 1.1]);
    const region = (x) => alpha(F(x) > 0 ? C.base : C.orange, 0.12);
    top.clear().field(region, 6).axes();
    top.fn(f0, { color: C.base, width: 2.5 }, 400); top.fn(f1, { color: C.orange, width: 2.5 }, 400);
    bot.clear().field(region, 6).axes();
    bot.hyperplane([0, 1], -0.5, { color: C.gray, width: 1, dash: [4, 4] });
    bot.fn((x) => sigmoid(F(x)), { color: C.base, width: 2.5 }, 400);
    bot.fn((x) => sigmoid(-F(x)), { color: C.orange, width: 2, dash: [6, 4] }, 400);
    for (const r of roots) for (const P of [top, bot]) P.hyperplane([1, 0], -r, { color: C.black, width: 1.5, dash: [3, 3] });
    // right: F(x) with its zeros; the y range follows F on the view, with headroom for the formula
    let lo = Infinity, hi = -Infinity;
    for (let x = -4; x <= 5; x += 0.05) { lo = Math.min(lo, F(x)); hi = Math.max(hi, F(x)); }
    lo = Math.max(lo, -20); hi = Math.min(hi, 20);
    const span = Math.max(hi - lo, 2);
    Fp.setLimits([-4, 5], [Math.min(lo, -1) - 0.08 * span, Math.max(hi, 1) + 0.3 * span]);
    Fp.clear().field(region, 6).axes();
    Fp.line([[-4, 0], [5, 0]], { color: C.gray, width: 1 });
    Fp.fn((x) => { const v = F(x); return v < Fp.ylim[0] || v > Fp.ylim[1] ? NaN : v; }, { color: C.black, width: 2.5 });
    const sg = (v) => (v < 0 ? ' − ' : ' + ') + fmt(Math.abs(v));
    Fp.tag(-3.9, Fp.ylim[1] - 0.02 * (Fp.ylim[1] - Fp.ylim[0]),
      Math.abs(a) < 1e-12 ? `F = ${fmt(b)}·x${sg(c)}` : `F = ${fmt(a)}·x²${sg(b)}·x${sg(c)}`, { baseline: 'top' });
    roots.forEach((r, i) => {
      if (r < -4 || r > 5) return;
      Fp.point(r, 0, { color: C.black, r: 4 });
      for (const P of [Fp, bot]) P.tag(r + (i === 0 && roots.length > 1 ? -0.15 : 0.15), P === Fp ? Fp.ylim[0] + 0.01 * (Fp.ylim[1] - Fp.ylim[0]) : 0.2, `x = ${fmt(r)}`,
        { align: i === 0 && roots.length > 1 ? 'right' : 'left', baseline: P === Fp ? 'bottom' : 'top' });
    });
    ui.readout.textContent = roots.length ? (Math.abs(a) < 1e-12 ? 'σ₀ = σ₁: F is linear, one threshold' : 'σ₀ ≠ σ₁: F is quadratic, up to two thresholds')
      : 'F(x) = 0 nowhere: one class wins everywhere';
  }
  draw();
}
