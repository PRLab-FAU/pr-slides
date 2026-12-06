// Equal dispersion -> linear F (slides "Decision Boundary (cont.)" lemma and proof, "Equal Dispersion: Two Poisson
// Classes": F(k) = 5 − 0.981k, zero at k = 5.1) and the Geek Breaks "Choosing F(x)": shared σ -> one cut at x = 1,
// σ₀ = 1, σ₁ = 2 -> F = log 2 − 3x²/8, cuts at ±1.36; exponential classes λ = 1, 3 -> F = log(1/3) + 2x, cut at 0.55.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Same family, same dispersion: F(x) is linear',
    caption: 'Left: the class-conditionals p(x|y=0) (blue) and p(x|y=1) (orange), as bars for counts. Right: F(x) = ' +
      'log(p(y=0|x)/p(y=1|x)); its zeros (dashed) are the thresholds. Shaded: decision for class 0 (blue) or class 1 (orange).',
  });
  const L = new Plot(ui.stage, { width: 360, height: 260, xlim: [0, 1], ylim: [0, 1], xlabel: 'x' });
  const R = new Plot(ui.stage, { width: 320, height: 260, xlim: [0, 1], ylim: [-6, 6], xlabel: 'x', ylabel: 'F(x)' });
  const lfact = (k) => { let s = 0; for (let i = 2; i <= k; i++) s += Math.log(i); return s; };
  const CASES = {
    pois: { name: 'Poisson counts (ham/spam)', p: [['λ₀ (ham)', 0.5, 15, 0.1, 3], ['λ₁ (spam)', 0.5, 15, 0.1, 8]], xr: [-0.7, 20.7], discrete: true,
      logp: (k, l) => k * Math.log(l) - l - lfact(k),
      F: (x, [l0, l1]) => (Math.log(l0) - Math.log(l1)) * x - (l0 - l1),     // c(k) = −log k! cancels
      formula: ([l0, l1]) => `F(k) = (log ${fmt(l0)} − log ${fmt(l1)})·k − (${fmt(l0)} − ${fmt(l1)}) = ${fmt(Math.log(l0 / l1))}·k + ${fmt(l1 - l0)}` },
    expo: { name: 'Exponential (waiting times)', p: [['λ₀', 0.2, 5, 0.05, 1], ['λ₁', 0.2, 5, 0.05, 3]], xr: [0, 3],
      logp: (x, l) => (x < 0 ? -Infinity : Math.log(l) - l * x),
      F: (x, [l0, l1]) => Math.log(l0 / l1) + (l1 - l0) * x,
      formula: ([l0, l1]) => `F(x) = log(${fmt(l0)}/${fmt(l1)}) + (${fmt(l1)} − ${fmt(l0)})·x` },
    gshared: { name: 'Gaussian, shared σ = 1', p: [['μ₀', -2, 3, 0.05, 0], ['μ₁', -2, 3, 0.05, 2]], xr: [-3, 3],
      logp: (x, m) => -0.5 * (x - m) ** 2 - 0.5 * Math.log(2 * Math.PI),
      F: (x, [m0, m1]) => (m0 - m1) * x - (m0 * m0 - m1 * m1) / 2,
      formula: ([m0, m1]) => `F(x) = (μ₀ − μ₁)x − (μ₀² − μ₁²)/2 = ${fmt(m0 - m1)}·x + ${fmt((m1 * m1 - m0 * m0) / 2)}` },
    gdiff: { name: 'Gaussian, different σ (μ = 0)', p: [['σ₀', 0.3, 3, 0.05, 1], ['σ₁', 0.3, 3, 0.05, 2]], xr: [-3, 3],
      logp: (x, s) => -0.5 * (x / s) ** 2 - Math.log(s) - 0.5 * Math.log(2 * Math.PI),
      F: (x, [s0, s1]) => Math.log(s1 / s0) - x * x / (2 * s0 * s0) + x * x / (2 * s1 * s1),
      formula: ([s0, s1]) => `F(x) = log(σ₁/σ₀) − x²/(2σ₀²) + x²/(2σ₁²) = ${fmt(Math.log(s1 / s0))} + ${fmt(1 / (2 * s1 * s1) - 1 / (2 * s0 * s0))}·x²  (unequal dispersion: quadratic)` },
  };
  let key = 'pois';   // current case (kept here: the select element only reports changes)
  select(ui.controls, 'classes', Object.entries(CASES).map(([k, c]) => [k, c.name]), key, (v) => { key = v; draw(); });
  const sl = {};
  for (const [k, c] of Object.entries(CASES)) sl[k] = c.p.map(([lab, a, b, st, v]) => slider(ui.controls, lab, { min: a, max: b, step: st, value: v }, draw));
  const prior = slider(ui.controls, 'prior p(y=0)', { min: 0.02, max: 0.98, step: 0.01, value: 0.5 }, draw);
  function draw() {
    const c = CASES[key], par = sl[key].map((s) => s.get()), lp = Math.log(prior.get() / (1 - prior.get()));
    for (const k in sl) sl[k].forEach((s) => { s.el.style.display = k === key ? '' : 'none'; });
    const F = (x) => lp + c.F(x, par);
    // zeros of F on the x range (sign changes, refined by bisection)
    const roots = [], [x0, x1] = c.xr, n = 600;
    for (let i = 0; i < n; i++) {
      let a = x0 + (x1 - x0) * i / n, b = a + (x1 - x0) / n;
      if ((F(a) > 0) !== (F(b) > 0)) { for (let t = 0; t < 40; t++) { const m = (a + b) / 2; if ((F(a) > 0) === (F(m) > 0)) a = m; else b = m; } roots.push((a + b) / 2); }
    }
    const region = (x) => alpha(F(x) > 0 ? C.base : C.orange, 0.12);
    let ymax = 0; const pts = [[], []];
    if (c.discrete) for (let k = 0; k <= 20; k++) for (let y = 0; y < 2; y++) { const v = Math.exp(c.logp(k, par[y])); pts[y].push([k, v]); ymax = Math.max(ymax, v); }
    else for (let x = x0; x <= x1 + 1e-9; x += (x1 - x0) / 300) for (let y = 0; y < 2; y++) { const v = Math.exp(c.logp(x, par[y])); pts[y].push([x, v]); ymax = Math.max(ymax, v); }
    L.setLimits(c.xr, [0, ymax * 1.12]);
    L.clear().field(region, 6).axes();
    if (c.discrete) pts.forEach((P, y) => P.forEach(([k, v]) => { const o = y ? 0.02 : -0.38; L.line([[k + o, 0], [k + o + 0.36, 0], [k + o + 0.36, v], [k + o, v]], { color: y ? C.orange : C.base, width: 0.5, fill: y ? C.orange : C.base }); }));
    else pts.forEach((P, y) => L.line(P, { color: y ? C.orange : C.base, width: 2.5 }));
    let fmin = Infinity, fmax = -Infinity;
    for (let x = x0; x <= x1; x += (x1 - x0) / 100) { fmin = Math.min(fmin, F(x)); fmax = Math.max(fmax, F(x)); }
    R.setLimits(c.xr, [Math.max(-12, Math.min(fmin, -1)) - 0.5, Math.min(12, Math.max(fmax, 1)) + 0.5]);
    R.clear().field(region, 6).axes({ origin: true });
    R.fn(F, { color: C.black, width: 2.5 });
    for (const r of roots) for (const P of [L, R]) P.hyperplane([1, 0], -r, { color: C.black, width: 1.5, dash: [4, 3] });
    let dec = '';
    if (c.discrete && roots.length === 1) dec = F(0) > 0 ? `  ⇒  k ≤ ${Math.floor(roots[0])}: ham, k ≥ ${Math.floor(roots[0]) + 1}: spam` : `  ⇒  k ≤ ${Math.floor(roots[0])}: class 1`;
    ui.readout.textContent = `${c.formula(par)}${Math.abs(lp) > 1e-9 ? ` + ${fmt(lp)} (priors)` : ''};  zero${roots.length === 1 ? '' : 's'} at ` +
      (roots.length ? roots.map((r) => fmt(r)).join(' and ') : 'none in view') + dec;
  }
  draw();
}
