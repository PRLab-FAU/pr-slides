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
  // "F = c + a·x" with signs written out
  const lin = (lhs, c, a, v) => `${lhs} = ${fmt(c)} ${a < 0 ? '−' : '+'} ${fmt(Math.abs(a))}·${v}`;
  const lfact = (k) => { let s = 0; for (let i = 2; i <= k; i++) s += Math.log(i); return s; };
  const CASES = {
    pois: { name: 'Poisson counts (ham/spam)', p: [['λ₀ (ham)', 0.5, 15, 0.1, 3], ['λ₁ (spam)', 0.5, 15, 0.1, 8]], xr: [-0.7, 20.7], discrete: true,
      logp: (k, l) => k * Math.log(l) - l - lfact(k),
      F: (x, [l0, l1]) => (Math.log(l0) - Math.log(l1)) * x - (l0 - l1),     // c(k) = −log k! cancels
      short: ([l0, l1], lp) => lin('F(k)', l1 - l0 + lp, Math.log(l0 / l1), 'k') },
    expo: { name: 'Exponential (waiting times)', p: [['λ₀', 0.2, 5, 0.05, 1], ['λ₁', 0.2, 5, 0.05, 3]], xr: [0, 3],
      logp: (x, l) => (x < 0 ? -Infinity : Math.log(l) - l * x),
      F: (x, [l0, l1]) => Math.log(l0 / l1) + (l1 - l0) * x,
      short: ([l0, l1], lp) => lin('F(x)', Math.log(l0 / l1) + lp, l1 - l0, 'x') },
    gshared: { name: 'Gaussian, shared σ = 1', p: [['μ₀', -2, 3, 0.05, 0], ['μ₁', -2, 3, 0.05, 2]], xr: [-3, 3],
      logp: (x, m) => -0.5 * (x - m) ** 2 - 0.5 * Math.log(2 * Math.PI),
      F: (x, [m0, m1]) => (m0 - m1) * x - (m0 * m0 - m1 * m1) / 2,
      short: ([m0, m1], lp) => lin('F(x)', (m1 * m1 - m0 * m0) / 2 + lp, m0 - m1, 'x') },
    gdiff: { name: 'Gaussian, different σ (μ = 0)', p: [['σ₀', 0.3, 3, 0.05, 1], ['σ₁', 0.3, 3, 0.05, 2]], xr: [-3, 3],
      logp: (x, s) => -0.5 * (x / s) ** 2 - Math.log(s) - 0.5 * Math.log(2 * Math.PI),
      F: (x, [s0, s1]) => Math.log(s1 / s0) - x * x / (2 * s0 * s0) + x * x / (2 * s1 * s1),
      short: ([s0, s1], lp) => lin('F(x)', Math.log(s1 / s0) + lp, 1 / (2 * s1 * s1) - 1 / (2 * s0 * s0), 'x²') },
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
    L.setLimits(c.xr, [0, ymax * 1.3]);
    L.clear().field(region, 6).axes();
    if (c.discrete) pts.forEach((P, y) => P.forEach(([k, v]) => { const o = y ? 0.02 : -0.38; L.line([[k + o, 0], [k + o + 0.36, 0], [k + o + 0.36, v], [k + o, v]], { color: y ? C.orange : C.base, width: 0.5, fill: y ? C.orange : C.base }); }));
    else pts.forEach((P, y) => L.line(P, { color: y ? C.orange : C.base, width: 2.5 }));
    let fmin = Infinity, fmax = -Infinity;
    for (let x = x0; x <= x1; x += (x1 - x0) / 100) { fmin = Math.min(fmin, F(x)); fmax = Math.max(fmax, F(x)); }
    const flo = Math.max(-12, Math.min(fmin, -1)) - 0.5, fhi = Math.min(12, Math.max(fmax, 1)) + 0.5;
    R.setLimits(c.xr, [flo - 0.12 * (fhi - flo), fhi + 0.22 * (fhi - flo)]);
    R.clear().field(region, 6).axes();
    R.line([[x0, 0], [x1, 0]], { color: C.gray, width: 1 });
    R.fn(F, { color: C.black, width: 2.5 });
    for (const r of roots) for (const P of [L, R]) P.hyperplane([1, 0], -r, { color: C.black, width: 1.5, dash: [4, 3] });
    // tags: the formula in the top left corner of the F plot, each zero at the bottom of its dashed line
    const [ry0, ry1] = R.ylim;
    R.tag(x0 + 0.01 * (x1 - x0), ry1, c.short(par, lp), { baseline: 'top' });
    if (key === 'gdiff') R.tag(x1 - 0.01 * (x1 - x0), ry1 - 0.09 * (ry1 - ry0), 'quadratic: unequal dispersion', { baseline: 'top', align: 'right', color: C.gray, size: 10 });
    roots.forEach((r, i) => R.tag(r + (i === 0 && roots.length > 1 ? -0.01 : 0.01) * (x1 - x0), ry0 + 0.02 * (ry1 - ry0),
      `${c.discrete ? 'k' : 'x'} = ${fmt(r)}`, { baseline: 'bottom', align: i === 0 && roots.length > 1 ? 'right' : 'left' }));
    if (c.discrete && roots.length === 1) {
      const kc = Math.floor(roots[0]), [lo, hi] = F(0) > 0 ? ['ham', 'spam'] : ['spam', 'ham'];
      const [ly0, ly1] = L.ylim;
      L.tag(x1 - 0.01 * (x1 - x0), ly1 - 0.02 * (ly1 - ly0), `k ≤ ${kc}: ${lo},  k ≥ ${kc + 1}: ${hi}`, { baseline: 'top', align: 'right' });
    }
    ui.readout.textContent = roots.length ? '' : 'no zero in view: one class wins everywhere';
  }
  draw();
}
