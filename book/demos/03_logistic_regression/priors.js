// How priors move the boundary (slide "Decision Boundary (cont.)" with F = F₌ + log(p(y=0)/p(y=1))): the boundary is the
// level set F₌(x) = −log(p(y=0)/p(y=1)). Shared Σ: the line shifts in parallel; different Σ: another contour (circle
// radii 0.52, 1.22, 1.65 for p(y=0) = 0.2, 0.5, 0.8 in the concentric slide example).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Priors only add a constant to F(x)',
    caption: 'Circles: 1σ of class 0 (blue) and class 1 (orange). Gray reference boundaries for p(y=0) = 0.2 (dotted), ' +
      '0.5 (solid) and 0.8 (dashed); black: the boundary for the prior of the slider. Shaded orange: decision for class 1. ' +
      'Right: where the boundary crosses the x₁ axis, as a function of the prior (dashed: the current prior).',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 380, xlim: [-2.6, 2.6], ylim: [-2.4, 2.4], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const CASES = {
    shared: { mu: [[-1, 0], [1, 0]], s: [1, 1], text: 'shared Σ = I: F is linear' },
    concentric: { mu: [[0, 0], [0, 0]], s: [0.6, 1.4], text: 'concentric, σ₀ = 0.6, σ₁ = 1.4: F is quadratic' },
    offset: { mu: [[-0.6, 0], [0.8, 0]], s: [0.6, 1.2], text: 'σ₀ = 0.6, σ₁ = 1.2, different means' },
  };
  const cross = trace(column(ui.stage), { width: 300, height: 300, xlabel: 'p(y=0)', ylabel: 'boundary on the x₁ axis' });
  let key = 'shared';   // current case
  select(ui.controls, 'classes', [['shared', 'shared Σ (linear F)'], ['concentric', 'concentric, different Σ (slide)'],
    ['offset', 'different Σ and means']], key, (v) => { key = v; draw(); });
  const prior = slider(ui.controls, 'prior p(y=0)', { min: 0.02, max: 0.98, step: 0.01, value: 0.5 }, draw);
  // F₌(x): log of the ratio of the class conditionals (equal priors)
  const logN = (x, y, m, s) => -Math.log(2 * Math.PI * s * s) - ((x - m[0]) ** 2 + (y - m[1]) ** 2) / (2 * s * s);
  const FeqOf = (c) => (x, y) => logN(x, y, c.mu[0], c.s[0]) - logN(x, y, c.mu[1], c.s[1]);
  // zeros of F₌(x₁, 0) + off on the visible x₁ range (sign changes, refined by bisection)
  const zeros = (f, off) => {
    const out = [], n = 260, a0 = -2.6, a1 = 2.6;
    for (let i = 0; i < n; i++) {
      let a = a0 + (a1 - a0) * i / n, b = a + (a1 - a0) / n;
      if ((f(a, 0) + off > 0) !== (f(b, 0) + off > 0)) { for (let t = 0; t < 30; t++) { const m = (a + b) / 2; if ((f(a, 0) + off > 0) === (f(m, 0) + off > 0)) a = m; else b = m; } out.push((a + b) / 2); }
    }
    return out;
  };
  // per case, precomputed: the left and right crossing of the boundary with the x₁ axis for p(y=0) = 0.02 ... 0.98
  const CURVES = {};
  for (const [k, c] of Object.entries(CASES)) {
    const f = FeqOf(c), L = [], R = [];
    for (let q = 0.02; q <= 0.9801; q += 0.01) {
      const z = zeros(f, Math.log(q / (1 - q)));
      if (z.length) { L.push([q, z[0]]); if (z.length > 1) R.push([q, z[z.length - 1]]); }
    }
    CURVES[k] = [L, R];
  }
  function draw() {
    const c = CASES[key], p0 = prior.get();
    const S = c.s.map((s) => [[s * s, 0], [0, s * s]]);
    const Feq = FeqOf(c);
    const off = Math.log(p0 / (1 - p0));
    plot.clear();
    plot.field((x, y) => (Feq(x, y) + off < 0 ? alpha(C.orange, 0.18) : null), 5);
    plot.axes({ origin: true });
    plot.ellipse(c.mu[0], S[0], 1, { color: C.base, width: 2 }); plot.ellipse(c.mu[1], S[1], 1, { color: C.orange, width: 2 });
    [[0.2, [2, 3]], [0.5, null], [0.8, [8, 4]]].forEach(([q, dash]) => plot.contour(Feq, -Math.log(q / (1 - q)), { color: C.gray, width: 1.5, dash }));
    plot.contour(Feq, -off, { color: C.black, width: 3 });
    plot.point(c.mu[0][0], c.mu[0][1], { color: C.base }); plot.point(c.mu[1][0], c.mu[1][1], { color: C.orange, shape: 's' });
    // right: the crossings with the x₁ axis over the prior, the current ones marked and labelled
    const [L, R] = CURVES[key];
    cross.update([{ points: L, color: C.black }, ...(R.length ? [{ points: R, color: C.black }] : [])], { mark: p0, xlim: [0, 1], ylim: [-2.6, 2.9] });
    const z = zeros(Feq, off);
    let label;
    if (key === 'shared') label = `line at x₁ = ${fmt(off / 2)}`;
    else if (key === 'concentric') {
      const [a, b] = c.s, r2 = (2 * Math.log(b / a) + off) / (1 / (a * a) - 1 / (b * b)) * 2;
      label = r2 > 0 ? `circle, radius ${fmt(Math.sqrt(r2))}` : 'no boundary: class 1 everywhere';
    } else label = z.length ? `x₁ = ${z.map((v) => fmt(v)).join(' and ')}` : 'no boundary in view';
    z.forEach((v) => cross.plot.point(p0, v, { color: C.black, r: 4 }));
    cross.plot.tag(p0 > 0.5 ? 0.02 : 0.98, 2.85, label, { align: p0 > 0.5 ? 'left' : 'right', baseline: 'top' });
    ui.readout.textContent = `${c.text};  boundary: F₌(x) = ${fmt(-off)}`;
  }
  draw();
}
