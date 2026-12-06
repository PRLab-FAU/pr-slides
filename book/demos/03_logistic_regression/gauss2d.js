// Posterior of two 2-D Gaussian classes (slides "Decision Boundary (cont.)" with A, α, α₀, "Which Conic? Read It off A",
// "Shared Covariance, Tilted Boundary"): F(x) = xᵀAx + αᵀx + α₀ with A = ½(Σ₁⁻¹ − Σ₀⁻¹), α = Σ₀⁻¹μ₀ − Σ₁⁻¹μ₁.
// Equal covariances -> A = 0, linear boundary; different covariances -> conic (ellipse, parabola, hyperbola).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, fmt, alpha, la, sigmoid, column } = PR;
  const ui = layout(el, {
    title: 'Two Gaussian classes: quadratic or linear decision boundary',
    caption: 'Blue: class 0, orange: class 1, each with its mean (drag it) and 1σ ellipse. Shading: the decided class, ' +
      'darker where the posterior is more confident. Black: the boundary F(x) = 0. Blue arrow (shared Σ only): α, the normal of the line. ' +
      'Right: the two eigenvalues of A -- their signs decide the type of the conic.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 380, xlim: [-3, 3], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const E = new Plot(column(ui.stage), { width: 300, height: 260, xlim: [0, 2], ylim: [-2, 2], ylabel: 'eigenvalues of A' });
  let mu = [[-1, 0], [1, 0]];
  const PRESETS = {   // [mu0, mu1, [σ1, σ2, ρ] class 0, [σ1, σ2, ρ] class 1, shared]
    line: [[-1, 0], [1, 0], [1, 1, 0], [1, 1, 0], false],
    circle: [[0, 0], [1, 0], [0.6, 0.6, 0], [1.6, 1.6, 0], false],
    parabola: [[-1, 0], [1, 0], [1, 1, 0], [1, 2, 0], false],
    hyperbola: [[0, 1], [0, -1], [2, 0.5, 0], [0.5, 2, 0], false],
    tilted: [[-1, 0], [1, 0], [1, 1, 0.8], [1, 1, 0.8], true],
    curved: [[-0.8, 0.3], [0.8, -0.2], [0.5, 0.9, 0.3], [1.3, 0.6, -0.5], false],
  };
  select(ui.controls, 'example', [['curved', 'different Σ (general)'], ['line', 'line: Σ₀ = Σ₁ = I'], ['circle', 'circle: 0.36 I vs 2.56 I'],
    ['parabola', 'parabola: I vs diag(1, 4)'], ['hyperbola', 'hyperbola: diag(4, ¼) vs diag(¼, 4)'], ['tilted', 'shared Σ, ρ = 0.8 (tilted line)']],
  'curved', (v) => load(v));
  const mk = (k, lab, o) => slider(ui.controls, `${lab} class ${k}`, o, draw);
  const S0 = [mk(0, 'σ₁', { min: 0.2, max: 2.5, step: 0.05, value: 1 }), mk(0, 'σ₂', { min: 0.2, max: 2.5, step: 0.05, value: 1 }), mk(0, 'ρ', { min: -0.9, max: 0.9, step: 0.05, value: 0 })];
  const S1 = [mk(1, 'σ₁', { min: 0.2, max: 2.5, step: 0.05, value: 1 }), mk(1, 'σ₂', { min: 0.2, max: 2.5, step: 0.05, value: 1 }), mk(1, 'ρ', { min: -0.9, max: 0.9, step: 0.05, value: 0 })];
  const shared = checkbox(ui.controls, 'shared Σ (class 1 uses Σ₀)', false, draw);
  const prior = slider(ui.controls, 'prior p(y=0)', { min: 0.02, max: 0.98, step: 0.01, value: 0.5 }, draw);
  mu.forEach((_, k) => plot.draggable(() => mu[k], (x, y) => { mu[k] = [x, y]; draw(); }));
  function load(v) {
    const p = PRESETS[v]; mu = [[...p[0]], [...p[1]]];
    S0.forEach((s, i) => s.set(p[2][i])); S1.forEach((s, i) => s.set(p[3][i])); shared.set(p[4]); prior.set(0.5); draw();
  }
  const cov = (S) => { const [a, b, r] = S.map((s) => s.get()); return [[a * a, r * a * b], [r * a * b, b * b]]; };
  function draw() {
    const Sg0 = cov(S0), Sg1 = shared.get() ? Sg0 : cov(S1), p0 = prior.get();
    const I0 = la.inv(Sg0), I1 = la.inv(Sg1);
    const A = [[0.5 * (I1[0][0] - I0[0][0]), 0.5 * (I1[0][1] - I0[0][1])], [0.5 * (I1[1][0] - I0[1][0]), 0.5 * (I1[1][1] - I0[1][1])]];
    const al = la.sub(la.matvec(I0, mu[0]), la.matvec(I1, mu[1]));
    const a0 = Math.log(p0 / (1 - p0)) + 0.5 * (Math.log(la.det2(Sg1) / la.det2(Sg0)) + la.dot(mu[1], la.matvec(I1, mu[1])) - la.dot(mu[0], la.matvec(I0, mu[0])));
    const F = (x, y) => A[0][0] * x * x + 2 * A[0][1] * x * y + A[1][1] * y * y + al[0] * x + al[1] * y + a0;
    plot.clear();
    plot.field((x, y) => { const f = F(x, y), p = sigmoid(f); return alpha(f > 0 ? C.base : C.orange, 0.05 + 0.25 * Math.abs(2 * p - 1)); }, 5);
    plot.axes({ origin: true });
    plot.contour(F, 0, { color: C.black, width: 2.5 });
    plot.ellipse(mu[0], Sg0, 1, { color: C.base, width: 2 }); plot.ellipse(mu[1], Sg1, 1, { color: C.orange, width: 2 });
    plot.point(mu[0][0], mu[0][1], { color: C.base, label: 'μ₀' }); plot.point(mu[1][0], mu[1][1], { color: C.orange, shape: 's', label: 'μ₁' });
    // eigenvalues of the symmetric 2x2 matrix A decide the type of the conic
    const tr = A[0][0] + A[1][1], det = la.det2(A), disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
    const ev = [tr / 2 + disc, tr / 2 - disc], tol = 1e-9 * Math.max(1, Math.abs(I0[0][0]) + Math.abs(I0[1][1]));
    const z = ev.map((e) => Math.abs(e) < tol);
    let type, name;
    if (z[0] && z[1]) { type = 'A = 0: F is affine'; name = 'straight line'; }
    else if (z[0] || z[1]) { type = 'A singular'; name = 'parabola'; }
    else if (ev[0] * ev[1] > 0) { type = 'A definite'; name = 'ellipse (circle)'; }
    else { type = 'A indefinite'; name = 'hyperbola: two branches'; }
    if (z[0] && z[1]) {
      const m = [(mu[0][0] + mu[1][0]) / 2, (mu[0][1] + mu[1][1]) / 2], n = Math.hypot(...al) || 1;
      plot.arrow(m, [m[0] + al[0] / n, m[1] + al[1] / n], { color: C.blue });
      plot.tag(m[0] + al[0] / n + 0.1, m[1] + al[1] / n, `α = (${fmt(al[0])}, ${fmt(al[1])})`, { color: C.blue });
    }
    // right: signed bars of the two eigenvalues of A, the conic type above them
    const M = Math.max(0.5, Math.abs(ev[0]), Math.abs(ev[1])) * 1.45;
    E.setLimits([0, 2], [-M, M]);
    E.clear().axes({ xticks: [] });
    E.line([[0, 0], [2, 0]], { color: C.black, width: 1 });
    ev.forEach((e, i) => {
      const v = z[i] ? 0 : e, col = v > 0 ? C.base : v < 0 ? C.orange : C.gray;
      if (v) E.line([[i + 0.25, 0], [i + 0.75, 0], [i + 0.75, v], [i + 0.25, v]], { color: col, width: 1, fill: alpha(col, 0.75) });
      E.text(i + 0.5, v >= 0 ? v + 0.03 * M : v - 0.03 * M, `λ${i ? '₂' : '₁'} = ${fmt(v)}`, { align: 'center', baseline: v >= 0 ? 'bottom' : 'top', size: 12 });
    });
    E.tag(1, M * 0.97, `${type} → ${name}`, { align: 'center', baseline: 'top', size: 11 });
    ui.readout.textContent = `α = (${fmt(al[0])}, ${fmt(al[1])}),  α₀ = ${fmt(a0)}`;
  }
  load('curved');
}
