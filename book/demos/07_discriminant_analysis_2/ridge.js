// Ridge regression (slides "Ridge Regression (cont.)", Geek Breaks "Adding λ to the diagonal (1/5)-(5/5)"):
// two thermometers x₂ ≈ x₁, truth θ = (1, 1); 40 data sets; θ_ridge = (XᵀX + λI)⁻¹Xᵀy.
export function mount(el, PR) {
  const { C, Plot, layout, slider, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Adding λ to the diagonal: two features, one signal',
    caption: 'Left: estimates of 40 repeated data sets (m = 20, x₂ = x₁ + small noise, y = x₁ + x₂ + noise): orange squares least ' +
      'squares, blue dots ridge, green +: the truth (1, 1); gray dashed: θ₁ + θ₂ = 2. Ellipses: contour lines of the ridge objective ' +
      'of the first data set. Right: the eigenvalues d_j² of XᵀX, lifted by λ, and the shrinkage factors f_j = d_j² / (d_j² + λ).',
  });
  const L = new Plot(ui.stage, { width: 360, height: 340, xlim: [-2.5, 4.5], ylim: [-2.5, 4.5], equal: true, xlabel: 'θ₁', ylabel: 'θ₂' });
  const R = new Plot(ui.stage, { width: 280, height: 340, xlim: [0, 3], ylim: [0, 1.1], ylabel: 'f_j' });
  const lam = slider(ui.controls, 'λ', { min: 0, max: 10, step: 0.05, value: 1 }, draw);
  const noise = slider(ui.controls, 'thermometer noise', { min: 0.02, max: 1, step: 0.01, value: 0.1 }, () => { make(); draw(); });
  let sets = [];
  function make() {
    const r = rng(3);
    sets = Array.from({ length: 40 }, () => {
      let X = Array.from({ length: 20 }, () => { const x1 = r.normal(); return [x1, x1 + noise.get() * r.normal()]; });
      let y = X.map(([a, b]) => a + b + 0.5 * r.normal());
      const mx = la.mean(X), my = y.reduce((s, v) => s + v, 0) / y.length;     // centre (intercept is not penalized)
      X = X.map((x) => la.sub(x, mx)); y = y.map((v) => v - my);
      return { XtX: la.matmul(la.T(X), X), Xty: la.matvec(la.T(X), y) };
    });
  }
  const solve = (s, l) => la.solve([[s.XtX[0][0] + l, s.XtX[0][1]], [s.XtX[1][0], s.XtX[1][1] + l]], s.Xty);
  function draw() {
    const l = lam.get();
    L.clear(); L.axes();
    L.line([[-3, 5], [5, -3]], { color: C.gray, width: 1.5, dash: [6, 4] });
    const s0 = sets[0], t0 = solve(s0, l);
    const obj = (a, b) => { const t = [a, b], A = s0.XtX; return 0.5 * (la.dot(t, la.matvec(A, t)) - 2 * la.dot(t, s0.Xty)) + 0.5 * l * la.dot(t, t); };
    const f0 = obj(t0[0], t0[1]);
    for (const c of [0.5, 2, 6, 15]) L.contour(obj, f0 + c, { color: alpha(C.blue, .45), width: 1, n: 80 });
    const ls = sets.map((s) => solve(s, 0)), rd = sets.map((s) => solve(s, l));
    ls.forEach((t) => L.point(t[0], t[1], { color: alpha(C.orange, .8), shape: 's', r: 3.5 }));
    rd.forEach((t) => L.point(t[0], t[1], { color: C.base, r: 3.5 }));
    L.point(1, 1, { color: C.green, shape: '+', r: 9 });
    // spread of the estimates along (1,-1)/√2
    const sdAlong = (T) => { const v = T.map((t) => (t[0] - t[1]) / Math.SQRT2), m = v.reduce((s, x) => s + x, 0) / v.length; return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length); };
    const { values: d2 } = la.eigSym(s0.XtX), f = d2.map((v) => v / (v + l));
    R.clear(); R.axes({ xticks: [], grid: false });
    f.forEach((v, j) => {
      const x0 = 0.4 + j * 1.3;
      R.line([[x0, 0], [x0 + 0.9, 0], [x0 + 0.9, v], [x0, v]], { fill: alpha(j ? C.orange : C.base, .6), color: j ? C.orange : C.base, width: 1 });
      R.text(x0 + 0.45, Math.min(v, 0.95) + 0.06, `f${j + 1} = ${fmt(v, 2)}`, { align: 'center' });
      R.text(x0 + 0.45, -0.0, `v${j + 1}`, { align: 'center', baseline: 'top' });
    });
    ui.readout.textContent = `data set 1: d₁² = ${fmt(d2[0])} → ${fmt(d2[0] + l)},  d₂² = ${fmt(d2[1])} → ${fmt(d2[1] + l)};  ` +
      `noise gain 1/(d_j²+λ): ${fmt(1 / (d2[0] + l))}, ${fmt(1 / (d2[1] + l))}   |   spread along (1,−1): LS ${fmt(sdAlong(ls))}, ridge ${fmt(sdAlong(rd))}`;
  }
  make(); draw();
}
