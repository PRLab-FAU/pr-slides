// Ridge regression (slides "Ridge Regression (cont.)", Geek Breaks "Adding λ to the diagonal (1/5)-(5/5)"):
// two thermometers x₂ ≈ x₁, truth θ = (1, 1); 40 data sets; θ_ridge = (XᵀX + λI)⁻¹Xᵀy.
export function mount(el, PR) {
  const { C, Plot, layout, slider, rng, la, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Adding λ to the diagonal: two features, one signal',
    caption: 'Left: estimates of 40 repeated data sets (m = 20, x₂ = x₁ + small noise, y = x₁ + x₂ + noise): orange squares least ' +
      'squares, blue dots ridge, green +: the truth (1, 1); gray dashed: θ₁ + θ₂ = 2. Ellipses: contour lines of the ridge objective ' +
      'of the first data set. Upper right: the shrinkage factors f_j = d_j² / (d_j² + λ) of the eigen-directions v₁ ≈ (1, 1), v₂ ≈ (1, −1) ' +
      '(below: d_j² of XᵀX, lifted by λ). Lower right: how much the 40 estimates scatter along (1, −1), least squares vs. ridge.',
  });
  const L = new Plot(ui.stage, { width: 360, height: 340, xlim: [-2.5, 4.5], ylim: [-2.5, 4.5], equal: true, xlabel: 'θ₁', ylabel: 'θ₂' });
  const col = column(ui.stage);
  const R = bars(col, { width: 300, height: 210, ylabel: 'shrinkage factor f_j', ymax: 1.25, format: (v) => fmt(v, 2) });
  const SP = bars(col, { width: 300, height: 145, ylabel: 'spread along (1, −1)' });
  // about four y ticks in the small chart
  const nice = ([a, b], n = 4) => { const raw = (b - a) / n, p = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 5, 10].map((q) => q * p).find((v) => v >= raw); const out = []; for (let t = Math.ceil(a / st) * st; t <= b + 1e-9; t += st) out.push(+t.toFixed(10)); return out; };
  const spax = SP.plot.axes.bind(SP.plot);
  SP.plot.axes = (o = {}) => spax({ ...o, yticks: nice(SP.plot.ylim) });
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
    R.update(f.map((v, j) => ({ label: `f${'₁₂'[j]} (v${'₁₂'[j]})`, value: v, color: j ? C.orange : C.base, sub: `d² = ${fmt(d2[j], 3)} → ${fmt(d2[j] + l, 3)}` })));
    SP.update([{ label: 'least squares', value: sdAlong(ls), color: C.orange }, { label: `ridge, λ = ${fmt(l)}`, value: sdAlong(rd), color: C.base, highlight: true }]);
    ui.readout.textContent = '';
  }
  make(); draw();
}
