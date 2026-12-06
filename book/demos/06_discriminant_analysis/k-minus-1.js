// K classes need only K - 1 dimensions (slides "Linear Discriminant Analysis (cont.)": K classes, centroids span a
// (K-1)-dimensional subspace; Geek Break "Lift, then compress (2/2)": Pythagoras). Sphered space R^3 with the three
// centroids of the slide: mu'_1 = (0.4, 0.3, 1.0), mu'_2 = (2.8, 0.5, 1.6), mu'_3 = (1.2, 2.6, 1.3).
export function mount(el, PR) {
  const { C, Plot, layout, slider, la, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Three centroids in ℝ³ span a plane -- only the projection onto it decides',
    caption: 'Left: the plane through the three transformed class means (coordinates in that plane), shaded by the ' +
      'nearest mean; drag the projection of x′ (red). Right: side view, the plane seen edge-on; the slider moves x′ ' +
      'perpendicular to the plane. Bottom right: the squared distances ‖x′ − μ′ⱼ‖² in ℝ³ = distance in the plane ' +
      '(class colour) + h² (gray), the same h² for every class. The decision never changes with the height h.',
  });
  const P = new Plot(ui.stage, { width: 400, height: 380, xlim: [-2.5, 2.5], ylim: [-2.3, 2.3], equal: true, xlabel: 'e₁', ylabel: 'e₂' });
  const col = column(ui.stage);
  const S = new Plot(col, { width: 300, height: 180, xlim: [-3.4, 3.4], ylim: [-3.2, 3.2], xlabel: 'e₁', ylabel: 'h (normal)' });
  const db = bars(col, { width: 300, height: 190, ylabel: '‖x′ − μ′ⱼ‖² in ℝ³' });
  const h = slider(ui.controls, 'height h above the plane', { min: -3, max: 3, step: 0.05, value: 1.2 }, draw);
  const MU = [[0.4, 0.3, 1.0], [2.8, 0.5, 1.6], [1.2, 2.6, 1.3]];
  const c = [0, 1, 2].map((i) => (MU[0][i] + MU[1][i] + MU[2][i]) / 3);
  const unit = (v) => la.scale(v, 1 / la.norm(v));
  const e1 = unit(la.sub(MU[1], MU[0]));
  const w = la.sub(MU[2], MU[0]), e2 = unit(la.sub(w, la.scale(e1, la.dot(w, e1))));
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const pl = MU.map((m) => [la.dot(la.sub(m, c), e1), la.dot(la.sub(m, c), e2)]);   // centroids in plane coordinates
  let uv = [0.2, 0.5];
  P.draggable(() => uv, (a, b) => { uv = [a, b]; draw(); });
  S.draggable(() => [uv[0], h.get()], (a, b) => { uv = [a, uv[1]]; h.set(Math.round(b * 20) / 20); draw(); });
  const near = (a, b) => { let k = 0, best = Infinity; pl.forEach((q, j) => { const d = (a - q[0]) ** 2 + (b - q[1]) ** 2; if (d < best) { best = d; k = j; } }); return k; };
  const MK = (k) => ({ color: PR.CLASS[k], shape: k === 1 ? 's' : 'o' });
  function draw() {
    const H = h.get();
    const x3 = [0, 1, 2].map((i) => c[i] + uv[0] * e1[i] + uv[1] * e2[i] + H * n[i]);   // x' in R^3
    P.clear();
    P.field((a, b) => alpha(PR.CLASS[near(a, b)], 0.16), 5);
    P.axes({ grid: false });
    pl.forEach((q, k) => P.point(q[0], q[1], { ...MK(k), r: 6, label: `μ′${'₁₂₃'[k]}` }));
    P.point(uv[0], uv[1], { color: C.red, r: 5, label: 'projection of x′' });
    S.clear(); S.axes({ grid: false });
    S.line([[-2.5, 0], [2.5, 0]], { color: C.gray, width: 3 });
    pl.forEach((q, k) => S.point(q[0], 0, { ...MK(k), r: 5 }));
    S.line([[uv[0], H], [uv[0], 0]], { color: C.red, width: 1.5, dash: [4, 3] });
    S.point(uv[0], 0, { color: C.red, r: 4 });
    S.point(uv[0], H, { color: C.black, r: 5, label: 'x′' });
    const d3 = MU.map((m) => la.dot(la.sub(x3, m), la.sub(x3, m)));
    const d2 = pl.map((q) => (uv[0] - q[0]) ** 2 + (uv[1] - q[1]) ** 2);
    const win = d3.indexOf(Math.min(...d3));
    db.plot.ylabel = `‖x′ − μ′ⱼ‖² in ℝ³  (gray: h² = ${fmt(H * H)})`;
    db.update(d2.map((v, k) => ({ label: `μ′${'₁₂₃'[k]}`, parts: [[v, PR.CLASS[k]], [H * H, C.lightgray]], highlight: k === win, sub: k === win ? 'nearest' : '' })));
    ui.readout.textContent = `x′ = (${x3.map((v) => fmt(v)).join(', ')}) in ℝ³ → class ${win + 1}`;
  }
  draw();
}
