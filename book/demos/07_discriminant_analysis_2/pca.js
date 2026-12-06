// PCA of a point cloud (slides "Rank Reduced Linear Discriminant Analysis (cont.)": ordinary PCA ΣΦᵀ = λ'Φᵀ,
// "Dimensionality Reduction"): principal axes, variance explained, and the 1-D reconstruction.
export function mount(el, PR) {
  const { C, Plot, layout, select, checkbox, button, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'PCA of a point cloud: principal axes and variance explained',
    caption: 'Drag any sample, or click into the plot to add one. Arrows: the eigenvectors of the covariance Σ, drawn with length ' +
      '2√λ (two standard deviations). Red: the projections onto the first principal axis -- the best 1-D approximation; the dotted ' +
      'lines are the discarded parts. No labels are used.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 360, xlim: [-4, 4], ylim: [-3.2, 3.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  let pts = [];
  function load(kind) {
    const r = rng(11), t = 0.5, c = Math.cos(t), s = Math.sin(t);
    const sd = kind === 'line' ? [1.6, 0.12] : kind === 'round' ? [1, 0.9] : [1.5, 0.55];
    pts = Array.from({ length: 30 }, () => { const a = r.normal() * sd[0], b = r.normal() * sd[1]; return [0.3 + c * a - s * b, -0.2 + s * a + c * b]; });
    plot.draggables = [];
    pts.forEach((_, i) => plot.draggable(() => pts[i], (x, y) => { pts[i] = [x, y]; draw(); }));
  }
  const ds = select(ui.controls, 'data', [['cloud', 'correlated cloud'], ['line', 'almost a line'], ['round', 'almost round']], 'cloud', (v) => { load(v); draw(); });
  const rec = checkbox(ui.controls, 'show 1-D reconstruction', true, draw);
  button(ui.controls, 'Reset', () => { load(ds.get()); draw(); });
  plot.onClick((x, y) => { pts.push([x, y]); const i = pts.length - 1; plot.draggable(() => pts[i], (u, v) => { pts[i] = [u, v]; draw(); }); draw(); });
  function draw() {
    plot.clear(); plot.axes();
    const m = la.mean(pts), S = la.cov(pts, m), { values: l, vectors: U } = la.eigSym(S);
    if (rec.get()) pts.forEach((p) => {
      const q = la.add(m, la.scale(U[0], la.dot(la.sub(p, m), U[0])));
      plot.line([p, q], { color: C.gray, width: 1, dash: [2, 3] });
      plot.point(q[0], q[1], { color: C.red, r: 2.5 });
    });
    if (rec.get()) plot.line([la.sub(m, la.scale(U[0], 9)), la.add(m, la.scale(U[0], 9))], { color: alpha(C.red, .4), width: 1.5 });
    pts.forEach((p) => plot.point(p[0], p[1], { color: C.base, r: 4 }));
    plot.ellipse(m, S, 2, { color: alpha(C.blue, .5), width: 1, dash: [4, 4] });
    U.forEach((u, i) => plot.arrow(m, la.add(m, la.scale(u, 2 * Math.sqrt(Math.max(l[i], 0)))), { color: i ? C.green : C.blue, label: `e${i ? '₂' : '₁'}` }));
    const tot = l[0] + l[1];
    ui.readout.textContent = `m = ${pts.length} samples   λ₁ = ${fmt(l[0])}, λ₂ = ${fmt(l[1])}   variance explained by e₁: ${fmt(100 * l[0] / tot)} %` +
      `   mean squared reconstruction error with 1 component = λ₂ = ${fmt(l[1])}`;
  }
  load('cloud'); draw();
}
