// What one update does (slide "What Does One Update Do?"): drag the misclassified sample x_i (class +1) and
// the weight vector α; the update α + x_i raises the score y_i x_i^T α by ‖x_i‖² and rotates the boundary.
export function mount(el, PR) {
  const { C, Plot, layout, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'One perceptron update: α ← α + y_i x_i (here α₀ = 0)',
    caption: 'Drag the blue sample x_i (class +1) and the tip of α. Left: before the update, right: after. ' +
      'Shaded: the side classified as +1. Far right: the score y_i x_iᵀα before and after the update (green: correct side, ' +
      'red: wrong side); the update adds exactly ‖x_i‖².',
  });
  const opts = { width: 280, height: 280, xlim: [-2.5, 2.5], ylim: [-2.5, 2.5], equal: true };
  const L = new Plot(ui.stage, opts), R = new Plot(ui.stage, opts);
  const S = new Plot(ui.stage, { width: 210, height: 280, xlim: [0, 2], ylim: [-1, 1], ylabel: 'y_i x_iᵀα' });
  let x = [-0.5, 1.5], a = [2, -0.5];
  L.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  L.draggable(() => a, (u, v) => { a = [u, v]; draw(); });
  function panel(P, w, title, extra) {
    P.clear();
    P.field((u, v) => (w[0] * u + w[1] * v > 0 ? alpha(C.base, .12) : null), 5);
    P.axes({ origin: true, grid: false });
    if (w[0] || w[1]) P.hyperplane(w, 0, { color: C.black, width: 2.5 });
    extra();
    P.arrow([0, 0], w, { color: C.blue, label: title });
    P.point(x[0], x[1], { color: C.base, ring: w[0] * x[0] + w[1] * x[1] <= 0 ? C.red : null, label: 'x_i' });
  }
  function draw() {
    const b = [a[0] + x[0], a[1] + x[1]];
    panel(L, a, 'α', () => {});
    panel(R, b, 'α + x_i', () => {
      R.arrow([0, 0], a, { color: C.gray, width: 1.5 });
      R.arrow(a, b, { color: C.gray, width: 1.5 });
      R.hyperplane(a, 0, { color: C.gray, width: 1, dash: [4, 4] });
    });
    const before = x[0] * a[0] + x[1] * a[1], after = x[0] * b[0] + x[1] * b[1], gain = x[0] ** 2 + x[1] ** 2;
    // the score before and after: the update lifts it by ‖x_i‖²
    const M = Math.max(Math.abs(before), Math.abs(after), 1) * 1.45;
    S.setLimits([0, 2], [-M, M]); S.clear(); S.axes({ xticks: [], grid: false });
    S.line([[0, 0], [2, 0]], { color: C.black, width: 1.5 });
    [[before, 0, 'before'], [after, 1, 'after']].forEach(([v, i, lab]) => {
      const col = v > 0 ? C.green : C.red;
      S.line([[i + 0.2, 0], [i + 0.2, v], [i + 0.8, v], [i + 0.8, 0]], { color: col, width: 1, fill: alpha(col, .6) });
      S.text(i + 0.5, v > 0 ? v + M * 0.02 : v - M * 0.02, fmt(v), { align: 'center', baseline: v > 0 ? 'bottom' : 'top' });
      S.text(i + 0.5, v > 0 ? -M * 0.03 : M * 0.03, lab, { align: 'center', baseline: v > 0 ? 'top' : 'bottom', color: C.gray, size: 11 });
    });
    S.arrow([0.8, before], [1.2, after], { color: C.blue, width: 2, head: 8 });
    S.tag(2, M, `+‖x_i‖² = ${fmt(gain)}`, { align: 'right', baseline: 'top', color: C.blue });
    ui.readout.textContent = after > 0 ? 'x_i is now classified correctly' : 'still wrong: another update on x_i will follow';
  }
  draw();
}
