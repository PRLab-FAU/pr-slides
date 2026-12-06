// Hyperplane, normal vector, signed distance and margin (slides "Remarks on Linear Algebra" 1-3 and the Geek Break
// "Why >= 1? (1/2) The scale is free"). Default: the slide example α = (1,1)^T, α₀ = -2, x = (3,2)^T.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'f(x) = αᵀx + α₀: normal vector, signed distance, the lines f = ±1',
    caption: 'Solid line: f(x) = 0 (shaded side: f > 0), blue arrow: unit normal n = α/‖α‖₂. Dashed: f = -1 (blue) and f = +1 (orange). ' +
      'Drag the point x: the dashed orange segment goes to its foot point, its length is the signed distance d = f(x)/‖α‖₂. ' +
      'The scale s multiplies α and α₀: the line stays, only the lines f = ±1 move.',
  });
  const plot = clipPlot(new Plot(ui.stage, { width: 440, height: 380, xlim: [-0.6, 4.4], ylim: [-0.6, 4.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  let x = [3, 2];
  const a1 = slider(ui.controls, 'α₁', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const a2 = slider(ui.controls, 'α₂', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const a0 = slider(ui.controls, 'α₀', { min: -5, max: 5, step: 0.05, value: -2 }, draw);
  const sc = slider(ui.controls, 'scale s', { min: 0.25, max: 3, step: 0.05, value: 1 }, draw);
  button(ui.controls, 'Slide example', () => { a1.set(1); a2.set(1); a0.set(-2); sc.set(1); x = [3, 2]; draw(); });
  plot.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  function draw() {
    const s = sc.get(), w = [s * a1.get(), s * a2.get()], b = s * a0.get(), n2 = w[0] ** 2 + w[1] ** 2, n = Math.sqrt(n2);
    plot.clear();
    if (n < 1e-9) { plot.axes(); ui.readout.textContent = 'α = 0 does not define a hyperplane.'; return; }
    plot.field((u, v) => (w[0] * u + w[1] * v + b > 0 ? alpha(C.orange, 0.08) : alpha(C.base, 0.08)), 5);
    plot.axes();
    plot.hyperplane(w, b - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
    plot.hyperplane(w, b + 1, { color: C.base, width: 1.5, dash: [6, 4] });
    plot.hyperplane(w, b, { color: C.black, width: 2.5 });
    const p0 = [-b * w[0] / n2, -b * w[1] / n2];           // point of the hyperplane closest to the origin
    plot.arrow(p0, [p0[0] + w[0] / n, p0[1] + w[1] / n], { color: C.blue, label: 'n' });
    plot.point(p0[0], p0[1], { color: C.blue, r: 3 });
    const fx = w[0] * x[0] + w[1] * x[1] + b, foot = [x[0] - fx / n2 * w[0], x[1] - fx / n2 * w[1]];
    plot.line([x, foot], { color: C.orange, width: 2, dash: [4, 3] });
    plot.point(foot[0], foot[1], { color: C.orange, r: 3 });
    plot.point(x[0], x[1], { color: C.orange, r: 6, label: 'x' });
    ui.readout.textContent = `α = (${fmt(w[0])}, ${fmt(w[1])}), α₀ = ${fmt(b)}:  f(x) = ${fmt(fx)},  d = f(x)/‖α‖₂ = ${fmt(fx / n)},  ` +
      `foot point (${fmt(foot[0])}, ${fmt(foot[1])}),  distance of the lines f = ±1: 2/‖α‖₂ = ${fmt(2 / n)}`;
  }
  draw();
}

// draw infinite lines only inside the plot area
function clipPlot(P) {
  const h = P.hyperplane.bind(P);
  P.hyperplane = (w, b, o) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); h(w, b, o); c.restore(); return P; };
  return P;
}
