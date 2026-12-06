// Hyperplane, normal vector, signed distance and margin (slides "Remarks on Linear Algebra" 1-3 and the Geek Break
// "Why >= 1? (1/2) The scale is free"). Default: the slide example α = (1,1)^T, α₀ = -2, x = (3,2)^T.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, column } = PR;
  const ui = layout(el, {
    title: 'f(x) = αᵀx + α₀: normal vector, signed distance, the lines f = ±1',
    caption: 'Solid line: f(x) = 0 (shaded side: f > 0), blue arrow: unit normal n = α/‖α‖₂. Dashed: f = -1 (blue) and f = +1 (orange). ' +
      'Drag the point x: the dashed orange segment goes to its foot point, its length is the signed distance d = f(x)/‖α‖₂. ' +
      'The scale s multiplies α and α₀: the line stays, only the lines f = ±1 move. Right: f along the normal direction -- ' +
      'a straight line of slope ‖α‖₂ through 0; x sits at its distance d, the lines f = ±1 at d = ±1/‖α‖₂ (blue bar: 2/‖α‖₂).',
  });
  const plot = clipPlot(new Plot(ui.stage, { width: 440, height: 380, xlim: [-0.6, 4.4], ylim: [-0.6, 4.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const prof = new Plot(col, { width: 330, height: 280, xlim: [-4, 4], ylim: [-6, 6], xlabel: 'signed distance d', ylabel: 'f' });
  let x = [3, 2];
  const a1 = slider(ui.controls, 'α₁', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const a2 = slider(ui.controls, 'α₂', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const a0 = slider(ui.controls, 'α₀', { min: -5, max: 5, step: 0.05, value: -2 }, draw);
  const sc = slider(ui.controls, 'scale s', { min: 0.25, max: 3, step: 0.05, value: 1 }, draw);
  button(ui.controls, 'Slide example', () => { a1.set(1); a2.set(1); a0.set(-2); sc.set(1); x = [3, 2]; draw(); });
  plot.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  const inside = (Q, f) => { const c = Q.ctx; c.save(); c.beginPath(); c.rect(Q.m, Q.m, Q.W - 2 * Q.m, Q.H - 2 * Q.m); c.clip(); f(); c.restore(); };
  function draw() {
    const s = sc.get(), w = [s * a1.get(), s * a2.get()], b = s * a0.get(), n2 = w[0] ** 2 + w[1] ** 2, n = Math.sqrt(n2);
    plot.clear(); prof.clear();
    if (n < 1e-9) { plot.axes(); prof.axes({ origin: true }); ui.readout.textContent = 'α = 0 does not define a hyperplane.'; return; }
    plot.field((u, v) => (w[0] * u + w[1] * v + b > 0 ? alpha(C.orange, 0.08) : alpha(C.base, 0.08)), 5);
    plot.axes();
    plot.hyperplane(w, b - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
    plot.hyperplane(w, b + 1, { color: C.base, width: 1.5, dash: [6, 4] });
    plot.hyperplane(w, b, { color: C.black, width: 2.5 });
    const p0 = [-b * w[0] / n2, -b * w[1] / n2];           // point of the hyperplane closest to the origin
    plot.arrow(p0, [p0[0] + w[0] / n, p0[1] + w[1] / n], { color: C.blue, label: 'n' });
    plot.point(p0[0], p0[1], { color: C.blue, r: 3 });
    const fx = w[0] * x[0] + w[1] * x[1] + b, d = fx / n, foot = [x[0] - fx / n2 * w[0], x[1] - fx / n2 * w[1]];
    plot.line([x, foot], { color: C.orange, width: 2, dash: [4, 3] });
    plot.point(foot[0], foot[1], { color: C.orange, r: 3 });
    plot.point(x[0], x[1], { color: C.orange, r: 6, label: 'x' });
    plot.tag((x[0] + foot[0]) / 2, (x[1] + foot[1]) / 2, `d = ${fmt(d)}`, { border: C.orange });
    plot.tag(foot[0], foot[1], `foot (${fmt(foot[0])}, ${fmt(foot[1])})`, { align: 'right', baseline: 'top', size: 10 });
    plot.tag(plot.xlim[0] + 0.12, plot.ylim[1] - 0.08, `α = (${fmt(w[0])}, ${fmt(w[1])}), α₀ = ${fmt(b)}`, { baseline: 'top', size: 10 });
    // profile of f along the normal: f = ‖α‖₂ d
    const D = 1 / n, Y = Math.max(3, Math.abs(fx) * 1.3);
    prof.setLimits([-4, 4], [-Y, Y]);
    const ylim = prof.ylim;
    prof.axes({ xticks: [-4, -3, -2, -1, 0, 1, 2, 3, 4] });
    inside(prof, () => {
      prof.line([[-4, 0], [4, 0]], { color: '#999', width: 1 });
      prof.line([[0, -Y], [0, Y]], { color: '#999', width: 1 });
      prof.line([[-D, ylim[0]], [-D, ylim[1]]], { color: C.base, width: 1.5, dash: [6, 4] });
      prof.line([[D, ylim[0]], [D, ylim[1]]], { color: C.orange, width: 1.5, dash: [6, 4] });
      prof.line([[-4, -1], [4, -1]], { color: C.gray, width: 1, dash: [2, 3] });
      prof.line([[-4, 1], [4, 1]], { color: C.gray, width: 1, dash: [2, 3] });
      prof.line([[-D, 0], [D, 0]], { color: alpha(C.blue, 0.6), width: 6 });
      prof.fn((t) => n * t, { color: C.black, width: 2.5 });
      prof.line([[d, 0], [d, fx]], { color: C.orange, width: 1.5, dash: [4, 3] });
      prof.point(d, fx, { color: C.orange, r: 6 });
    });
    prof.tag(prof.xlim[0] + 0.1, ylim[1] * 0.97, `f(x) = ${fmt(fx)},  d = ${fmt(d)}`, { baseline: 'top', size: 10, color: C.black });
    prof.tag(prof.xlim[0] + 0.1, ylim[1] * 0.78, `2/‖α‖₂ = ${fmt(2 * D)}`, { baseline: 'top', size: 10, color: C.blue });
    ui.readout.textContent = '';
  }
  draw();
}

// draw infinite lines only inside the plot area
function clipPlot(P) {
  const h = P.hyperplane.bind(P);
  P.hyperplane = (w, b, o) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); h(w, b, o); c.restore(); return P; };
  return P;
}
