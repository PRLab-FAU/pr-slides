// Linear programs (slide "Linear Programs (LP)"): minimize cᵀz subject to Gz ⪯ h. Toy example of the slide:
// minimize −z₁ − 2z₂ subject to z ≥ 0, z₁ ≤ 3, z₂ ≤ 3, z₁ + z₂ ≤ 4; optimum at the corner (1, 3) with value −7.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, linspace } = PR;
  const ui = layout(el, {
    title: 'A linear program: the optimum sits at a corner',
    caption: 'Shaded: the feasible pentagon (one half-plane per constraint). Dashed: lines of equal cost cᵀz; green arrow: −c, the ' +
      'direction of decreasing cost. Orange: the cost line through the optimal corner. Turn the cost vector c with the slider.',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 380, xlim: [-0.8, 4.5], ylim: [-0.8, 4.2], equal: true, xlabel: 'z₁', ylabel: 'z₂' });
  const V = [[0, 0], [3, 0], [3, 1], [1, 3], [0, 3]];      // corners of the feasible set
  const ang = slider(ui.controls, 'direction of −c (°)', { min: -180, max: 180, step: 0.01, value: 63.43 }, draw);
  button(ui.controls, 'Slide example c = (−1, −2)', () => { ang.set(63.43); draw(); });
  function draw() {
    const t = ang.get() * Math.PI / 180, nc = Math.hypot(1, 2), c = [-Math.cos(t) * nc, -Math.sin(t) * nc];
    const cost = (z) => c[0] * z[0] + c[1] * z[1];
    const vals = V.map(cost), best = Math.min(...vals), bi = vals.indexOf(best);
    plot.clear();
    plot.line([...V, V[0]], { fill: alpha(C.base, .2), color: C.base, width: 2 });
    plot.axes({ origin: true });
    const lo = Math.min(...vals) - 6, hi = Math.max(...vals) + 6;
    for (const v of linspace(Math.ceil(lo / 2) * 2, Math.floor(hi / 2) * 2, Math.floor(hi / 2) - Math.ceil(lo / 2) + 1)) {
      plot.hyperplane(c, -v, { color: alpha(C.gray, .6), width: 1, dash: [4, 4] });
    }
    plot.hyperplane(c, -best, { color: C.orange, width: 2.5 });
    plot.arrow([2, 1.5], [2 - c[0] * 0.4, 1.5 - c[1] * 0.4], { color: C.green, label: '−c' });
    V.forEach((z, i) => plot.point(z[0], z[1], { color: i === bi ? C.orange : C.black, r: i === bi ? 6 : 4, label: fmt(vals[i]) }));
    const ties = vals.filter((v) => Math.abs(v - best) < 1e-6).length;
    ui.readout.textContent = `c = (${fmt(c[0])}, ${fmt(c[1])}):  corner costs ${vals.map((v) => fmt(v)).join(', ')}  →  optimum at (${V[bi].join(', ')}) ` +
      `with cᵀz = ${fmt(best)}` + (ties > 1 ? '  (c is perpendicular to an edge: the whole edge is optimal)' : '');
  }
  draw();
}
