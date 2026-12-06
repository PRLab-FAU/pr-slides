// Three norms, three lines (slide "Three Norms, Three Lines"; also "Penalty Function (cont.)" Huber):
// fit b ≈ x₁t + x₂ (rows of A = (t_i, 1)) by minimizing the L₂, L₁ or L_∞ norm of the residual, or the Huber penalty.
// L₁: the optimum of the LP lies at a line through two data points (checked exhaustively). L_∞: for a fixed slope the best
// intercept is the midrange, the remaining 1-D convex problem is solved by golden-section search. Huber: IRLS.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, button, fmt, column, bars } = PR;
  const ui = layout(el, {
    title: 'L₂, L₁ and L_∞ regression with a draggable outlier',
    caption: 'Black: the data of the slide (true line 0.5t + 1, gray dashed), red ring: the outlier (initially at t = 7). Drag any point, click ' +
      'to add one. Blue: L₂ (least squares), green: L₁ (sum of absolute residuals), orange: L_∞ (largest residual), purple dashed: Huber. ' +
      'The orange bar in the plot is the largest residual of the L_∞ fit. Right: slope and intercept of each fit; dashed: the true line.',
  });
  const plot = new Plot(ui.stage, { width: 480, height: 360, xlim: [-0.5, 8.5], ylim: [0, 10], xlabel: 't', ylabel: 'b' });
  const col = column(ui.stage);
  const bs = bars(col, { width: 300, height: 170, ylabel: 'slope' });
  const bi = bars(col, { width: 300, height: 170, ylabel: 'intercept' });
  const SLIDE = [[0, 1.2], [1, 1.2], [2, 2.1], [3, 2.8], [4, 2.8], [5, 3.6], [6, 3.9], [7, 8.5], [8, 5.0]];
  let D = [];
  const huber = checkbox(ui.controls, 'Huber', false, draw);
  const ha = slider(ui.controls, 'Huber a', { min: 0.1, max: 3, step: 0.05, value: 0.5 }, draw);
  function reset() { D = SLIDE.map((p) => [...p]); plot.draggables = []; D.forEach((_, i) => plot.draggable(() => D[i], (t, b) => { D[i] = [t, b]; draw(); })); }
  button(ui.controls, 'Reset', () => { reset(); draw(); });
  plot.onClick((t, b) => { D.push([t, b]); const i = D.length - 1; plot.draggable(() => D[i], (u, v) => { D[i] = [u, v]; draw(); }); draw(); });
  function wls(w) {     // weighted least squares for (slope, intercept)
    let sw = 0, st = 0, sb = 0, stt = 0, stb = 0;
    D.forEach(([t, b], i) => { sw += w[i]; st += w[i] * t; sb += w[i] * b; stt += w[i] * t * t; stb += w[i] * t * b; });
    const det = stt * sw - st * st;
    return Math.abs(det) < 1e-12 ? [0, sb / sw] : [(sw * stb - st * sb) / det, (stt * sb - st * stb) / det];
  }
  function l1() {
    let best = null, bv = Infinity;
    for (let i = 0; i < D.length; i++) for (let j = i + 1; j < D.length; j++) {
      if (Math.abs(D[j][0] - D[i][0]) < 1e-9) continue;
      const s = (D[j][1] - D[i][1]) / (D[j][0] - D[i][0]), c = D[i][1] - s * D[i][0];
      const v = D.reduce((a, [t, b]) => a + Math.abs(s * t + c - b), 0);
      if (v < bv) { bv = v; best = [s, c]; }
    }
    return best || wls(D.map(() => 1));
  }
  function linf() {
    const h = (s) => { const r = D.map(([t, b]) => b - s * t); return [(Math.max(...r) - Math.min(...r)) / 2, (Math.max(...r) + Math.min(...r)) / 2]; };
    let lo = -20, hi = 20; const k = (Math.sqrt(5) - 1) / 2;
    for (let i = 0; i < 100; i++) { const c = hi - k * (hi - lo), d = lo + k * (hi - lo); if (h(c)[0] < h(d)[0]) hi = d; else lo = c; }
    const s = (lo + hi) / 2; return [s, h(s)[1]];
  }
  function hub(a) {
    let x = wls(D.map(() => 1));
    for (let it = 0; it < 100; it++) x = wls(D.map(([t, b]) => { const r = Math.abs(x[0] * t + x[1] - b); return r <= a ? 1 : a / r; }));
    return x;
  }
  function draw() {
    const fits = [['L₂', wls(D.map(() => 1)), C.base], ['L₁', l1(), C.green], ['L_∞', linf(), C.orange]];
    if (huber.get()) fits.push(['Huber', hub(ha.get()), '#7b3f99']);
    plot.clear(); plot.axes();
    plot.fn((t) => 0.5 * t + 1, { color: C.gray, width: 1.5, dash: [6, 4] });
    fits.forEach(([n, [s, c], col]) => plot.fn((t) => s * t + c, { color: col, width: n === 'Huber' ? 2 : 2.5, dash: n === 'Huber' ? [6, 3] : null }));
    D.forEach(([t, b], i) => plot.point(t, b, { color: C.black, r: 4, ring: i === 7 ? C.red : null }));
    // largest residual of the L_∞ fit, drawn as a bar at the worst point
    const [si, ci] = fits[2][1], res = D.map(([t, b]) => Math.abs(si * t + ci - b)), k = res.indexOf(Math.max(...res));
    plot.line([[D[k][0], D[k][1]], [D[k][0], si * D[k][0] + ci]], { color: C.orange, width: 4 });
    const rt = D[k][0] > 5;   // tag on the side with more room
    plot.tag(D[k][0] + (rt ? -0.2 : 0.2), (D[k][1] + si * D[k][0] + ci) / 2, `max |r| = ${fmt(res[k], 3)}`, { size: 11, color: C.orange, align: rt ? 'right' : 'left' });
    const items = (j) => fits.map(([n, x, c]) => ({ label: n, value: x[j], color: c }));
    bs.update(items(0)); bi.update(items(1));
    [[bs, 0.5], [bi, 1]].forEach(([B, v]) => B.plot.line([[0, v], [fits.length, v]], { color: C.gray, width: 1.5, dash: [6, 4] }));
    ui.readout.textContent = '';
  }
  reset(); draw();
}
