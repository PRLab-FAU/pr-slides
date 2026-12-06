// The SVD as rotate - scale - rotate (Geek Breaks "The SVD (1/4)", "(2/4)", "(3/4)"). Default: A of the slide,
// [[1.5, 0.8], [0.5, 1.4]]: singular values 2.11 and 0.81, v_1 at 45.8 deg, u_1 at 39.8 deg, det A = 1.7.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, la, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'A = U D Vᵀ: what a matrix does to the unit circle',
    caption: 'Dashed: the unit circle; solid: its image after the selected stage. Same colour = same point before and ' +
      'after. Blue arrow: v₁, orange arrow: v₂ (and their images). Step through the stages to see Vᵀ rotate, D stretch ' +
      'and U rotate. Right: the singular values (how far D stretches) and |det A| = d₁₁·d₂₂, the factor by which ' +
      'A scales areas; below: the angles of v₁ and u₁ (dashed: the unit circle).',
  });
  const plot = new Plot(ui.stage, { width: 380, height: 360, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const sb = bars(col, { width: 300, height: 190, ylabel: 'stretch factors' });
  const ang = new Plot(col, { width: 300, height: 160, xlim: [-1.5, 1.5], ylim: [-1.2, 1.2], equal: true });
  const A = [[1.5, 0.8], [0.5, 1.4]];
  const s = [[0, 0], [0, 1], [1, 0], [1, 1]].map(([i, j]) => slider(ui.controls, `a${i + 1}${j + 1}`, { min: -2, max: 2, step: 0.05, value: A[i][j] }, draw));
  const stage = select(ui.controls, 'stage', [['0', 'x'], ['1', 'Vᵀx (rotate)'], ['2', 'D Vᵀx (stretch)'], ['3', 'U D Vᵀx = A x (rotate)']], '3', draw);
  const preset = (M) => { [M[0][0], M[0][1], M[1][0], M[1][1]].forEach((v, i) => s[i].set(v)); draw(); };
  button(ui.controls, 'A of the slide', () => preset([[1.5, 0.8], [0.5, 1.4]]));
  button(ui.controls, 'Σ = [[2, 1], [1, 2]]', () => preset([[2, 1], [1, 2]]));
  const PTS = [0, 60, 120, 180, 240, 300], COL = [C.orange, C.green, C.red, C.blue, C.gray, C.base];
  const deg = (v) => fmt(((Math.atan2(v[1], v[0]) * 180 / Math.PI) + 360) % 360, 3) + '°';
  function draw() {
    const M = [[s[0].get(), s[1].get()], [s[2].get(), s[3].get()]];
    const { values, vectors } = la.eigSym(la.matmul(la.T(M), M));
    let v1 = vectors[0], v2 = vectors[1];
    if (v1[0] * v2[1] - v1[1] * v2[0] < 0) v2 = [-v2[0], -v2[1]];         // V a proper rotation
    const sv = values.map((l) => Math.sqrt(Math.max(l, 0)));
    let u1 = sv[0] > 1e-9 ? la.scale(la.matvec(M, v1), 1 / sv[0]) : [1, 0];
    let u2 = sv[1] > 1e-9 ? la.scale(la.matvec(M, v2), 1 / sv[1]) : [-u1[1], u1[0]];
    const k = +stage.get();
    const T = (x) => {
      if (k === 0) return x;
      const r = [la.dot(v1, x), la.dot(v2, x)];                         // V^T x
      if (k === 1) return r;
      const d = [sv[0] * r[0], sv[1] * r[1]];                           // D V^T x
      if (k === 2) return d;
      return [u1[0] * d[0] + u2[0] * d[1], u1[1] * d[0] + u2[1] * d[1]]; // U D V^T x
    };
    plot.clear(); plot.axes({ origin: true, grid: false });
    const circ = PR.linspace(0, 2 * Math.PI, 120).map((t) => [Math.cos(t), Math.sin(t)]);
    plot.line(circ, { color: C.gray, width: 1.5, dash: [5, 4] });
    plot.line(circ.map(T), { color: C.base, width: 2.5 });
    PTS.forEach((a, i) => { const p = [Math.cos(a * Math.PI / 180), Math.sin(a * Math.PI / 180)], q = T(p); plot.point(p[0], p[1], { color: COL[i], r: 3.5 }); plot.point(q[0], q[1], { color: COL[i], r: 5 }); });
    plot.arrow([0, 0], T(v1), { color: C.blue, label: k === 3 ? `${fmt(sv[0])} u₁` : k ? '' : 'v₁' });
    plot.arrow([0, 0], T(v2), { color: C.orange, label: k === 3 ? `${fmt(sv[1])} u₂` : k ? '' : 'v₂' });
    const det = la.det2(M), sym = Math.abs(M[0][1] - M[1][0]) < 1e-9 && M[0][0] + M[1][1] >= 0 && det >= 0;
    sb.update([
      { label: 'd₁₁', value: sv[0], color: C.blue }, { label: 'd₂₂', value: sv[1], color: C.orange },
      { label: '|det A|', value: Math.abs(det), color: C.gray, sub: `det A = ${fmt(det)}` },
    ]);
    // angles of v_1 and u_1 on the unit circle
    ang.clear();
    ang.line(PR.linspace(0, 2 * Math.PI, 90).map((t) => [Math.cos(t), Math.sin(t)]), { color: C.lightgray, width: 1.5, dash: [4, 3] });
    ang.line([[-1.1, 0], [1.1, 0]], { color: C.lightgray, width: 1 });
    ang.arrow([0, 0], v1, { color: C.blue, width: 2 }); ang.arrow([0, 0], u1, { color: C.base, width: 2 });
    ang.tag(ang.xlim[0] + 0.05, 1.2, `v₁ at ${deg(v1)}`, { baseline: 'top', color: C.blue });
    ang.tag(ang.xlim[1] - 0.05, 1.2, `u₁ at ${deg(u1)}`, { align: 'right', baseline: 'top', color: C.base });
    ui.readout.textContent = sym ? 'symmetric positive semidefinite: U = V, the dⱼⱼ are the eigenvalues' : '';
  }
  draw();
}
