// Is DTW a kernel? (Geek Break "Is DTW a kernel? (1/3)-(3/3)"): three sequences, their DTW distances (accumulated cost),
// the Gram matrix of k = e^(−D), its eigenvalues, and the two repairs "shift" (K + |λ_min| I) and "clip" (V max(Λ, 0) Vᵀ).
export function mount(el, PR) {
  const { C, Plot, layout, h, button, fmt, la, legend, column, bars, alpha } = PR;
  const ui = layout(el, {
    title: 'The DTW "kernel" e^(−D) on three sequences',
    caption: 'Type three scalar sequences (comma separated). Bars: eigenvalues of the Gram matrix K (red), of the shifted matrix ' +
      'K + |λ_min| I (orange) and of the clipped matrix (blue). A negative eigenvalue means K is not positive semidefinite. ' +
      'Right, top: the matrices D (DTW cost), K = e^(−D) and the clipped K (red cell = changed by clipping). Right, bottom: ' +
      'the triangle inequality D(a, c) ≤ D(a, b) + D(b, c) for the most violated triple (red: violated, D is no metric).',
  });
  const left = column(ui.stage);
  const P = new Plot(left, { width: 420, height: 280, xlim: [0.4, 3.6], ylim: [-0.4, 2.6], xlabel: 'eigenvalue no.', ylabel: 'λ' });
  legend(left, [[C.red, 'K = e^(−D)', 's'], [C.orange, 'shifted', 's'], [C.base, 'clipped', 's']]);
  const col = column(ui.stage);
  const MP = new Plot(col, { width: 300, height: 130, xlim: [0, 12], ylim: [-0.6, 4.2], margin: 6 });
  const tb = bars(col, { width: 300, height: 150, ylabel: 'distance' });
  const inputs = ['0', '1', '1, 1, 1'].map((v, i) => {
    const inp = h('input', { type: 'text', value: v, size: 12 });
    inp.value = v;
    inp.addEventListener('change', draw);
    ui.controls.append(h('label', { class: 'pr-select' }, h('span', { class: 'pr-lab' }, `s${'₁₂₃'[i]}`), inp));
    return inp;
  });
  button(ui.controls, 'Update', draw);
  button(ui.controls, 'Geek Break example', () => { ['0', '1', '1, 1, 1'].forEach((v, i) => { inputs[i].value = v; }); draw(); });
  const parse = (s) => { const v = String(s).split(/[ ,;]+/).filter((t) => t !== '').map(Number).filter((t) => isFinite(t)); return v.length ? v : [0]; };
  function dtw(a, b) {
    const p = a.length, q = b.length, A = Array.from({ length: p + 1 }, () => new Array(q + 1).fill(Infinity));
    A[0][0] = 0;
    for (let i = 1; i <= p; i++) for (let j = 1; j <= q; j++) A[i][j] = Math.abs(a[i - 1] - b[j - 1]) + Math.min(A[i - 1][j - 1], A[i - 1][j], A[i][j - 1]);
    return A[p][q];
  }
  function draw() {
    const s = inputs.map((inp) => parse(inp.value));
    const D = s.map((a) => s.map((b) => dtw(a, b))), K = D.map((row) => row.map((d) => Math.exp(-d)));
    const { values, vectors } = la.eigSym(K), ev = values.slice().reverse(), lmin = ev[0];
    const shifted = ev.map((v) => v + Math.max(0, -lmin)), clipped = ev.map((v) => Math.max(0, v));
    const Kc = K.map((row, i) => row.map((_, j) => values.reduce((acc, v, t) => acc + Math.max(0, v) * vectors[t][i] * vectors[t][j], 0)));
    const hi = Math.max(1, ...shifted) * 1.15, lo = Math.min(0, lmin) * 1.3 - 0.1;
    P.setLimits([0.4, 3.6], [lo, hi]);
    P.clear().axes({ origin: true, xticks: [1, 2, 3] });
    [[ev, C.red, -0.25], [shifted, C.orange, 0], [clipped, C.base, 0.25]].forEach(([vals, col, off]) => vals.forEach((v, i) => {
      const x0 = i + 1 + off - 0.1;
      P.line([[x0, 0], [x0 + 0.2, 0], [x0 + 0.2, v], [x0, v]], { color: col, width: 0, fill: col });
    }));
    ev.forEach((v, i) => P.text(i + 0.75, v < 0 ? v - (hi - lo) * 0.05 : v + (hi - lo) * 0.05, fmt(v), { align: 'center', size: 10, color: C.red }));
    if (lmin < -1e-9) P.tag(P.xlim[0] + 0.05, P.ylim[1], `λ_min = cᵀKc = ${fmt(lmin)} < 0: no φ exists`, { baseline: 'top', color: C.red, size: 11 });
    else P.tag(P.xlim[0] + 0.05, P.ylim[1], 'all eigenvalues ≥ 0 (for these three)', { baseline: 'top', size: 11 });
    // the three matrices as 3 x 3 grids with their numbers
    MP.clear();
    [[D, 'D', 0], [K, 'K = e^(−D)', 4], [Kc, 'K clipped', 8]].forEach(([A, name, x0]) => {
      const mx = Math.max(1e-9, ...A.flat().map(Math.abs));
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
        const changed = A === Kc && Math.abs(Kc[i][j] - K[i][j]) > 1e-6;
        const cell = [[x0 + j, 2 - i], [x0 + j + 1, 2 - i], [x0 + j + 1, 3 - i], [x0 + j, 3 - i]];
        MP.line([...cell, cell[0]], { color: C.lightgray, width: 1, fill: changed ? alpha(C.red, 0.35) : alpha(C.blue, 0.05 + 0.4 * Math.abs(A[i][j]) / mx) });
        MP.text(x0 + j + 0.5, 2.5 - i, Math.abs(A[i][j] - Math.round(A[i][j])) < 1e-9 ? String(Math.round(A[i][j])) : A[i][j].toFixed(2), { align: 'center', size: 10 });
      }
      MP.text(x0 + 1.5, 3.55, name, { align: 'center', size: 11, color: C.gray });
    });
    // triangle inequality for the triple with the largest violation
    const triples = [[0, 2, 1], [0, 1, 2], [1, 2, 0]].map(([a, c, b]) => ({ a, b, c, gap: D[a][c] - D[a][b] - D[b][c] }));
    const t = triples.reduce((u, v) => (v.gap > u.gap ? v : u));
    const bad = t.gap > 1e-12, nm = (u, v) => `D(s${u + 1}, s${v + 1})`;
    tb.update([
      { label: nm(t.a, t.c), value: D[t.a][t.c], color: bad ? C.red : C.base },
      { label: `${nm(t.a, t.b)} + ${nm(t.b, t.c)}`, parts: [[D[t.a][t.b], C.light], [D[t.b][t.c], C.base]] },
    ]);
    tb.plot.tag(tb.plot.xlim[1], tb.plot.ylim[1], bad ? 'violated: D is no metric' : 'holds', { align: 'right', baseline: 'top', size: 10, color: bad ? C.red : C.black });
    const zero = [[0, 1], [0, 2], [1, 2]].filter(([a, b]) => D[a][b] === 0 && s[a].join() !== s[b].join());
    ui.readout.textContent = zero.length ? `D(s${zero[0][0] + 1}, s${zero[0][1] + 1}) = 0 although the sequences differ` : '';
  }
  draw();
}
