// Is DTW a kernel? (Geek Break "Is DTW a kernel? (1/3)-(3/3)"): three sequences, their DTW distances (accumulated cost),
// the Gram matrix of k = e^(−D), its eigenvalues, and the two repairs "shift" (K + |λ_min| I) and "clip" (V max(Λ, 0) Vᵀ).
export function mount(el, PR) {
  const { C, Plot, layout, h, button, fmt, la, legend } = PR;
  const ui = layout(el, {
    title: 'The DTW "kernel" e^(−D) on three sequences',
    caption: 'Type three scalar sequences (comma separated). Bars: eigenvalues of the Gram matrix K (red), of the shifted matrix ' +
      'K + |λ_min| I (orange) and of the clipped matrix (blue). A negative eigenvalue means K is not positive semidefinite.',
  });
  const P = new Plot(ui.stage, { width: 420, height: 280, xlim: [0.4, 3.6], ylim: [-0.4, 2.6], xlabel: 'eigenvalue no.', ylabel: 'λ' });
  legend(ui.stage, [[C.red, 'K = e^(−D)', 's'], [C.orange, 'shifted', 's'], [C.base, 'clipped', 's']]);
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
    const tri = [[0, 2, 1], [0, 1, 2], [1, 0, 2]].filter(([a, c, b]) => D[a][c] > D[a][b] + D[b][c] + 1e-12)
      .map(([a, c, b]) => `D(s${a + 1}, s${c + 1}) = ${fmt(D[a][c])} > D(s${a + 1}, s${b + 1}) + D(s${b + 1}, s${c + 1}) = ${fmt(D[a][b] + D[b][c])}`);
    const zero = [[0, 1], [0, 2], [1, 2]].filter(([a, b]) => D[a][b] === 0 && s[a].join() !== s[b].join()).map(([a, b]) => `D(s${a + 1}, s${b + 1}) = 0 although s${a + 1} ≠ s${b + 1}`);
    const mat = (A) => A.map((r) => r.map((v) => fmt(v, 3)).join('  ')).join(' | ');
    let msg = `D: ${mat(D)};  K = e^(−D): ${mat(K)}<br>`;
    msg += (tri.length || zero.length) ? `not a metric: ${[...zero, ...tri].join('; ')}<br>` : 'D behaves like a metric on these three sequences<br>';
    if (lmin < -1e-9) {
      const c = vectors[values.length - 1];
      msg += `λ_min = ${fmt(lmin)} with c = (${c.map((v) => fmt(v, 2)).join(', ')}): cᵀKc = ${fmt(la.dot(c, la.matvec(K, c)))} < 0 -- no φ exists. ` +
        `Shift: diagonal +${fmt(-lmin)}; clip: entries become ${mat(Kc)}`;
    } else msg += 'all eigenvalues ≥ 0 for these three sequences (which does not prove that e^(−D) is a kernel in general)';
    ui.readout.innerHTML = msg;
  }
  draw();
}
