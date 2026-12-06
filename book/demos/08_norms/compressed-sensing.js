// Compressed sensing (slides "Compressed Sensing", "(cont.)", Geek Breaks "Compressed sensing (1/3)-(3/3)"):
// d = 30 unknowns, S non-zeros, m random Gaussian measurements b = Ax. Minimum-L₂ solution Aᵀ(AAᵀ)⁻¹b versus
// basis pursuit min ‖x‖₁ s.t. Ax = b, solved exactly as the linear program min Σ(u + v), A(u − v) = b, u, v ≥ 0.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt } = PR;
  const ui = layout(el, {
    title: 'Fewer measurements than unknowns: L₂ smears, L₁ recovers the sparse vector',
    caption: 'Black rings: the true S-sparse x (default: x₅ = 1, x₁₄ = −0.7, x₂₃ = 0.5 as on the slide). Top: the minimum-L₂-norm ' +
      'solution (blue), bottom: the minimum-L₁-norm solution (orange). Both fit the m measurements exactly. ' +
      '"Run 100 trials" estimates how often L₁ recovers a random S-sparse vector with the current m.',
  });
  const d = 30, opt = { width: 560, height: 170, xlim: [0, 31], ylim: [-1.2, 1.2], xlabel: 'index i' };
  const T = new Plot(ui.stage, opt), B = new Plot(ui.stage, opt);
  const ms = slider(ui.controls, 'measurements m', { min: 2, max: 30, step: 1, value: 10 }, () => { draw(); });
  const ss = slider(ui.controls, 'non-zeros S', { min: 1, max: 10, step: 1, value: 3 }, () => { newX(); draw(); });
  let seed = 1, x = [], stats = '';
  function newX(r = rng(seed + 1000)) {
    x = new Array(d).fill(0);
    if (ss.get() === 3 && seed === 1) { x[4] = 1; x[13] = -0.7; x[22] = 0.5; return x; }
    const idx = r.shuffle([...Array(d).keys()]).slice(0, ss.get());
    idx.forEach((i) => { x[i] = r.uniform(0.3, 1) * (r() < 0.5 ? -1 : 1); });
    return x;
  }
  button(ui.controls, 'New random A and x', () => { seed++; newX(); stats = ''; draw(); });
  const matA = (m, r) => Array.from({ length: m }, () => Array.from({ length: d }, () => r.normal() / Math.sqrt(m)));
  function minWeighted(A, b, w) {   // argmin Σ x_i²/w_i s.t. Ax = b  ->  x = W Aᵀ (A W Aᵀ)⁻¹ b
    const m = A.length, G = Array.from({ length: m }, (_, i) => Array.from({ length: m }, (_, j) => { let s = 0; for (let k = 0; k < d; k++) s += A[i][k] * w[k] * A[j][k]; return s; }));
    for (let i = 0; i < m; i++) G[i][i] += 1e-12;
    const y = la.solve(G, b);
    return Array.from({ length: d }, (_, k) => w[k] * A.reduce((s, row, i) => s + row[k] * y[i], 0));
  }
  // minimize cᵀw subject to Aeq w = beq, w ≥ 0 (dense two-phase simplex with Bland's rule)
  function simplex(Aeq, beq, c) {
    const m = Aeq.length, n = c.length, N = n + m, E = 1e-9;
    const T = Aeq.map((row, i) => { const s = beq[i] < 0 ? -1 : 1; const r = row.map((v) => s * v); for (let k = 0; k < m; k++) r.push(k === i ? 1 : 0); r.push(s * beq[i]); return r; });
    const basis = Array.from({ length: m }, (_, i) => n + i);
    const pivot = (p, q) => { const pv = T[p][q]; for (let k = 0; k <= N; k++) T[p][k] /= pv; for (let i = 0; i < m; i++) if (i !== p && T[i][q] !== 0) { const f = T[i][q]; for (let k = 0; k <= N; k++) T[i][k] -= f * T[p][k]; } basis[p] = q; };
    function run(cost, allowed) {
      for (let it = 0; it < 5000; it++) {
        let q = -1;
        for (let j = 0; j < allowed; j++) { let r = cost[j]; for (let i = 0; i < m; i++) r -= cost[basis[i]] * T[i][j]; if (r < -E) { q = j; break; } }
        if (q < 0) return true;
        let p = -1, best = Infinity;
        for (let i = 0; i < m; i++) if (T[i][q] > E) { const t = T[i][N] / T[i][q]; if (t < best - E || (Math.abs(t - best) <= E && basis[i] < basis[p])) { best = t; p = i; } }
        if (p < 0) return false;   // unbounded
        pivot(p, q);
      }
      return false;
    }
    run([...new Array(n).fill(0), ...new Array(m).fill(1)], N);
    for (let i = 0; i < m; i++) if (basis[i] >= n) { const q = T[i].findIndex((v, j) => j < n && Math.abs(v) > E); if (q >= 0) pivot(i, q); }
    run([...c, ...new Array(m).fill(0)], n);
    const w = new Array(n).fill(0); basis.forEach((j, i) => { if (j < n) w[j] = T[i][N]; });
    return w;
  }
  // basis pursuit: x = u − v, minimize Σ(u + v) subject to A(u − v) = b
  function l1(A, b) { const w = simplex(A.map((row) => [...row, ...row.map((v) => -v)]), b, new Array(2 * d).fill(1)); return Array.from({ length: d }, (_, i) => w[i] - w[d + i]); }
  function stem(P, est, col) {
    P.clear(); P.axes({ origin: true, grid: false });
    est.forEach((v, i) => { P.line([[i + 1, 0], [i + 1, v]], { color: col, width: 2 }); P.point(i + 1, v, { color: col, r: 3 }); });
    x.forEach((v, i) => { if (v !== 0) P.point(i + 1, v, { shape: 'ring', color: C.black, r: 6 }); });
  }
  button(ui.controls, 'Run 100 trials', () => {
    const r = rng(777 + seed), m = ms.get(); let ok = 0;
    for (let t = 0; t < 100; t++) {
      const xs = new Array(d).fill(0); r.shuffle([...Array(d).keys()]).slice(0, ss.get()).forEach((i) => { xs[i] = r.normal(); });
      const A = matA(m, r), z = l1(A, la.matvec(A, xs));
      if (Math.max(...z.map((v, i) => Math.abs(v - xs[i]))) < 1e-4) ok++;
    }
    stats = `   |   100 random trials with m = ${m}, S = ${ss.get()}: exact L₁ recovery in ${ok} %`;
    draw(false);
  });
  function draw(clear = true) {
    if (clear) stats = '';
    const m = ms.get(), A = matA(m, rng(seed + 6)), b = la.matvec(A, x);
    const x2 = minWeighted(A, b, new Array(d).fill(1)), x1 = l1(A, b);
    stem(T, x2, C.base); stem(B, x1, C.orange);
    const err = (z) => Math.max(...z.map((v, i) => Math.abs(v - x[i])));
    const nz = (z) => z.filter((v) => Math.abs(v) > 1e-4).length;
    ui.readout.textContent = `m = ${m}, S = ${ss.get()}:  L₂ solution: ${nz(x2)} non-zeros, max error ${fmt(err(x2))};  ` +
      `L₁ solution: ${nz(x1)} non-zeros, max error ${fmt(err(x1))}` + stats;
  }
  newX(); draw();
}
