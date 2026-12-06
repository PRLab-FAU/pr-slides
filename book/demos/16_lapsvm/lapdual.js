// The LapSVM dual on the six-node example graph (slides "Laplacian SVM: Roadmap" ... "Laplacian Support Vector Machines
// (cont.)"): Q = Y J_L K (2γ_A I + 2γ_I L K)⁻¹ J_Lᵀ Y, λ from the dual, β = (2γ_A I + 2γ_I L K)⁻¹ J_Lᵀ Y λ.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, la } = PR;
  const ui = layout(el, {
    title: 'From λ to β: the unlabeled samples get coefficients through γ_I L',
    caption: 'The graph of "Graph Laplacian: Example" (node 1 labeled +1, node 5 labeled −1, the rest unlabeled; positions as on the ' +
      'slide, Gaussian kernel of width σ on them). Left: f(x_i) = (Kβ)_i + β₀ on every node (blue > 0, orange < 0). Right: the ' +
      'coefficients β_i; the labeled nodes have a black frame. Set γ_I = 0 (slider to the left end) for the ordinary SVM.',
  });
  const G = new Plot(ui.stage, { width: 340, height: 220, xlim: [-0.4, 3.8], ylim: [-0.5, 1.4], equal: true });
  const Bp = new Plot(ui.stage, { width: 300, height: 220, xlim: [0.4, 6.6], ylim: [-1, 1], xlabel: 'node i', ylabel: 'β_i' });
  const POS = [[0, 0], [0.8, 0.3], [0.4, 0.9], [2.6, 0.5], [3.4, 0.2], [3, 1]];
  const W = [[0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 0.1, 0, 0], [0, 0, 0.1, 0, 1, 1], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0]];
  const L = W.map((row, i) => row.map((v, j) => (i === j ? row.reduce((s, x) => s + x, 0) : 0) - v));
  const LAB = [0, 4], Y = [1, -1], m = 6;
  const lga = slider(ui.controls, 'log₁₀ γ_A', { min: -3, max: 1, step: 0.1, value: -1 }, draw);
  const lgi = slider(ui.controls, 'log₁₀ γ_I (left end: 0)', { min: -3.1, max: 1, step: 0.1, value: 0 }, draw);
  const sg = slider(ui.controls, 'kernel width σ', { min: 0.2, max: 3, step: 0.05, value: 1 }, draw);
  function draw() {
    const gA = 10 ** lga.get(), gI = lgi.get() <= -3.05 ? 0 : 10 ** lgi.get(), s2 = 2 * sg.get() ** 2;
    const K = POS.map((a) => POS.map((b) => Math.exp(-((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / s2)));
    const LK = la.matmul(L, K), M = LK.map((row, i) => row.map((v, j) => 2 * gI * v + (i === j ? 2 * gA : 0)));
    // columns of B = M⁻¹ J_Lᵀ Y, then Q = Y J_L K B (2 × 2)
    const Bc = LAB.map((i, c) => { const e = new Array(m).fill(0); e[i] = Y[c]; return la.solve(M, e); });
    const KB = Bc.map((col) => la.matvec(K, col));
    const Q = LAB.map((i, r) => LAB.map((j, c) => 0.5 * (Y[r] * KB[c][i] + Y[c] * KB[r][j])));
    // dual with two variables: Σλ_i y_i = 0 ⇒ λ₁ = λ₂ = λ; maximize 2λ − ½ λ² 1ᵀQ1 on 0 ≤ λ ≤ 1
    const q = Q[0][0] + Q[0][1] + Q[1][0] + Q[1][1], lam = Math.min(1, Math.max(0, 2 / q));
    const beta = Bc[0].map((v, i) => lam * (v + Bc[1][i]));
    const Kb = la.matvec(K, beta);
    // β₀ from the labeled samples: free λ ⇒ y_i (f_i⁰ + β₀) = 1 for both; at the bound take the midpoint of the KKT interval
    const b0 = lam < 1 - 1e-9 ? 0.5 * ((Y[0] - Kb[LAB[0]]) + (Y[1] - Kb[LAB[1]])) : 0.5 * ((1 - Kb[LAB[0]]) + (-1 - Kb[LAB[1]]));
    const f = Kb.map((v) => v + b0);
    G.clear();
    for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) if (W[i][j]) G.line([POS[i], POS[j]], { color: C.gray, width: 0.8 + 3 * W[i][j], dash: W[i][j] < 1 ? [4, 3] : null });
    POS.forEach((p, i) => {
      G.point(p[0], p[1], { color: f[i] > 0 ? C.base : C.orange, shape: i === 4 ? 's' : 'o', r: 8, ring: LAB.includes(i) ? C.black : null });
      G.text(p[0], p[1] + (i === 2 || i === 5 ? 0.27 : -0.27), `${i + 1}: ${fmt(f[i], 2)}`, { align: 'center', size: 11 });
    });
    const bm = Math.max(0.2, ...beta.map(Math.abs)) * 1.2;
    Bp.setLimits([0.4, 6.6], [-bm, bm * 1.35]);
    Bp.clear().axes({ origin: true, xticks: [1, 2, 3, 4, 5, 6] });
    beta.forEach((v, i) => {
      const col = v >= 0 ? C.base : C.orange, box = [[i + 0.7, 0], [i + 1.3, 0], [i + 1.3, v], [i + 0.7, v]];
      Bp.line(box, { color: col, width: 0, fill: col });
      if (LAB.includes(i)) Bp.line([...box, box[0]], { color: C.black, width: 2 });
      if (Math.abs(v) > 1e-9) Bp.text(i + 1, v + (v >= 0 ? 1 : -1) * bm * 0.04, fmt(v, 2), { align: 'center', baseline: v >= 0 ? 'bottom' : 'top', size: 9 });
    });
    Bp.tag(0.45, bm * 1.35, `λ₁ = λ₂ = ${fmt(lam)}, β₀ = ${fmt(b0)}`, { baseline: 'top', size: 11 });
    G.tag(G.xlim[0], G.ylim[1], gI === 0 ? 'γ_I = 0: ordinary SVM' : 'unlabeled nodes get β_i through γ_I L', { baseline: 'top', size: 10, color: gI === 0 ? C.gray : C.darkgreen });
    ui.readout.textContent = `Q = [[${fmt(Q[0][0])}, ${fmt(Q[0][1])}], [${fmt(Q[1][0])}, ${fmt(Q[1][1])}]]`;
  }
  draw();
}
