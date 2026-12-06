// The graph Laplacian of the example graph (slides "Graph Laplacian: Example", "Labeled and Unlabeled Data (cont.)":
// intrinsic norm fᵀLf = Σ_{i<j} w_ij (f_i − f_j)², and Geek Break "Why Laplacian? (2/3) Zero eigenvalues count clumps").
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, la } = PR;
  const ui = layout(el, {
    title: 'fᵀLf on the six-node example graph',
    caption: 'Orange: f_i > 0, blue: f_i < 0 (as on the slide); the number is f_i. Edge width ∝ weight w_ij; red edges are cut ' +
      '(their end points have different signs). Click a node to flip its sign. The slider sets the weight of the bridge 3–4.',
  });
  const P = new Plot(ui.stage, { width: 440, height: 240, xlim: [-0.4, 3.8], ylim: [-0.4, 1.4], equal: true });
  const POS = [[0, 0], [0.8, 0.3], [0.4, 0.9], [2.6, 0.5], [3.4, 0.2], [3, 1]];
  const EDGES = [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]];
  let f = [1, 1, 1, -1, -1, -1];
  const bridge = slider(ui.controls, 'bridge weight w₃₄', { min: 0, max: 1, step: 0.01, value: 0.1 }, draw);
  button(ui.controls, '(a) f = (1, 1, 1, −1, −1, −1)', () => { f = [1, 1, 1, -1, -1, -1]; draw(); });
  button(ui.controls, '(b) f = (1, 1, −1, −1, −1, −1)', () => { f = [1, 1, -1, -1, -1, -1]; draw(); });
  button(ui.controls, 'f = eigenvector of the 2nd smallest eigenvalue', () => {
    const { vectors } = la.eigSym(Lmat()); const v = vectors[4]; const s = v[0] >= 0 ? 1 : -1; f = v.map((t) => t * s); draw();
  });
  button(ui.controls, 'f = constant', () => { f = [1, 1, 1, 1, 1, 1].map((t) => t / Math.sqrt(6)); draw(); });
  function Wmat() {
    const W = POS.map(() => new Array(6).fill(0));
    EDGES.forEach(([i, j]) => { W[i][j] = 1; W[j][i] = 1; });
    W[2][3] = W[3][2] = bridge.get();
    return W;
  }
  function Lmat() { const W = Wmat(); return W.map((row, i) => row.map((v, j) => (i === j ? row.reduce((s, x) => s + x, 0) : 0) - v)); }
  P.onClick((x, y) => {
    let best = -1, bd = 0.25;
    POS.forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = i; } });
    if (best >= 0) { f[best] = f[best] === 0 ? 1 : -f[best]; draw(); }
  });
  function draw() {
    const W = Wmat(), L = Lmat();
    P.clear();
    for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) if (W[i][j] > 0) {
      const cut = Math.sign(f[i]) !== Math.sign(f[j]);
      P.line([POS[i], POS[j]], { color: cut ? C.red : C.gray, width: 0.8 + 3 * W[i][j], dash: cut ? [6, 4] : null });
    }
    POS.forEach((p, i) => {
      P.point(p[0], p[1], { color: f[i] > 0 ? C.orange : C.base, r: 9 });
      P.text(p[0], p[1] + (i === 2 || i === 5 ? 0.25 : -0.25), `${i + 1}: ${fmt(f[i], 2)}`, { align: 'center', size: 11 });
    });
    const q = la.dot(f, la.matvec(L, f));
    let sum = 0; const terms = [];
    for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) if (W[i][j] > 0) {
      const t = W[i][j] * (f[i] - f[j]) ** 2; sum += t;
      if (t > 1e-12) terms.push(`${fmt(W[i][j])}·(${fmt(f[i], 2)} − ${fmt(f[j], 2)})²`);
    }
    const ev = la.eigSym(L).values.slice().reverse();
    ui.readout.innerHTML = `fᵀLf = ${fmt(q, 4)}  =  Σ_{i&lt;j} w_ij (f_i − f_j)² = ${terms.length ? terms.join(' + ') : '0'} = ${fmt(sum, 4)}<br>` +
      `diagonal of L (degrees): ${L.map((r, i) => fmt(r[i])).join(', ')};  every row of L sums to 0<br>` +
      `eigenvalues of L: ${ev.map((v) => fmt(Math.abs(v) < 1e-10 ? 0 : v, 3)).join(', ')}` +
      (bridge.get() === 0 ? '  -- two zero eigenvalues: two connected clumps' : '');
  }
  draw();
}
