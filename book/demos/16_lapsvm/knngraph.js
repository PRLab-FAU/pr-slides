// Graph construction and geodesic distance (slides "Manifold Learning (cont.)": spiral r = 0.5 + 0.35 θ, 30 samples,
// k = 2 nearest neighbor graph, Euclidean ≈ 2.2 vs. geodesic ≈ 13.4; "Graph Laplacian: Example": w_ij = e^(−‖x_i − x_j‖²/(2σ²))).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, bars, trace, column } = PR;
  const ui = layout(el, {
    title: 'k-nearest-neighbor graph on a spiral',
    caption: 'Black: the 30 samples; gray edges: symmetrized k-NN graph, darker = larger weight w_ij = e^(−‖x_i − x_j‖²/(2σ²)). ' +
      'Red dashed: Euclidean distance from A to B; green: shortest path along the graph (geodesic distance). Click a sample to ' +
      'make it B. Right: both distances, and the geodesic distance for every k (dashed: the current k; missing = not connected).',
  });
  const P = new Plot(ui.stage, { width: 440, height: 400, xlim: [-4.2, 3.2], ylim: [-2.6, 3.7], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const X = [[0.50, 0.00], [0.49, 0.67], [-0.08, 1.07], [-0.78, 1.02], [-1.33, 0.59], [-1.61, -0.06], [-1.58, -0.76], [-1.27, -1.40], [-0.75, -1.87], [-0.09, -2.13], [0.61, -2.16], [1.29, -1.97], [1.89, -1.57], [2.34, -1.03], [2.62, -0.38], [2.72, 0.32], [2.64, 1.02], [2.38, 1.68], [1.97, 2.26], [1.43, 2.73], [0.81, 3.05], [0.12, 3.23], [-0.59, 3.26], [-1.29, 3.13], [-1.95, 2.86], [-2.53, 2.46], [-3.02, 1.95], [-3.41, 1.36], [-3.67, 0.70], [-3.80, 0.00]];
  const col = column(ui.stage);
  const db = bars(col, { width: 300, height: 170, ylabel: 'distance A–B' });
  const tr = trace(col, { width: 300, height: 170, xlabel: 'k neighbors', ylabel: 'geodesic A–B' });
  const m = X.length, A = 2;
  let B = 21;
  const ks = slider(ui.controls, 'k neighbors', { min: 1, max: 10, step: 1, value: 2, format: (v) => v.toFixed(0) }, draw);
  const sg = slider(ui.controls, 'weight width σ', { min: 0.2, max: 3, step: 0.05, value: 0.7 }, draw);
  const dist = (i, j) => Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]);
  P.onClick((x, y) => {
    let best = -1, bd = 0.4;
    X.forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd && i !== A) { bd = d; best = i; } });
    if (best >= 0) { B = best; draw(); }
  });
  // symmetrized k-NN graph and Dijkstra from A with edge length = Euclidean distance
  function graph(k) {
    const E = X.map(() => new Array(m).fill(false));
    for (let i = 0; i < m; i++) {
      const nn = X.map((_, j) => j).filter((j) => j !== i).sort((a, b) => dist(i, a) - dist(i, b)).slice(0, k);
      nn.forEach((j) => { E[i][j] = true; E[j][i] = true; });   // i is a neighbor of j or j of i
    }
    const D = new Array(m).fill(Infinity), prev = new Array(m).fill(-1), done = new Array(m).fill(false);
    D[A] = 0;
    for (let it = 0; it < m; it++) {
      let u = -1; for (let i = 0; i < m; i++) if (!done[i] && (u < 0 || D[i] < D[u])) u = i;
      if (u < 0 || D[u] === Infinity) break;
      done[u] = true;
      for (let v = 0; v < m; v++) if (E[u][v] && D[u] + dist(u, v) < D[v]) { D[v] = D[u] + dist(u, v); prev[v] = u; }
    }
    return { E, D, prev };
  }
  function draw() {
    const k = ks.get(), s = sg.get(), { E, D, prev } = graph(k);
    let nE = 0, comps = 0; const seen = new Array(m).fill(false);
    for (let i = 0; i < m; i++) if (!seen[i]) { comps++; const st = [i]; seen[i] = true; while (st.length) { const u = st.pop(); for (let v = 0; v < m; v++) if (E[u][v] && !seen[v]) { seen[v] = true; st.push(v); } } }
    P.clear().axes({ grid: false });
    for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) if (E[i][j]) {
      nE++; const w = Math.exp(-(dist(i, j) ** 2) / (2 * s * s));
      P.line([X[i], X[j]], { color: alpha(C.black, 0.12 + 0.6 * w), width: 1 + 2 * w });
    }
    const path = []; for (let v = B; v >= 0; v = prev[v]) { path.push(X[v]); if (v === A) break; }
    if (D[B] < Infinity) P.line(path, { color: C.green, width: 3.5 });
    P.line([X[A], X[B]], { color: C.red, width: 2, dash: [6, 4] });
    X.forEach((p) => P.point(p[0], p[1], { color: C.black, r: 3 }));
    P.point(X[A][0], X[A][1], { color: C.base, r: 7, label: 'A' });
    P.point(X[B][0], X[B][1], { color: C.orange, r: 7, label: 'B' });
    P.tag(P.xlim[0], P.ylim[1], `k = ${k}: ${nE} edges, ${comps} connected component${comps > 1 ? 's' : ''}`, { baseline: 'top', size: 11, color: comps > 1 ? C.red : C.black });
    const reach = D[B] < Infinity;
    db.update([
      { label: 'Euclidean', value: dist(A, B), color: C.red },
      { label: 'geodesic', value: reach ? D[B] : 0, color: C.green, sub: reach ? (D[B] < 1.5 * dist(A, B) && k > 2 ? 'short cut!' : '') : 'not reachable' },
    ]);
    const geo = [];
    for (let kk = 1; kk <= 10; kk++) { const g = kk === k ? D[B] : graph(kk).D[B]; if (g < Infinity) geo.push([kk, g]); }
    tr.update([{ points: [[1, dist(A, B)], [10, dist(A, B)]], color: C.red, dash: [5, 4] }, { points: geo, color: C.green }], { mark: k, xlim: [0.5, 10.5] });
    geo.forEach(([kk, g]) => tr.plot.point(kk, g, { color: C.green, r: kk === k ? 5 : 3 }));
    ui.readout.textContent = '';
  }
  draw();
}
