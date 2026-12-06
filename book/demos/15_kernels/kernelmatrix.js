// The kernel matrix and positive semidefiniteness (slides "Kernel Functions (cont.)": kernel matrix example with ten
// sorted 1-D samples, lemma "K is positive semidefinite", typical kernels, Mercer's theorem, and the Geek Break
// "Infinitely many features (4/4) When no φ exists").
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha, la } = PR;
  const ui = layout(el, {
    title: 'Kernel matrix K and its eigenvalues',
    caption: 'Top: the samples (blue dots: y = +1, orange squares: y = −1); drag them along the axis. Left: K_ij = k(x_i, x_j), ' +
      'dark blue = large positive, red = negative (scaled to the largest |K_ij|). Right: the eigenvalues of K; a red bar is ' +
      'negative, so K is not positive semidefinite and k cannot be an inner product ⟨φ(x), φ(x\')⟩.',
  });
  const S = new Plot(ui.stage, { width: 440, height: 90, xlim: [-3.5, 3.5], ylim: [-0.5, 0.5], xlabel: 'x', margin: 22 });
  const H = new Plot(ui.stage, { width: 300, height: 300, xlim: [0, 10], ylim: [0, 10], margin: 24 });
  const E = new Plot(ui.stage, { width: 300, height: 300, xlim: [0.4, 10.6], ylim: [-3, 5], xlabel: 'no.', ylabel: 'eigenvalue' });
  const SETS = {
    slide: [[-3, -1], [-2.4, -1], [-1.8, -1], [-0.6, 1], [0, 1], [0.5, 1], [1, 1], [1.9, -1], [2.5, -1], [3.2, -1]],
    geek: [[0, 1], [0.5, 1], [1, 1], [1.5, 1], [2, 1]],
  };
  let data = SETS.slide.map((p) => [...p]);
  data.forEach((_, i) => S.draggable(() => (data[i] ? [data[i][0], 0] : [99, 99]), (u) => { data[i][0] = u; draw(); }));
  const KERNELS = {
    gauss: ['Gaussian RBF e^(−(x−x\')²/σ²)', (a, b) => Math.exp(-((a - b) ** 2) / s2.get())],
    laplace: ['Laplacian RBF e^(−|x−x\'|/σ²)', (a, b) => Math.exp(-Math.abs(a - b) / s2.get())],
    linear: ['linear x x\'', (a, b) => a * b],
    poly: ['polynomial (x x\' + 1)^p', (a, b) => (a * b + 1) ** pp.get()],
    sigmoid: ['sigmoid tanh(α x x\' + β)', (a, b) => Math.tanh(sa.get() * a * b + sb.get())],
    abs: ['|x − x\'|  (not a kernel)', (a, b) => Math.abs(a - b)],
  };
  const ker = select(ui.controls, 'kernel', Object.entries(KERNELS).map(([k, v]) => [k, v[0]]), 'gauss', draw);
  ker.set('gauss');
  const set = select(ui.controls, 'samples', [['slide', 'slide: ten sorted samples'], ['geek', 'Geek Break: 0, 0.5, 1, 1.5, 2']], 'slide',
    (v) => { data = SETS[v].map((p) => [...p]); draw(); });
  const s2 = slider(ui.controls, 'σ² (RBF)', { min: 0.05, max: 5, step: 0.05, value: 1 }, draw);
  const pp = slider(ui.controls, 'p (poly)', { min: 1, max: 6, step: 1, value: 2, format: (v) => v.toFixed(0) }, draw);
  const sa = slider(ui.controls, 'α (sigmoid)', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const sb = slider(ui.controls, 'β (sigmoid)', { min: -2, max: 2, step: 0.05, value: 0 }, draw);
  function draw() {
    const m = data.length, k = KERNELS[ker.get()][1];
    const order = data.map((_, i) => i).sort((i, j) => data[i][0] - data[j][0]);  // show K for the sorted samples
    const xs = order.map((i) => data[i][0]), ys = order.map((i) => data[i][1]);
    const K = xs.map((a) => xs.map((b) => k(a, b)));
    const mx = Math.max(1e-12, ...K.flat().map(Math.abs));
    S.clear();
    S.line([[-3.5, 0], [3.5, 0]], { color: C.gray, width: 1 });
    for (let t = -3; t <= 3; t++) S.text(t, -0.32, String(t), { align: 'center', size: 10, color: C.gray });
    data.forEach((p) => S.point(p[0], 0, { color: p[1] > 0 ? C.base : C.orange, shape: p[1] > 0 ? 'o' : 's' }));
    H.setLimits([-0.6, m], [0, m + 0.6]);
    H.clear();
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
      const v = K[i][j] / mx, col = v >= 0 ? alpha(C.blue, 0.05 + 0.95 * v) : alpha(C.red, 0.05 - 0.95 * v);
      H.line([[j, m - 1 - i], [j + 1, m - 1 - i], [j + 1, m - i], [j, m - i]], { color: col, width: 0, fill: col });
    }
    H.line([[0, 0], [m, 0], [m, m], [0, m], [0, 0]], { color: C.gray, width: 1 });
    for (let i = 0; i < m; i++) {
      const c = ys[i] > 0 ? C.base : C.orange;
      H.point(-0.3, m - 0.5 - i, { color: c, r: 3 }); H.point(i + 0.5, m + 0.3, { color: c, r: 3 });
    }
    const ev = la.eigSym(K).values.slice().reverse();  // ascending
    const lo = Math.min(0, ...ev), hi = Math.max(0.5, ...ev), tol = 1e-6 * Math.max(...ev.map(Math.abs));  // round-off tolerance
    E.setLimits([0.4, m + 0.6], [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)]);
    E.clear().axes({ origin: true, xticks: ev.map((_, i) => i + 1) });
    ev.forEach((v, i) => {
      const c = v < -tol ? C.red : C.base;
      E.line([[i + 0.7, 0], [i + 1.3, 0], [i + 1.3, v], [i + 0.7, v]], { color: c, width: 0, fill: c });
    });
    const neg = ev.filter((v) => v < -tol);
    let msg = `${KERNELS[ker.get()][0]}:  eigenvalues ${ev.map((v) => fmt(v)).join(', ')}<br>`;
    if (neg.length) {
      const { values, vectors } = la.eigSym(K), c = vectors[values.length - 1], q = la.dot(c, la.matvec(K, c));
      msg += `<b>${neg.length} negative eigenvalue(s)</b>: with its eigenvector c = (${c.map((v) => fmt(v, 2)).join(', ')}) ` +
        `we get cᵀKc = ${fmt(q)} < 0 -- a "squared length" below zero, so no feature map φ exists.`;
    } else msg += 'all eigenvalues ≥ 0: K is symmetric and positive semidefinite (cᵀKc ≥ 0 for every c).';
    ui.readout.innerHTML = msg;
  }
  draw();
}
