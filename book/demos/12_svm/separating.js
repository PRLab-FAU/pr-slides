// Many separating lines (slides "Motivation (cont.)": "Many, many, many solutions ..."): the perceptron stops at some
// separating line that depends on the visiting order; the maximum-margin line of the SVM is unique.
export function mount(el, PR) {
  const { C, Plot, layout, button, checkbox, rng, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Which separating line? Perceptron runs vs. the maximum margin',
    caption: 'Blue squares: class y = -1, orange dots: y = +1 (toy data of the slides). Each click on <i>Perceptron run</i> ' +
      'trains a perceptron (zero start, random visiting order) and adds its line in gray (the last one darker). Black: the ' +
      'maximum-margin line with its street (dashed). Drag the samples. Right: distance of the closest sample to each line ' +
      '(the last 8 perceptron runs, their average line, and the maximum-margin line).',
  });
  const plot = clipPlot(new Plot(ui.stage, { width: 440, height: 360, xlim: [-1, 4.5], ylim: [-1.2, 4.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const dist = bars(col, { width: 340, height: 220, ylabel: 'closest-sample distance', format: (v) => fmt(v, 2) });
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1]];
  let data = TOY.map((p) => [...p]), lines = [], seed = 1;
  const showSVM = checkbox(ui.controls, 'maximum-margin line', true, draw);
  const showAvg = checkbox(ui.controls, 'average of the perceptron lines', false, draw);
  button(ui.controls, 'Perceptron run', () => { lines.push(perceptron()); draw(); });
  button(ui.controls, '10 runs', () => { for (let k = 0; k < 10; k++) lines.push(perceptron()); draw(); });
  button(ui.controls, 'Clear lines', () => { lines = []; draw(); });
  button(ui.controls, 'Toy data', () => { data = TOY.map((p) => [...p]); lines = []; redrag(); draw(); });
  function redrag() {
    plot.draggables = [];
    data.forEach((p) => plot.draggable(() => p, (u, v) => { p[0] = u; p[1] = v; lines = []; draw(); }));
  }
  // perceptron with bias, zero start, random order; returns the unit-normalized line (w, b) or null
  function perceptron() {
    const r = rng(++seed * 7919), order = r.shuffle(data.map((_, i) => i));
    let w = [0, 0], b = 0;
    for (let pass = 0; pass < 500; pass++) {
      let mistakes = 0;
      for (const i of order) {
        const [x1, x2, yi] = data[i];
        if (yi * (w[0] * x1 + w[1] * x2 + b) <= 0) { w = [w[0] + yi * x1, w[1] + yi * x2]; b += yi; mistakes++; }
      }
      if (!mistakes) { const n = Math.hypot(...w); return [w[0] / n, w[1] / n, b / n]; }
    }
    return null;
  }
  // smallest distance of a sample to the line (negative: some sample is misclassified)
  const minDist = (w, b) => Math.min(...data.map((p) => p[2] * (w[0] * p[0] + w[1] * p[1] + b) / Math.hypot(w[0], w[1])));
  function draw() {
    plot.clear().axes();
    const X = data.map((p) => [p[0], p[1]]), y = data.map((p) => p[2]);
    const s = svm(X, y);
    const ok = lines.filter((l) => l), items = [];
    ok.forEach((l, k) => plot.hyperplane([l[0], l[1]], l[2], { color: alpha(C.gray, k === ok.length - 1 ? 1 : 0.55), width: k === ok.length - 1 ? 2 : 1.2 }));
    const first = Math.max(0, ok.length - 8);
    ok.slice(first).forEach((l, k) => items.push({ label: `#${first + k + 1}`, value: Math.max(0, minDist([l[0], l[1]], l[2])), color: C.gray, highlight: first + k === ok.length - 1 }));
    if (showAvg.get() && ok.length) {
      const a = [0, 1, 2].map((k) => ok.reduce((t, l) => t + l[k], 0) / ok.length);
      plot.hyperplane([a[0], a[1]], a[2], { color: C.green, width: 2.5, dash: [8, 4] });
      items.push({ label: 'avg', value: Math.max(0, minDist([a[0], a[1]], a[2])), color: C.green });
    }
    if (s.ok) {
      if (showSVM.get()) {
        plot.hyperplane(s.w, s.a0 - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
        plot.hyperplane(s.w, s.a0 + 1, { color: C.base, width: 1.5, dash: [6, 4] });
        plot.hyperplane(s.w, s.a0, { color: C.black, width: 2.5 });
      }
      items.push({ label: 'SVM', value: 1 / Math.hypot(...s.w), color: C.black, sub: '1/‖α‖₂' });
    }
    data.forEach((p) => drawSample(plot, C, p, p[2]));
    if (items.length) {
      dist.update(items);
      if (s.ok) { const v = 1 / Math.hypot(...s.w); dist.plot.line([[0, v], [items.length, v]], { color: C.black, width: 1, dash: [4, 3] }); }
    } else dist.plot.clear();
    ui.readout.textContent = !s.ok ? 'Not linearly separable: no separating line exists (soft margin needed).' :
      lines.some((l) => !l) ? 'Some perceptron runs did not converge.' : ok.length ? '' : 'Press "Perceptron run" to train a perceptron.';
  }
  redrag();
  for (let k = 0; k < 4; k++) lines.push(perceptron());
  draw();
}

// ---------------------------------------------------------------- SVM helpers (self-contained copy)
// SMO (J. Platt 1998) with the maximal violating pair: maximizes the dual W(λ) = Σλ_i - ½ ΣΣ λ_i λ_j y_i y_j K(x_i, x_j)
// subject to 0 ≤ λ_i ≤ c and Σ λ_i y_i = 0 (c = Infinity: hard margin).
function makeSMO(X, y, c = Infinity, K = (a, b) => a[0] * b[0] + a[1] * b[1]) {
  const m = X.length, Km = X.map((a) => X.map((b) => K(a, b)));
  const lam = new Array(m).fill(0), G = new Array(m).fill(-1);   // G_t = y_t Σ_j λ_j y_j K_tj - 1 = -∂W/∂λ_t
  const eps = 1e-9;
  const up = (t) => (y[t] > 0 ? lam[t] < c - eps : lam[t] > eps);
  const low = (t) => (y[t] > 0 ? lam[t] > eps : lam[t] < c - eps);
  // -y_t G_t = y_t - Σ_j λ_j y_j K_tj: the offset α₀ that would put x_t exactly on its margin line
  function pair() {
    let i = -1, j = -1, vi = -Infinity, vj = Infinity;
    for (let t = 0; t < m; t++) {
      const v = -y[t] * G[t];
      if (up(t) && v > vi + 1e-12) { vi = v; i = t; }
      if (low(t) && v < vj - 1e-12) { vj = v; j = t; }
    }
    return { i, j, gap: i < 0 || j < 0 ? 0 : vi - vj };
  }
  // the pair moves along λ_i + y_i s, λ_j - y_j s (Σ λ y stays constant): W(s) = W + g s - ½ η s², s in [lo, hi]
  function segment(i, j) {
    const g = -y[i] * G[i] + y[j] * G[j], eta = Km[i][i] + Km[j][j] - 2 * Km[i][j];
    const range = (l, sg) => (sg > 0 ? [-l, c - l] : [l - c, l]);
    const [a1, b1] = range(lam[i], y[i]), [a2, b2] = range(lam[j], -y[j]);
    const lo = Math.max(a1, a2), hi = Math.min(b1, b2);
    const sOpt = eta > 1e-12 ? g / eta : (g > 0 ? Infinity : g < 0 ? -Infinity : 0);
    return { g, eta, lo, hi, sOpt, s: Math.min(hi, Math.max(lo, sOpt)) };
  }
  function apply(i, j, s) {
    const di = y[i] * s, dj = -y[j] * s;
    lam[i] += di; lam[j] += dj;
    for (let t = 0; t < m; t++) G[t] += y[t] * (y[i] * Km[t][i] * di + y[j] * Km[t][j] * dj);
  }
  function step() {
    const p = pair();
    if (p.i < 0 || p.j < 0 || p.gap < 1e-7) return null;
    const sg = segment(p.i, p.j);
    if (!isFinite(sg.s)) return null;
    apply(p.i, p.j, sg.s);
    return { i: p.i, j: p.j, s: sg.s };
  }
  const W = () => lam.reduce((s, l, t) => s + l - 0.5 * l * (G[t] + 1), 0);
  function offset() {
    let b = 0, n = 0, vi = -Infinity, vj = Infinity;
    for (let t = 0; t < m; t++) {
      const v = -y[t] * G[t];
      if (lam[t] > 1e-7 && lam[t] < c - 1e-7) { b += v; n++; }
      if (up(t)) vi = Math.max(vi, v);
      if (low(t)) vj = Math.min(vj, v);
    }
    if (n) return b / n;
    if (isFinite(vi) && isFinite(vj)) return (vi + vj) / 2;
    return isFinite(vi) ? vi : isFinite(vj) ? vj : 0;
  }
  return { lam, G, Km, pair, segment, apply, step, W, offset, m, c };
}
// solve to the end; ok = false if the KKT conditions are not reached (hard margin on non-separable data)
function svm(X, y, c = Infinity, K, maxIter = 20000) {
  const both = y.some((v) => v > 0) && y.some((v) => v < 0);
  if (!both || X.length < 2) return { ok: false, lam: X.map(() => 0), a0: 0, w: [0, 0], f: () => 0, single: true };
  const S = makeSMO(X, y, c, K);
  let it = 0, ok = false;
  for (; it < maxIter; it++) if (!S.step()) { ok = S.pair().gap < 1e-4; break; }
  const lam = S.lam, a0 = S.offset();
  const w = [0, 0];
  lam.forEach((l, t) => { w[0] += l * y[t] * X[t][0]; w[1] += l * y[t] * X[t][1]; });
  for (let d = 0; d < 2; d++) if (Math.abs(w[d]) < 1e-6) w[d] = 0;   // print 0 instead of 4e-8
  const f = K ? (x) => lam.reduce((s, l, t) => (l > 0 ? s + l * y[t] * K(X[t], x) : s), a0) : (x) => w[0] * x[0] + w[1] * x[1] + a0;
  if (c === Infinity && ok) ok = X.every((x, t) => y[t] * f(x) > 1 - 1e-3);
  return { ok, lam, a0, w, f, iters: it, W: S.W() };
}
// samples as on the slides: class y = -1 blue squares, class y = +1 orange dots
function drawSample(P, C, x, yi, opts = {}) {
  P.point(x[0], x[1], { color: yi > 0 ? C.orange : C.base, shape: yi > 0 ? 'o' : 's', ...opts });
}

// draw infinite lines only inside the plot area
function clipPlot(P) {
  const h = P.hyperplane.bind(P);
  P.hyperplane = (w, b, o) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); h(w, b, o); c.restore(); return P; };
  return P;
}
