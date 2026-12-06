// The kernel trick on the perceptron (slides "Inner Product and the Perceptron" and "Kernel Functions (cont.)":
// The Kernel Trick): F(x) = Σ_{i∈E} y_i k(x_i, x) + Σ_{i∈E} y_i; swap the linear kernel for another one.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Kernel perceptron: the same algorithm, another inner product',
    caption: 'Blue dots: y = +1, orange squares: y = −1. Shaded: the sign of F(x). The number next to a sample counts how often it ' +
      'triggered an update (it appears that often in E); a red ring marks the next update. Click to add a sample. ' +
      'Right: misclassified training samples after every update.',
  });
  const P = new Plot(ui.stage, { width: 440, height: 360, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const tr = trace(col, { width: 300, height: 220, xlabel: 'update k', ylabel: 'misclassified' });
  let errHist = [];
  const KERNELS = {
    linear: (a, b) => a[0] * b[0] + a[1] * b[1],
    poly: (a, b) => (a[0] * b[0] + a[1] * b[1] + 1) ** deg.get(),
    gauss: (a, b) => Math.exp(-((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / s2.get()),
  };
  const ker = select(ui.controls, 'kernel', [['linear', 'linear ⟨x, x\'⟩'], ['poly', 'polynomial (⟨x, x\'⟩ + 1)^p'], ['gauss', 'Gaussian e^(−‖x − x\'‖²/σ²)']], 'poly', () => { anim.stop(); reset(); });
  const deg = slider(ui.controls, 'p', { min: 1, max: 5, step: 1, value: 2, format: (v) => v.toFixed(0) }, () => { anim.stop(); reset(); });
  const s2 = slider(ui.controls, 'σ²', { min: 0.1, max: 5, step: 0.1, value: 1 }, () => { anim.stop(); reset(); });
  let data = [], count = [], pos = 0, k = 0, next = null, done = false, passMistakes = 0;
  function makeData() {
    const r = rng(11); data = [];
    for (let i = 0; i < 12; i++) { const a = 2 * Math.PI * r(), rad = 1.1 * Math.sqrt(r()); data.push([rad * Math.cos(a), rad * Math.sin(a), 1]); }
    for (let i = 0; i < 16; i++) { const a = 2 * Math.PI * r(), rad = r.uniform(1.7, 2.6); data.push([rad * Math.cos(a), rad * Math.sin(a), -1]); }
  }
  const F = (x) => { const kf = KERNELS[ker.get()]; let s = 0; for (let i = 0; i < data.length; i++) if (count[i]) s += count[i] * data[i][2] * (kf(data[i], x) + 1); return s; };
  function reset() { count = data.map(() => 0); pos = 0; k = 0; done = false; errHist = []; findNext(); draw(); }
  function findNext() {
    next = null;
    for (let t = 0; t < data.length; t++) {
      const i = (pos + t) % data.length;
      if (data[i][2] * F(data[i]) <= 0) { next = i; pos = i; return; }
    }
    done = true;
  }
  function step() {
    if (done || next === null) return false;
    count[next]++; k++; pos = (next + 1) % data.length;
    if (k >= 1000) { done = true; draw(); return false; }
    findNext(); draw();
    return !done;
  }
  function draw() {
    P.clear();
    const any = count.some((c) => c);
    if (any) {
      P.field((u, v) => (F([u, v]) > 0 ? alpha(C.base, .2) : alpha(C.orange, .2)), 5);
      P.contour((u, v) => F([u, v]), 0, { color: C.black, width: 2.5, n: 80 });
    }
    P.axes({ origin: true });
    data.forEach((p, i) => {
      P.point(p[0], p[1], { color: p[2] > 0 ? C.base : C.orange, shape: p[2] > 0 ? 'o' : 's', ring: i === next && !done ? C.red : null });
      if (count[i]) P.text(p[0] + 0.12, p[1] + 0.18, String(count[i]), { size: 11 });
    });
    const errs = data.filter((p) => p[2] * F(p) <= 0).length;
    if (errHist.length === k) errHist.push(errs); else errHist[k] = errs;
    tr.update([{ values: errHist.slice(0, k + 1), color: C.red }], { xlim: [0, Math.max(10, k)], ylim: [0, Math.max(data.length * 0.6, ...errHist) * 1.25] });
    const status = done ? (k >= 1000 ? 'stopped after 1000 updates: not separable' : `a full pass without mistakes after ${k} updates`) : `k = ${k}: ${errs} misclassified`;
    tr.plot.tag(tr.plot.xlim[1], tr.plot.ylim[1], status, { align: 'right', baseline: 'top', size: 10, color: done && k < 1000 ? C.darkgreen : done ? C.red : C.black });
    P.tag(P.xlim[0], P.ylim[1], `|E| = ${k} updates, ${count.filter((c) => c).length} distinct samples`, { baseline: 'top', size: 11 });
    ui.readout.textContent = '';
  }
  const anim = PR.animator(step, 150);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  const cls = select(ui.controls, 'add class', [['1', 'y = +1 (blue)'], ['-1', 'y = −1 (orange)']], '1');
  ker.set('poly'); cls.set('1');
  button(ui.controls, 'Reset data', () => { anim.stop(); makeData(); reset(); });
  P.onClick((x, y) => { anim.stop(); data.push([x, y, +cls.get()]); reset(); });
  makeData();
  reset();
}
