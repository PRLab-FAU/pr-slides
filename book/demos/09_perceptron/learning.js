// Perceptron learning step by step (slides: "Perceptron Learning at Work", "Remarks on Perceptron Learning").
// Click to add samples, step through the updates, change the visiting order and see a different final line.
export function mount(el, PR) {
  const { C, Plot, layout, button, select, checkbox, rng, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Perceptron learning, one update at a time',
    caption: 'Blue dots: class y = +1, orange squares: y = -1. Shaded: the half-plane where α^T x + α₀ > 0. ' +
      'A red ring marks the sample that triggers the next update. Click into the plot to add a sample of the selected class. ' +
      'Right: after every update the number of misclassified samples (y(αᵀx + α₀) ≤ 0) and the perceptron criterion D(α₀, α) ' +
      '(at the start α = 0 puts every sample on the boundary: all count as mistakes, but D = 0).',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 360, xlim: [-2.5, 2.5], ylim: [-2.2, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const errT = trace(col, { width: 310, height: 175, xlabel: 'update k', ylabel: 'misclassified samples' });
  const crit = trace(col, { width: 310, height: 175, xlabel: 'update k', ylabel: 'D(α₀, α)' });
  // about four y ticks and at most six x ticks in the small plots
  const nice = ([a, b], n = 4) => { const raw = (b - a) / n, p = 10 ** Math.floor(Math.log10(raw)), st = Math.max(1, [1, 2, 5, 10].map((q) => q * p).find((v) => v >= raw)); const out = []; for (let t = Math.ceil(a / st) * st; t <= b + 1e-9; t += st) out.push(+t.toFixed(10)); return out; };
  for (const T of [errT, crit]) { const ax = T.plot.axes.bind(T.plot); T.plot.axes = (o = {}) => ax({ ...o, xticks: nice(T.plot.xlim, 5), yticks: nice(T.plot.ylim) }); }
  // the data set of the slide "Perceptron Learning at Work"
  const SLIDE = [[1, 0, 1], [1, .5, 1], [1.5, -.5, 1], [1.5, 2, 1], [2, -1.5, 1], [0, 2, 1],
    [-1, 1, -1], [.5, -1.5, -1], [-1.5, 1, -1], [-1, .5, -1], [-1, 0, -1], [0, -.5, -1]];
  let data = SLIDE.map((p) => [...p]);
  let order = data.map((_, i) => i), pos = 0, a0 = 0, a = [0, 0], k = 0, history = [], next = null, done = false, seed = 1;
  let errs = [], Ds = [];

  function reset() { a0 = 0; a = [0, 0]; k = 0; pos = 0; history = []; errs = []; Ds = []; done = false; record(); findNext(); draw(); }
  const score = (p) => a[0] * p[0] + a[1] * p[1] + a0;
  // number of mistakes and D = −Σ_{mistakes} y (αᵀx + α₀) for the current weights
  function record() {
    let n = 0, D = 0;
    for (const p of data) { const z = p[2] * score(p); if (z <= 0) { n++; D -= z; } }
    errs.push(n); Ds.push(D);
  }
  // next misclassified sample in visiting order, starting at pos (one full pass without mistake -> done)
  function findNext() {
    next = null;
    for (let t = 0; t < data.length; t++) {
      const i = order[(pos + t) % data.length], p = data[i];
      if (p[2] * score(p) <= 0) { next = i; pos = (pos + t) % data.length; return; }
    }
    done = true;
  }
  function step() {
    if (done || next === null) return false;
    const p = data[next];
    a = [a[0] + p[2] * p[0], a[1] + p[2] * p[1]]; a0 += p[2];
    k++; history.push(next); record();
    pos = (pos + 1) % data.length;
    findNext(); draw();
    if (k > 500) { done = true; draw(); return false; }
    return !done;
  }
  function draw() {
    plot.clear();
    if (a[0] || a[1] || a0) plot.field((x, y) => (a[0] * x + a[1] * y + a0 > 0 ? alpha(C.base, .12) : null), 5);
    plot.axes({ origin: true });
    if (a[0] || a[1]) {
      plot.hyperplane(a, a0, { color: C.black, width: 2.5 });
      plot.arrow([0, 0], [a[0] / Math.max(1, Math.hypot(...a)) * 1.2, a[1] / Math.max(1, Math.hypot(...a)) * 1.2], { color: C.blue, label: 'α (direction)' });
    }
    data.forEach((p, i) => plot.point(p[0], p[1], { color: p[2] > 0 ? C.base : C.orange, shape: p[2] > 0 ? 'o' : 's', ring: i === next && !done ? C.red : null }));
    plot.tag(plot.xlim[0], plot.ylim[1], `k = ${k}:  α₀ = ${fmt(a0)},  α = (${fmt(a[0])}, ${fmt(a[1])})`, { baseline: 'top', size: 12 });
    const kx = Math.max(k, 5);
    errT.update([{ values: errs, color: C.red }], { mark: k, xlim: [0, kx], ylim: [0, Math.max(data.length, 1) * 1.25] });
    errT.plot.tag(kx, Math.max(data.length, 1) * 1.25, `${errs[errs.length - 1]} of ${data.length} wrong`, { align: 'right', baseline: 'top', color: C.red });
    const dTop = Math.max(1, ...Ds) * 1.3;
    crit.update([{ values: Ds, color: C.blue }], { mark: k, xlim: [0, kx], ylim: [0, dTop] });
    crit.plot.tag(kx, dTop, `D = ${fmt(Ds[Ds.length - 1])}`, { align: 'right', baseline: 'top', color: C.blue });
    ui.readout.textContent = done ? (k > 500 ? 'stopped after 500 updates -- probably not linearly separable' : `all ${data.length} samples correct: D = 0, the algorithm stops`) : `next update on sample ${next + 1}`;
  }
  const anim = PR.animator(step, 450);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  button(ui.controls, 'Shuffle visiting order', () => { anim.stop(); const r = rng(++seed); order = r.shuffle(data.map((_, i) => i)); reset(); });
  const cls = select(ui.controls, 'add class', [['1', 'y = +1 (blue)'], ['-1', 'y = -1 (orange)']], '1');
  button(ui.controls, 'Slide data set', () => { anim.stop(); data = SLIDE.map((p) => [...p]); order = data.map((_, i) => i); reset(); });
  button(ui.controls, 'Clear', () => { anim.stop(); data = []; order = []; reset(); });
  plot.onClick((x, y) => { anim.stop(); data.push([+x.toFixed(2), +y.toFixed(2), +cls.get()]); order.push(data.length - 1); reset(); });
  reset();
}
