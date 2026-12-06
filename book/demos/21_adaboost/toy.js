// AdaBoost on the toy example (slides "AdaBoost", "AdaBoost on a Toy Example", "Exponential Loss (cont.)" -- the
// staircase f_3): m = 10 points x = 1..10, labels + + + − − − + + − −, decision stumps. Each round: best stump for the
// weights, err_t, α_t = log((1 − err_t)/err_t), misclassified weights × e^α_t, normalize.
export function mount(el, PR) {
  const { C, Plot, layout, button, fmt, alpha, column, bars, trace } = PR;
  const ui = layout(el, {
    title: 'AdaBoost with decision stumps, one round at a time',
    caption: 'Top: bar height = current weight w_i of each sample (blue +1, orange −1), black line: the best stump for these ' +
      'weights (the arrow marks its +1 side), red rings: the samples it misclassifies. Bottom: the additive model ' +
      'f_t(x) = Σ β_s G_s(x) with β = α/2; shaded: sign of f_t. Right: α_t of the stumps chosen so far (below: the stump ' +
      'and its weighted error err_t; the last four rounds) and the training errors of f_t after every round. ' +
      'Click a bar to flip the label of that sample.',
  });
  const left = column(ui.stage), right = column(ui.stage);
  const W = new Plot(left, { width: 460, height: 210, xlim: [0.3, 10.7], ylim: [-0.07, 0.42], xlabel: 'x', ylabel: 'w_i' });
  const ab = bars(right, { width: 300, height: 220, ylabel: 'α_t', format: (v) => fmt(v, 3) });
  const te = trace(right, { width: 300, height: 190, xlabel: 'round t', ylabel: 'training errors of f_t' });
  const F = new Plot(left, { width: 460, height: 210, xlim: [0.3, 10.7], ylim: [-2.6, 2.6], xlabel: 'x', ylabel: 'f_t(x)' });
  const xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], SLIDE = [1, 1, 1, -1, -1, -1, 1, 1, -1, -1];
  let y = [...SLIDE], w, stumps, next, done;
  const G = (s, x) => (s.side < 0 ? (x < s.th ? 1 : -1) : (x > s.th ? 1 : -1));
  function best() {             // stump with the smallest weighted error (first one wins ties)
    let b = null;
    for (let k = 0; k <= 10; k++) for (const side of [-1, 1]) {
      const s = { th: k + 0.5, side };
      const e = xs.reduce((acc, x, i) => acc + (G(s, x) !== y[i] ? w[i] : 0), 0);
      if (!b || e < b.err - 1e-12) b = { ...s, err: e };
    }
    return b;
  }
  function reset() { w = xs.map(() => 0.1); stumps = []; done = false; next = best(); draw(); }
  const f = (x) => stumps.reduce((s, st) => s + st.alpha / 2 * G(st, x), 0);
  function step() {
    if (done) return false;
    const s = next, err = Math.max(s.err, 1e-12);
    if (s.err >= 0.5 - 1e-12) { done = true; draw(); return false; }
    s.alpha = Math.log((1 - err) / err);
    stumps.push(s);
    w = w.map((wi, i) => wi * (G(s, xs[i]) !== y[i] ? Math.exp(s.alpha) : 1));
    const Z = w.reduce((a, b) => a + b, 0); w = w.map((wi) => wi / Z);
    const errs = xs.filter((x, i) => Math.sign(f(x)) !== y[i]).length;
    if (errs === 0 || stumps.length >= 10 || s.err < 1e-12) done = true;
    next = best(); draw();
    return !done;
  }
  function draw() {
    W.clear().axes({ xticks: xs, yticks: [0, 0.1, 0.2, 0.3, 0.4] });
    xs.forEach((x, i) => {
      const col = y[i] > 0 ? C.base : C.orange;
      W.line([[x - 0.3, 0], [x - 0.3, w[i]], [x + 0.3, w[i]], [x + 0.3, 0]], { color: col, width: 1, fill: alpha(col, .6) });
      W.text(x, -0.04, y[i] > 0 ? '+' : '−', { align: 'center', size: 15, color: col });
      if (!done && G(next, x) !== y[i]) W.point(x, -0.04, { shape: 'ring', r: 8, color: C.red });
    });
    if (!done) {
      W.line([[next.th, 0], [next.th, 0.4]], { color: C.black, width: 2 });
      const dx = next.side < 0 ? -1 : 1;
      W.arrow([next.th, 0.37], [next.th + dx, 0.37], { color: C.blue });
      W.text(next.th + 0.5 * dx, 0.395, 'G = +1', { align: 'center', size: 11, color: C.blue, baseline: 'bottom' });
    }
    F.clear();
    F.field((x) => (stumps.length ? (f(x) > 0 ? alpha(C.base, .15) : alpha(C.orange, .15)) : null), 4);
    F.axes({ xticks: xs, origin: true });
    if (stumps.length) {
      const pts = []; for (let x = 0.3; x <= 10.7; x += 0.01) pts.push([x, f(x)]);
      F.line(pts, { color: C.black, width: 2.5 });
      xs.forEach((x, i) => F.point(x, f(x), { color: y[i] > 0 ? C.base : C.orange, shape: y[i] > 0 ? 'o' : 's', ring: Math.sign(f(x)) !== y[i] ? C.red : null }));
    }
    const errs = xs.filter((x, i) => Math.sign(f(x)) !== y[i]).length;
    // alpha_t per round (the last four) and the training errors after every round
    const t0 = Math.max(0, stumps.length - 4);
    if (stumps.length) {
      ab.update(stumps.slice(t0).map((s, k) => ({ label: `x ${s.side < 0 ? '<' : '>'} ${s.th}`, sub: `t=${t0 + k + 1}, err ${s.err.toFixed(3)}`,
        value: s.alpha, color: C.blue, highlight: t0 + k === stumps.length - 1 })));
    } else {
      ab.plot.setLimits([0, 1], [0, 1]); ab.plot.clear().axes({ xticks: [], yticks: [] });
      ab.plot.text(0.5, 0.5, 'no stump yet', { align: 'center', color: C.gray });
    }
    const curve = [];   // f_0 = 0 decides nothing: all ten samples count as errors
    for (let t = 0; t <= stumps.length; t++) { const ft = (x) => stumps.slice(0, t).reduce((a, st) => a + st.alpha / 2 * G(st, x), 0); curve.push(xs.filter((x, i) => Math.sign(ft(x)) !== y[i]).length); }
    te.update([{ values: curve, color: C.red }], { xlim: [0, Math.max(4, stumps.length)], ylim: [0, 11.5] });
    te.plot.tag(te.plot.xlim[1], 11.3, `${errs} error(s) after ${stumps.length} stump(s)`, { align: 'right', baseline: 'top', size: 10, color: C.red });
    ui.readout.textContent = stumps.length ? (done && errs === 0 ? 'done: all ten samples correct' : done ? 'stopped: no stump better than guessing' : '')
      : 'round 1: all weights 1/m = 0.1';
  }
  W.onClick((x) => { const i = Math.round(x) - 1; if (i >= 0 && i < 10) { y[i] = -y[i]; reset(); } });
  const anim = PR.animator(step, 700);
  button(ui.controls, 'Next round', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  button(ui.controls, 'Slide labels', () => { anim.stop(); y = [...SLIDE]; reset(); });
  reset();
}
