// Perceptron learning step by step (slides: "Perceptron Learning at Work", "Remarks on Perceptron Learning").
// Click to add samples, step through the updates, change the visiting order and see a different final line.
export function mount(el, PR) {
  const { C, Plot, layout, button, select, checkbox, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Perceptron learning, one update at a time',
    caption: 'Blue dots: class y = +1, orange squares: y = -1. Shaded: the half-plane where α^T x + α₀ > 0. ' +
      'A red ring marks the sample that triggers the next update. Click into the plot to add a sample of the selected class.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 360, xlim: [-2.5, 2.5], ylim: [-2.2, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  // the data set of the slide "Perceptron Learning at Work"
  const SLIDE = [[1, 0, 1], [1, .5, 1], [1.5, -.5, 1], [1.5, 2, 1], [2, -1.5, 1], [0, 2, 1],
    [-1, 1, -1], [.5, -1.5, -1], [-1.5, 1, -1], [-1, .5, -1], [-1, 0, -1], [0, -.5, -1]];
  let data = SLIDE.map((p) => [...p]);
  let order = data.map((_, i) => i), pos = 0, a0 = 0, a = [0, 0], k = 0, history = [], next = null, done = false, seed = 1;

  function reset() { a0 = 0; a = [0, 0]; k = 0; pos = 0; history = []; done = false; findNext(); draw(); }
  const score = (p) => a[0] * p[0] + a[1] * p[1] + a0;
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
    k++; history.push(next);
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
    const status = done ? (k > 500 ? 'stopped after 500 updates -- the data are probably not linearly separable' : `all ${data.length} samples correct: D = 0, the algorithm stops`) : `next update on sample ${next + 1}`;
    ui.readout.textContent = `k = ${k} updates,  α₀ = ${fmt(a0)},  α = (${fmt(a[0])}, ${fmt(a[1])})  --  ${status}`;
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
