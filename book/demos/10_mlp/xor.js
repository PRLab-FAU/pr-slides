// XOR with two hidden units (slide "Why Hidden Layers? XOR").
// Hidden units y1 = f(x1 + x2 - b1) (OR), y2 = f(x1 + x2 - b2) (AND), output f(y1 - y2 - b3).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha, sigmoid } = PR;
  const ui = layout(el, {
    title: 'XOR: one hidden layer makes it linearly separable',
    caption: 'Left: input space with the two hidden-unit lines (blue: OR unit, green: AND unit) and the decision regions of the ' +
      'whole network. Right: the same four samples in the hidden space (y₁, y₂) with the output line y₁ − y₂ = b₃. ' +
      'Blue dots: class 1 (output 0), orange squares: class 2 (output 1). Move the biases or switch to a sigmoid activation.',
  });
  const left = new Plot(ui.stage, { width: 320, height: 320, xlim: [-0.5, 1.5], ylim: [-0.5, 1.5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const right = new Plot(ui.stage, { width: 320, height: 320, xlim: [-0.3, 1.3], ylim: [-0.3, 1.3], equal: true, xlabel: 'y₁⁽¹⁾', ylabel: 'y₂⁽¹⁾' });
  const act = select(ui.controls, 'activation f', [['step', 'step'], ['sigmoid', 'sigmoid g(s·net)']], 'step', draw); act.set('step');
  const s = slider(ui.controls, 'steepness s', { min: 1, max: 30, step: 1, value: 10 }, draw);
  const b1 = slider(ui.controls, 'b₁ (OR)', { min: -0.5, max: 2.5, step: 0.05, value: 0.5 }, draw);
  const b2 = slider(ui.controls, 'b₂ (AND)', { min: -0.5, max: 2.5, step: 0.05, value: 1.5 }, draw);
  const b3 = slider(ui.controls, 'b₃ (output)', { min: -1, max: 1.5, step: 0.05, value: 0.5 }, draw);
  const X = [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]];     // x1, x2, XOR target
  const f = (z) => (act.get() === 'step' ? (z > 0 ? 1 : 0) : sigmoid(s.get() * z));
  const hidden = (x1, x2) => [f(x1 + x2 - b1.get()), f(x1 + x2 - b2.get())];
  const out = (h) => f(h[0] - h[1] - b3.get());
  function draw() {
    s.el.style.display = act.get() === 'step' ? 'none' : '';
    left.clear();
    left.field((x, y) => alpha(out(hidden(x, y)) > 0.5 ? C.orange : C.base, 0.18), 5);
    left.axes();
    left.hyperplane([1, 1], -b1.get(), { color: C.blue, width: 2 });
    left.hyperplane([1, 1], -b2.get(), { color: C.green, width: 2 });
    right.clear();
    right.field((y1, y2) => alpha(f(y1 - y2 - b3.get()) > 0.5 ? C.orange : C.base, 0.18), 5);
    right.axes();
    right.hyperplane([1, -1], -b3.get(), { color: C.black, width: 2 });
    let correct = 0;
    const rows = [];
    for (const [x1, x2, t] of X) {
      const h = hidden(x1, x2), o = out(h), ok = (o > 0.5 ? 1 : 0) === t;
      correct += ok;
      const sty = { color: t ? C.orange : C.base, shape: t ? 's' : 'o', r: 6, ring: ok ? null : C.red };
      left.point(x1, x2, sty);
      right.point(h[0], h[1], sty);
      rows.push(`(${x1},${x2}) → (${fmt(h[0], 2)}, ${fmt(h[1], 2)}) → ${fmt(o, 2)}`);
    }
    ui.readout.textContent = rows.join(';  ') + `  --  ${correct}/4 correct` + (correct === 4 ? '' : ' (red ring: wrong)');
  }
  draw();
}
