// Universal approximation from steps and bumps (Geek Breaks "Universal approximation (1/3)-(3/3)").
// f^(x) = sum_j c_j g(w_j (x - b_j)) with one hidden layer of sigmoids and a linear output.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, fmt, sigmoid, linspace } = PR;
  const ui = layout(el, {
    title: 'One hidden layer: steps, bumps, any shape',
    caption: 'View “two steps”: the gray curves are g(w(x − l)) and g(w(x − r)), blue is their difference (a bump). ' +
      'View “K bumps”: the dashed target is approximated by K bumps (2K hidden sigmoid units), each as high as the target at ' +
      'the center of its interval; the steepness is w = c·K.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [0, 1], ylim: [-1.3, 1.4], xlabel: 'x', ylabel: 'f̂(x)' });
  const view = select(ui.controls, 'view', [['bump', 'two steps → one bump'], ['many', 'K bumps → any shape']], 'many', draw); view.set('many');
  const g1 = PR.h('span', { class: 'pr-group' }), g2 = PR.h('span', { class: 'pr-group' });
  ui.controls.append(g1, g2);
  const w = slider(g1, 'steepness w', { min: 1, max: 150, step: 1, value: 10 }, draw);
  const l = slider(g1, 'l', { min: 0, max: 1, step: 0.01, value: 0.3 }, draw);
  const r = slider(g1, 'r', { min: 0, max: 1, step: 0.01, value: 0.6 }, draw);
  const target = select(g2, 'target', [['sin', 'sin(2πx)'], ['abs', '2|x − 0.5|'], ['step', 'step at 0.5'], ['sq', '(2x − 1)²']], 'sin', draw); target.set('sin');
  const K = slider(g2, 'K bumps', { min: 1, max: 48, step: 1, value: 6 }, draw);
  const c = slider(g2, 'c (w = c·K)', { min: 0.5, max: 20, step: 0.5, value: 5 }, draw);
  const showB = checkbox(g2, 'show single bumps', false, draw);
  const T = { sin: (x) => Math.sin(2 * Math.PI * x), abs: (x) => 2 * Math.abs(x - 0.5), step: (x) => (x > 0.5 ? 1 : 0), sq: (x) => (2 * x - 1) ** 2 };
  const grid = linspace(0, 1, 2001);
  function draw() {
    const many = view.get() === 'many';
    g1.style.display = many ? 'none' : 'contents';
    g2.style.display = many ? 'contents' : 'none';
    plot.clear().axes({ origin: true });
    if (!many) {
      const s1 = (x) => sigmoid(w.get() * (x - l.get())), s2 = (x) => sigmoid(w.get() * (x - r.get()));
      plot.fn(s1, { color: C.gray, width: 1.5, dash: [6, 4] });
      plot.fn(s2, { color: C.gray, width: 1.5, dash: [2, 3] });
      plot.fn((x) => s1(x) - s2(x), { color: C.base, width: 3 });
      const mid = (l.get() + r.get()) / 2, peak = s1(mid) - s2(mid);
      ui.readout.textContent = `w = ${w.get()}, l = ${fmt(l.get())}, r = ${fmt(r.get())}:  bump height at the center ${fmt(peak, 3)}` +
        (peak < 0.95 ? '  (soft edges -- increase w for a cleaner box)' : '');
      return;
    }
    const k = K.get(), ww = c.get() * k, f = T[target.get()];
    const h = Array.from({ length: k }, (_, j) => f((j + 0.5) / k));
    const bump = (x, j) => sigmoid(ww * (x - j / k)) - sigmoid(ww * (x - (j + 1) / k));
    const fhat = (x) => h.reduce((s, hj, j) => s + hj * bump(x, j), 0);
    if (showB.get()) for (let j = 0; j < k; j++) plot.fn((x) => h[j] * bump(x, j), { color: C.light, width: 1 }, 200);
    plot.fn(f, { color: C.gray, width: 2, dash: [6, 4] });
    plot.fn(fhat, { color: C.base, width: 3 }, 600);
    let err = 0;
    for (const x of grid) err = Math.max(err, Math.abs(f(x) - fhat(x)));
    ui.readout.textContent = `K = ${k} bumps = ${2 * k} hidden units, w = ${fmt(ww)}:  largest error on [0, 1] = ${fmt(err, 3)}`;
  }
  draw();
}
