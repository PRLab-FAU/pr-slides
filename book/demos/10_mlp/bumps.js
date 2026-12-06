// Universal approximation from steps and bumps (Geek Breaks "Universal approximation (1/3)-(3/3)").
// f^(x) = sum_j c_j g(w_j (x - b_j)) with one hidden layer of sigmoids and a linear output.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, fmt, sigmoid, linspace, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'One hidden layer: steps, bumps, any shape',
    caption: 'View “two steps”: the gray curves are g(w(x − l)) and g(w(x − r)), blue is their difference (a bump). ' +
      'View “K bumps”: the dashed target is approximated by K bumps (2K hidden sigmoid units), each as high as the target at ' +
      'the center of its interval; the steepness is w = c·K. Red: the error between target and approximation. Right: the ' +
      'bump height against w (two steps) or the largest error against K (K bumps); the dashed line marks the current value.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [0, 1], ylim: [-1.3, 1.4], xlabel: 'x', ylabel: 'f̂(x)' });
  const side = trace(column(ui.stage), { width: 300, height: 190, xlabel: 'w', ylabel: 'bump height' });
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
  let cacheKey = null, curve = [];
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
      plot.point(mid, peak, { color: C.base, r: 4 });
      plot.tag(mid, peak + 0.08, `height ${fmt(peak, 3)}`, { align: 'center', baseline: 'bottom' });
      // bump height at the center against the steepness w
      const hw = (ww) => sigmoid(ww * (mid - l.get())) - sigmoid(ww * (mid - r.get()));
      side.plot.xlabel = 'w'; side.plot.ylabel = 'bump height';
      side.update([{ points: linspace(1, 150, 150).map((ww) => [ww, hw(ww)]), color: C.base }], { mark: w.get(), xlim: [0, 150], ylim: [Math.min(0, hw(1)) - 0.05, 1.15] });
      side.plot.line([[0, 0.95], [150, 0.95]], { color: C.gray, width: 1, dash: [2, 3] });
      side.plot.tag(150, 0.93, '0.95', { align: 'right', baseline: 'top', color: C.gray, size: 10 });
      ui.readout.textContent = peak < 0.95 ? 'soft edges -- increase w for a cleaner box' : '';
      return;
    }
    const k = K.get(), ww = c.get() * k, f = T[target.get()];
    const h = Array.from({ length: k }, (_, j) => f((j + 0.5) / k));
    const bump = (x, j) => sigmoid(ww * (x - j / k)) - sigmoid(ww * (x - (j + 1) / k));
    const fhat = (x) => h.reduce((s, hj, j) => s + hj * bump(x, j), 0);
    // error area between the target and the approximation (filled strips on a grid of 300 points)
    const xs = linspace(0, 1, 301), fh = xs.map(fhat);
    for (let i = 0; i < 300; i++) plot.line([[xs[i], f(xs[i])], [xs[i + 1], f(xs[i + 1])], [xs[i + 1], fh[i + 1]], [xs[i], fh[i]]], { color: C.red, width: 0, fill: alpha(C.red, 0.3) });
    if (showB.get()) for (let j = 0; j < k; j++) plot.fn((x) => h[j] * bump(x, j), { color: C.light, width: 1 }, 200);
    plot.fn(f, { color: C.gray, width: 2, dash: [6, 4] });
    plot.fn(fhat, { color: C.base, width: 3 }, 600);
    let err = 0, xe = 0;
    for (const x of grid) { const e = Math.abs(f(x) - fhat(x)); if (e > err) { err = e; xe = x; } }
    plot.line([[xe, f(xe)], [xe, fhat(xe)]], { color: C.red, width: 2 });
    plot.tag(1, -1.25, `largest error ${fmt(err, 3)} at x = ${fmt(xe, 2)}`, { align: 'right', baseline: 'bottom', color: C.red });
    // largest error against K for this target and c (cached: depends only on the target and c)
    const key = target.get() + '|' + c.get();
    if (key !== cacheKey) {
      cacheKey = key;
      const xg = linspace(0, 1, 401), fg = xg.map(f);
      curve = [];
      for (let kk = 1; kk <= 48; kk++) {
        const w2 = c.get() * kk, hh = Array.from({ length: kk }, (_, j) => f((j + 0.5) / kk));
        const sg = Array.from({ length: kk + 1 }, (_, j) => xg.map((x) => sigmoid(w2 * (x - j / kk))));
        let e = 0;
        xg.forEach((x, i) => { let v = 0; for (let j = 0; j < kk; j++) v += hh[j] * (sg[j][i] - sg[j + 1][i]); e = Math.max(e, Math.abs(fg[i] - v)); });
        curve.push([kk, e]);
      }
    }
    side.plot.xlabel = 'K'; side.plot.ylabel = 'largest error';
    side.update([{ points: curve, color: C.red }], { mark: k, xlim: [0, 48] });
    side.plot.point(k, curve[k - 1][1], { color: C.red, r: 4 });
    side.plot.tag(48, side.plot.ylim[1], `K = ${k}: ${fmt(err, 3)}`, { align: 'right', baseline: 'top', size: 10 });
    ui.readout.textContent = `K = ${k} bumps = ${2 * k} hidden units, w = ${fmt(ww)}`;
  }
  draw();
}
