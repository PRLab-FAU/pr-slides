// k-nearest-neighbour classifier (programming exercise "Pattern Recognition Toolbox"): fit = store the samples,
// predict = majority vote of the k closest training samples, evaluated for every pixel of the plot.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, select, button, alpha, rng } = PR;
  const ui = layout(el, {
    title: 'k-nearest-neighbour classification: fit and predict',
    caption: 'fit(X, y) only stores the training samples. predict(X) is called for every pixel: it takes the k closest ' +
      'training samples and returns the majority class (ties: the closest one wins). Click to add a sample of the selected ' +
      'class, drag samples to move them.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 380, xlim: [-3, 3.5], ylim: [-2.2, 3.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  // the six training samples of the exercise (labels 0, 0, 2, 2, 5, 5 -> classes 0, 1, 2)
  const EX = [[-1.66, 0.73, 0], [-0.75, 1.21, 0], [-1.36, -0.85, 1], [0.67, -0.43, 1], [0.93, 1.0, 2], [1.91, 3.05, 2]];
  let X = EX.map((p) => [...p]);
  const ks = slider(ui.controls, 'k', { min: 1, max: 15, step: 2, value: 1, format: (v) => v.toFixed(0) }, draw);
  const metric = select(ui.controls, 'distance', [['2', 'Euclidean (L2)'], ['1', 'Manhattan (L1)'], ['inf', 'maximum (L∞)']], '2', draw);
  const cls = select(ui.controls, 'add class', [['0', 'class 0 (blue)'], ['1', 'class 1 (orange)'], ['2', 'class 2 (green)']], '0');
  button(ui.controls, 'Exercise data', () => { X = EX.map((p) => [...p]); redrag(); draw(); });
  button(ui.controls, 'Noisy blobs (60 samples)', () => {
    const r = rng(3); X = [];
    const mus = [[-1.2, 0.4], [0.6, -0.6], [1.0, 1.8]];
    for (let c = 0; c < 3; c++) for (let i = 0; i < 20; i++) { const p = r.gauss2(mus[c], [[0.55, 0], [0, 0.55]]); X.push([p[0], p[1], c]); }
    redrag(); draw();
  });
  function dist(a, b) {
    const dx = Math.abs(a[0] - b[0]), dy = Math.abs(a[1] - b[1]), m = metric.get();
    return m === '1' ? dx + dy : m === 'inf' ? Math.max(dx, dy) : Math.hypot(dx, dy);
  }
  function predict(x) {
    const k = Math.min(ks.get(), X.length);
    const nn = X.map((p) => [dist(x, p), p[2]]).sort((a, b) => a[0] - b[0]).slice(0, k);
    const votes = [0, 0, 0];
    for (const [, c] of nn) votes[c]++;
    const best = Math.max(...votes);
    return nn.find(([, c]) => votes[c] === best)[1];   // tie: the closest of the tied classes
  }
  function redrag() {
    plot.draggables = [];
    X.forEach((p) => plot.draggable(() => [p[0], p[1]], (u, v) => { p[0] = u; p[1] = v; draw(); }));
  }
  function draw() {
    plot.clear();
    if (X.length) plot.field((x, y) => alpha(CLASS[[0, 1, 2][predict([x, y])]], 0.22), 5);
    plot.axes();
    for (const p of X) plot.point(p[0], p[1], { color: CLASS[p[2]], shape: ['o', 's', 'o'][p[2]], r: 6 });
    // training error with leave-one-out
    let loo = 0;
    for (let i = 0; i < X.length; i++) {
      const keep = X; X = X.filter((_, j) => j !== i);
      if (X.length && predict(keep[i]) !== keep[i][2]) loo++;
      X = keep;
    }
    ui.readout.textContent = `${X.length} training samples, k = ${Math.min(ks.get(), X.length)};  leave-one-out errors: ${loo} of ${X.length}`;
  }
  plot.onClick((x, y) => { X.push([x, y, +cls.get()]); redrag(); draw(); });
  redrag(); draw();
}
