// A small MLP trained by backpropagation on 2-D data (slides "Backpropagation Algorithm" ... "Backpropagation Algorithm (cont.)").
// 2 inputs -> H hidden units (sigmoid / tanh / ReLU) -> 1 sigmoid output; MSE error; full-batch gradient descent.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha, sigmoid, trace, column } = PR;
  const ui = layout(el, {
    title: 'Training an MLP with backpropagation',
    caption: 'Blue dots: class 1 (target t = 1), orange squares: class 2 (t = 0). Shading: the network output y⁽²⁾ (blue where ' +
      'y⁽²⁾ > 0.5), black: the decision boundary y⁽²⁾ = 0.5, red rings: misclassified samples. Right: the mean squared error ' +
      'and the number of misclassified training samples per epoch. Each epoch is one gradient step Δw = −η ∂ε/∂w on the ' +
      'average error over all samples.',
  });
  const plot = new Plot(ui.stage, { width: 380, height: 340, xlim: [-2.2, 2.2], ylim: [-2.2, 2.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const lossT = trace(col, { width: 300, height: 165, xlabel: 'epoch', ylabel: 'ε_MSE' });
  const wrongT = trace(col, { width: 300, height: 165, xlabel: 'epoch', ylabel: 'training errors' });
  const data = select(ui.controls, 'data', [['xor', 'XOR blobs'], ['circle', 'circle'], ['moons', 'two moons'], ['lin', 'linear']], 'xor', () => { makeData(); init(); }); data.set('xor');
  const actSel = select(ui.controls, 'hidden activation', [['sigmoid', 'sigmoid'], ['tanh', 'tanh'], ['relu', 'ReLU']], 'tanh', () => init()); actSel.set('tanh');
  const Hs = slider(ui.controls, 'hidden units M⁽¹⁾', { min: 1, max: 12, step: 1, value: 4 }, () => init());
  const eta = slider(ui.controls, 'η', { min: 0.05, max: 5, step: 0.05, value: 1 }, () => {});
  const ACT = {
    sigmoid: [sigmoid, (y) => y * (1 - y)],          // derivative written with the output y = f(net)
    tanh: [Math.tanh, (y) => 1 - y * y],
    relu: [(z) => Math.max(0, z), (y) => (y > 0 ? 1 : 0)],
  };
  let X = [], seed = 1, W, b, V, c, epoch, hist, whist;
  function makeData() {
    const r = rng(7), d = data.get();
    X = [];
    for (let i = 0; i < 120; i++) {
      let p, t;
      if (d === 'xor') { const q = r.int(4), sx = q & 1 ? 1 : -1, sy = q & 2 ? 1 : -1; p = [sx + r.normal(0, 0.35), sy + r.normal(0, 0.35)]; t = sx * sy > 0 ? 1 : 0; }
      else if (d === 'circle') { t = i % 2; const rad = t ? r.uniform(0, 0.9) : r.uniform(1.3, 2), a = r.uniform(0, 2 * Math.PI); p = [rad * Math.cos(a), rad * Math.sin(a)]; }
      else if (d === 'moons') { t = i % 2; const a = r.uniform(0, Math.PI); p = t ? [Math.cos(a) - 0.5, Math.sin(a) - 0.25] : [1 - Math.cos(a) - 0.5, 0.25 - Math.sin(a)]; p = [1.3 * p[0] + r.normal(0, 0.1), 1.3 * p[1] + r.normal(0, 0.1)]; }
      else { t = i % 2; p = t ? [r.normal(-0.8, 0.5), r.normal(0.6, 0.5)] : [r.normal(0.8, 0.5), r.normal(-0.6, 0.5)]; }
      X.push([p[0], p[1], t]);
    }
  }
  function init() {
    const r = rng(seed), H = Hs.get();
    W = Array.from({ length: H }, () => [r.normal(0, 1), r.normal(0, 1)]); b = Array.from({ length: H }, () => r.normal(0, 0.5));
    V = Array.from({ length: H }, () => r.normal(0, 1 / Math.sqrt(H))); c = 0;
    epoch = 0; hist = [loss()]; whist = [errors()]; draw();
  }
  // forward pass (net = sum w y - w_0, written here with a bias +b)
  function forward(x1, x2) {
    const f = ACT[actSel.get()][0], h = W.map((w, j) => f(w[0] * x1 + w[1] * x2 + b[j]));
    return [h, sigmoid(h.reduce((s, hj, j) => s + hj * V[j], c))];
  }
  function errors() { return X.reduce((s, p) => s + ((forward(p[0], p[1])[1] > 0.5 ? 1 : 0) !== p[2] ? 1 : 0), 0); }
  function loss() { return X.reduce((s, p) => s + 0.5 * (p[2] - forward(p[0], p[1])[1]) ** 2, 0) / X.length; }
  function epochStep() {
    const H = W.length, dfh = ACT[actSel.get()][1];
    const gW = W.map(() => [0, 0]), gb = new Array(H).fill(0), gV = new Array(H).fill(0);
    let gc = 0;
    for (const [x1, x2, t] of X) {
      const [h, y] = forward(x1, x2);
      const d2 = (t - y) * y * (1 - y);                         // output sensitivity
      for (let j = 0; j < H; j++) {
        const d1 = dfh(h[j]) * V[j] * d2;                       // hidden sensitivity, recursion
        gV[j] += d2 * h[j]; gW[j][0] += d1 * x1; gW[j][1] += d1 * x2; gb[j] += d1;
      }
      gc += d2;
    }
    const e = eta.get() / X.length;
    for (let j = 0; j < H; j++) { V[j] += e * gV[j]; W[j][0] += e * gW[j][0]; W[j][1] += e * gW[j][1]; b[j] += e * gb[j]; }
    c += e * gc; epoch++;
    hist.push(loss()); whist.push(errors());
  }
  function draw() {
    plot.clear();
    plot.field((x, y) => { const o = forward(x, y)[1]; return alpha(o > 0.5 ? C.base : C.orange, 0.08 + 0.3 * Math.abs(o - 0.5)); }, 6);
    plot.axes();
    plot.contour((x, y) => forward(x, y)[1], 0.5, { color: C.black, width: 2, n: 60 });
    let wrong = 0;
    for (const [x1, x2, t] of X) {
      const ok = (forward(x1, x2)[1] > 0.5 ? 1 : 0) === t;
      if (!ok) wrong++;
      plot.point(x1, x2, { color: t ? C.base : C.orange, shape: t ? 'o' : 's', r: 4, ring: ok ? null : C.red });
    }
    const n = Math.max(100, hist.length - 1);
    lossT.update([{ values: hist, color: C.blue }], { xlim: [0, n], ylim: [0, Math.max(0.05, Math.max(...hist) * 1.25)] });
    lossT.plot.tag(n, lossT.plot.ylim[1], `ε = ${fmt(hist[hist.length - 1], 4)}`, { align: 'right', baseline: 'top', size: 10 });
    wrongT.update([{ values: whist, color: C.red }], { xlim: [0, n], ylim: [0, Math.max(10, Math.max(...whist) * 1.25)] });
    wrongT.plot.tag(n, wrongT.plot.ylim[1], `${wrong}/${X.length} wrong`, { align: 'right', baseline: 'top', size: 10 });
    ui.readout.textContent = `epoch ${epoch};  ${W.length} hidden unit${W.length > 1 ? 's' : ''} = ${4 * W.length + 1} weights and biases`;
  }
  const anim = PR.animator(() => { for (let i = 0; i < 10; i++) epochStep(); draw(); return epoch < 20000; }, 60);
  button(ui.controls, 'Step (10 epochs)', () => { anim.stop(); for (let i = 0; i < 10; i++) epochStep(); draw(); });
  button(ui.controls, 'Run / Pause', () => (anim.running ? anim.stop() : anim.start()));
  button(ui.controls, 'New initialization', () => { anim.stop(); seed++; init(); });
  makeData(); init();
}
