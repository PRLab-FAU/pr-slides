// Backpropagation by hand (slides "Backpropagation Algorithm" ... "Backpropagation by Hand").
// 2-2-1 network, sigmoid units, zero biases, MSE error 1/2 (t - y)^2; forward pass, sensitivities, updates.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, sigmoid, trace, bars, column } = PR;
  const ui = layout(el, {
    title: 'One forward and one backward pass',
    caption: 'Blue numbers above the units: outputs y (forward pass). Orange numbers below: sensitivities δ (backward pass). ' +
      'Edge labels: weights; the green numbers in brackets are the updates Δw = η δⱼ yᵢ. Biases are fixed at 0 as on the slide. ' +
      'Press “Apply update” repeatedly to train on this one sample. Right: the error ε = ½(t − y)² after each update ' +
      '(restarts when x or t changes) and the size of the six updates |Δw|.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-0.7, 4.9], ylim: [-1.9, 2.3], margin: 8 });
  const col = column(ui.stage);
  const errT = trace(col, { width: 300, height: 150, xlabel: 'updates', ylabel: 'ε' });
  const upd = bars(col, { width: 300, height: 150, ylabel: '|Δw|', format: (v) => (v < 5e-5 ? '0' : v.toFixed(4)) });
  const restart = () => { hist = []; draw(); };   // new sample or target: start a new error curve
  const x1 = slider(ui.controls, 'x₁', { min: -2, max: 2, step: 0.1, value: 1 }, restart);
  const x2 = slider(ui.controls, 'x₂', { min: -2, max: 2, step: 0.1, value: 0 }, restart);
  const t = slider(ui.controls, 'target t', { min: 0, max: 1, step: 0.05, value: 1 }, restart);
  const eta = slider(ui.controls, 'η', { min: 0.1, max: 10, step: 0.1, value: 1 }, draw);
  const W0 = [[0.5, -0.5], [0.5, 0.5]], V0 = [1, -1];   // W[i][j]: input i -> hidden j; V[j]: hidden j -> output
  let W, V, k, hist = [];
  function reset() { W = W0.map((r) => [...r]); V = [...V0]; k = 0; hist = []; draw(); }
  function pass() {
    const x = [x1.get(), x2.get()];
    const net1 = [0, 1].map((j) => x[0] * W[0][j] + x[1] * W[1][j]), y1 = net1.map(sigmoid);
    const net2 = y1[0] * V[0] + y1[1] * V[1], y2 = sigmoid(net2);
    const d2 = (t.get() - y2) * y2 * (1 - y2);                           // delta^(2) = (t - y) f'(net)
    const d1 = [0, 1].map((j) => y1[j] * (1 - y1[j]) * V[j] * d2);      // delta_j^(1) = f'(net_j) w_j1 delta^(2)
    const dV = y1.map((y) => eta.get() * d2 * y), dW = x.map((xi) => d1.map((d) => eta.get() * d * xi));
    return { x, net1, y1, net2, y2, d2, d1, dV, dW, err: 0.5 * (t.get() - y2) ** 2 };
  }
  const f4 = (v) => (Math.abs(v) < 5e-5 ? '0' : v.toFixed(4));
  function draw() {
    const p = pass(), c = plot.ctx;
    plot.clear();
    const N = { x: [[0, 1.2], [0, -0.6]], h: [[2, 1.2], [2, -0.6]], o: [4, 0.3] };
    const edge = (a, b, w, dw, pos = 0.3) => {
      plot.line([a, b], { color: C.gray, width: 1.2 + Math.min(3, Math.abs(w) * 1.5) });
      const m = [a[0] + (b[0] - a[0]) * pos, a[1] + (b[1] - a[1]) * pos];
      c.save(); c.fillStyle = 'rgba(255,255,255,.85)'; c.fillRect(plot.X(m[0]) - 30, plot.Y(m[1]) - 9, 60, 18); c.restore();
      plot.text(m[0], m[1] + 0.05, f4(w), { align: 'center', size: 11 });
      plot.text(m[0], m[1] - 0.22, `(${dw >= 0 ? '+' : ''}${f4(dw)})`, { align: 'center', size: 10, color: C.darkgreen });
    };
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) edge(N.x[i], N.h[j], W[i][j], p.dW[i][j], i === j ? 0.5 : 0.25);
    for (let j = 0; j < 2; j++) edge(N.h[j], N.o, V[j], p.dV[j], 0.5);
    const node = (q, lab) => { plot.point(q[0], q[1], { color: '#fff', r: 17 }); plot.point(q[0], q[1], { color: C.blue, shape: 'ring', r: 17 }); plot.text(q[0], q[1], lab, { align: 'center', size: 12 }); };
    node(N.x[0], 'x₁'); node(N.x[1], 'x₂'); node(N.h[0], 'y₁⁽¹⁾'); node(N.h[1], 'y₂⁽¹⁾'); node(N.o, 'y⁽²⁾');
    plot.text(0, 1.75, f4(p.x[0]), { align: 'center', color: C.base });
    plot.text(0, -1.15, f4(p.x[1]), { align: 'center', color: C.base });
    for (let j = 0; j < 2; j++) {
      plot.text(2, N.h[j][1] + 0.55, f4(p.y1[j]), { align: 'center', color: C.base });
      plot.text(2, N.h[j][1] - 0.55, `δ = ${f4(p.d1[j])}`, { align: 'center', color: C.orange });
    }
    plot.text(4, 0.85, f4(p.y2), { align: 'center', color: C.base });
    plot.text(4, -0.25, `δ = ${f4(p.d2)}`, { align: 'center', color: C.orange });
    plot.text(4, 1.25, `t = ${t.get()}`, { align: 'center' });
    plot.tag(4.85, -1.85, `ε = ½(t − y)² = ${p.err.toExponential(3)}`, { align: 'right', baseline: 'bottom' });
    // error per update and the size of the six updates of the next step
    const vals = [...hist, p.err];
    errT.update([{ values: vals, color: C.blue }], { xlim: [0, Math.max(10, vals.length - 1)], ylim: [0, Math.max(1e-6, ...vals) * 1.3] });
    errT.plot.tag(errT.plot.xlim[1], errT.plot.ylim[1], `ε = ${p.err.toExponential(2)}`, { align: 'right', baseline: 'top', size: 10 });
    upd.update([['w₁₁', p.dW[0][0]], ['w₁₂', p.dW[0][1]], ['w₂₁', p.dW[1][0]], ['w₂₂', p.dW[1][1]], ['v₁', p.dV[0]], ['v₂', p.dV[1]]]
      .map(([label, v]) => ({ label, value: Math.abs(v), color: C.darkgreen })));
    ui.readout.textContent = `updates applied: ${k};  net⁽¹⁾ = (${f4(p.net1[0])}, ${f4(p.net1[1])}), net⁽²⁾ = ${f4(p.net2)}`;
  }
  button(ui.controls, 'Apply update', () => {
    const p = pass();
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) W[i][j] += p.dW[i][j];
    for (let j = 0; j < 2; j++) V[j] += p.dV[j];
    hist.push(p.err); k++; draw();
  });
  button(ui.controls, 'Reset weights', () => { x1.set(1); x2.set(0); t.set(1); eta.set(1); reset(); });
  reset();
}
