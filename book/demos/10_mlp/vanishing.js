// Vanishing gradients (Geek Breaks "Vanishing gradients (1/3)-(3/3)").
// Random deep network: L layers of n units, no biases, weights N(0, gain * v / n) with v = 1 (sigmoid, tanh) or 2 (ReLU);
// random inputs, random error at the output; size of the sensitivities delta^(l) relative to the output layer.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, checkbox, legend, rng, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'How the sensitivities shrink on the way back',
    caption: 'For every activation: log₁₀ of ‖δ⁽ˡ⁾‖ / ‖δ⁽ᴸ⁾‖ against the layer l (input side left), averaged (geometric mean) over ' +
      'three random networks with 32 units per layer and 48 random inputs. The gain scales the weight variance; gain 1 is the ' +
      'initialization of the slide (1/n, for ReLU 2/n). Lower right: the ratio at layer 1. Right: the average factor ' +
      'per layer (dashed: 1, no change).',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [1, 20], ylim: [-14, 2], xlabel: 'layer l', ylabel: 'log₁₀ ‖δ⁽ˡ⁾‖/‖δ⁽ᴸ⁾‖' });
  const fac = bars(column(ui.stage), { width: 300, height: 200, ylabel: 'factor per layer', format: (v) => '×' + fmt(v, 2) });
  legend(ui.stage, [[C.base, 'sigmoid', '-'], [C.orange, 'tanh', '-'], [C.green, 'ReLU', '-']]);
  const L = slider(ui.controls, 'layers L', { min: 2, max: 30, step: 1, value: 20 }, compute);
  const gain = slider(ui.controls, 'weight gain', { min: 0.25, max: 4, step: 0.05, value: 1 }, compute);
  const resid = checkbox(ui.controls, 'residual connections y⁽ˡ⁾ = y⁽ˡ⁻¹⁾ + f(net)', false, compute);
  const n = 32, m = 48, nets = 3;
  let seed = 1, curves = {};
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const ACT = {
    sigmoid: { f: sig, d: (z) => sig(z) * (1 - sig(z)), v: 1, color: C.base },
    tanh: { f: Math.tanh, d: (z) => 1 - Math.tanh(z) ** 2, v: 1, color: C.orange },
    relu: { f: (z) => Math.max(0, z), d: (z) => (z > 0 ? 1 : 0), v: 2, color: C.green },
  };
  function run(a, r) {
    const LL = L.get(), sd = Math.sqrt(gain.get() * a.v / n), res = resid.get();
    const Ws = Array.from({ length: LL + 1 }, () => Array.from({ length: n }, () => Array.from({ length: n }, () => r.normal(0, sd))));
    // forward: store net^(l) for every sample
    const nets_ = [];
    let Y = Array.from({ length: m }, () => Array.from({ length: n }, () => r.normal()));
    for (let l = 1; l <= LL; l++) {
      const W = Ws[l], N = Y.map((y) => { const z = new Array(n).fill(0); for (let i = 0; i < n; i++) { const yi = y[i]; if (yi) for (let j = 0; j < n; j++) z[j] += yi * W[i][j]; } return z; });
      nets_[l] = N;
      Y = N.map((z, s) => z.map((v, j) => a.f(v) + (res && l > 1 ? Y[s][j] : 0)));
    }
    // backward: g = dE/dy^(l); delta^(l) = f'(net^(l)) * g^(l), g^(l) = sum_k w_jk^(l+1) delta_k^(l+1) (+ g^(l+1) with a skip)
    let g = nets_[LL].map(() => Array.from({ length: n }, () => r.normal()));     // random error at the output
    let D = g.map((e, s) => e.map((v, j) => v * a.d(nets_[LL][s][j])));
    const norm = (M) => Math.sqrt(M.reduce((s, row) => s + row.reduce((t, v) => t + v * v, 0), 0));
    const out = new Array(LL + 1); out[LL] = norm(D);
    for (let l = LL - 1; l >= 1; l--) {
      const W = Ws[l + 1];
      g = D.map((d, s) => { const o = new Array(n); for (let j = 0; j < n; j++) { let t = res ? g[s][j] : 0; const Wj = W[j]; for (let k = 0; k < n; k++) t += Wj[k] * d[k]; o[j] = t; } return o; });
      D = g.map((gg, s) => gg.map((v, j) => v * a.d(nets_[l][s][j])));
      out[l] = norm(D);
    }
    return out.map((v) => Math.log10(Math.max(v / out[LL], 1e-30)));
  }
  function compute() {
    const r = rng(seed);
    curves = {};
    for (const [k, a] of Object.entries(ACT)) {
      const acc = new Array(L.get() + 1).fill(0);
      for (let t = 0; t < nets; t++) { const c = run(a, r); for (let l = 1; l <= L.get(); l++) acc[l] += c[l] / nets; }
      curves[k] = acc;
    }
    draw();
  }
  function draw() {
    const LL = L.get();
    plot.setLimits([1, LL], [-14, 2]);
    plot.clear().axes();
    plot.line([[1, 0], [LL, 0]], { color: C.gray, width: 1, dash: [4, 4] });
    for (const [k, a] of Object.entries(ACT)) {
      const pts = [];
      for (let l = 1; l <= LL; l++) pts.push([l, Math.max(-14, Math.min(2, curves[k][l]))]);
      plot.line(pts, { color: a.color, width: 2.5 });
      for (const p of pts) plot.point(p[0], p[1], { color: a.color, r: 2.5 });
    }
    // ratio at layer 1, listed in the empty lower right corner
    Object.entries(ACT).forEach(([k, a], i) => plot.tag(LL, -14 + 0.3 + (2 - i) * 1.1, `layer 1, ${k}: ${(10 ** curves[k][1]).toExponential(1)}`, { color: a.color, align: 'right', baseline: 'bottom', size: 10 }));
    fac.update(Object.entries(ACT).map(([k, a]) => ({ label: k, value: 10 ** (curves[k][1] / (LL - 1)), color: a.color })));
    const top = fac.plot.ylim[1];
    if (top > 1) {
      fac.plot.line([[0, 1], [3, 1]], { color: C.black, width: 1, dash: [4, 3] });
      // write the values again on white boxes so that the dashed line does not run through them
      Object.keys(ACT).forEach((k, i) => { const v = 10 ** (curves[k][1] / (LL - 1)); fac.plot.tag(i + 0.5, Math.min(v, top * 0.97) + top * 0.02, '×' + fmt(v, 2), { align: 'center', baseline: 'bottom', size: 12 }); });
    }
    ui.readout.textContent = '';
  }
  button(ui.controls, 'New random networks', () => { seed++; compute(); });
  compute();
}
