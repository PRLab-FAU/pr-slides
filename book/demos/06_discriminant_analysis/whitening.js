// Whitening step by step (slides "Feature Transform (cont.)": whitening intuition phi(x) = D^(-1/2) U^T x,
// rotate, then scale; Geek Break "The SVD (3/4)": d_jj is the variance along u_j). Sigma is estimated from the sample.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, la, fmt } = PR;
  const ui = layout(el, {
    title: 'Whitening: rotate with Uᵀ, then scale with D^(−1/2)',
    caption: 'Gray dots: 150 samples of one class; blue ellipse: 1σ contour of their sample covariance at the current ' +
      'stage; arrows: principal axes √dⱼ uⱼ from the sample mean (black cross). Step through the stages: after Uᵀ the ' +
      'ellipse is axis-aligned (covariance D), after D^(−1/2) it is the unit circle (covariance I).',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 360, xlim: [-4.2, 4.2], ylim: [-3.6, 3.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const sa = slider(ui.controls, 'σ long', { min: 0.3, max: 2.5, step: 0.05, value: 1.6 }, draw);
  const sb = slider(ui.controls, 'σ short', { min: 0.2, max: 1.5, step: 0.05, value: 0.5 }, draw);
  const th = slider(ui.controls, 'angle', { min: 0, max: 180, step: 1, value: 30, format: (v) => v + '°' }, draw);
  const NAMES = ['x', 'Uᵀx (rotate)', 'D^(−1/2) Uᵀx (scale)'];
  const stage = select(ui.controls, 'stage', NAMES.map((n, i) => [String(i), n]), '0', draw);
  button(ui.controls, 'Next step', () => { stage.set(String((+stage.get() + 1) % 3)); draw(); });
  const g = rng(17), Z = Array.from({ length: 150 }, () => [g.normal(), g.normal()]), MU = [1, 0.5];
  const m2 = (M) => `[${fmt(M[0][0], 3)}, ${fmt(M[0][1], 3)}; ${fmt(M[1][0], 3)}, ${fmt(M[1][1], 3)}]`;
  function draw() {
    const t = th.get() * Math.PI / 180, a = sa.get(), b = sb.get(), c = Math.cos(t), s = Math.sin(t);
    const X = Z.map(([z1, z2]) => [MU[0] + c * a * z1 - s * b * z2, MU[1] + s * a * z1 + c * b * z2]);
    const S = la.cov(X), { values: dv, vectors: U } = la.eigSym(S);          // U[j] = u_j
    const k = +stage.get();
    const T = (x) => {
      if (k === 0) return x;
      const r = [la.dot(U[0], x), la.dot(U[1], x)];
      return k === 1 ? r : [r[0] / Math.sqrt(dv[0]), r[1] / Math.sqrt(dv[1])];
    };
    const Y = X.map(T), m = la.mean(Y), SY = la.cov(Y, m), E = la.eigSym(SY);
    plot.clear(); plot.axes({ origin: true, grid: false });
    Y.forEach((p) => plot.point(p[0], p[1], { color: C.gray, r: 2.5 }));
    plot.ellipse(m, SY, 1, { color: C.base, width: 2.5 });
    plot.ellipse(m, SY, 2, { color: C.base, width: 1.2, dash: [5, 4] });
    E.vectors.forEach((u, j) => plot.arrow(m, [m[0] + Math.sqrt(E.values[j]) * u[0], m[1] + Math.sqrt(E.values[j]) * u[1]], { color: j ? C.orange : C.blue, width: 2 }));
    plot.point(m[0], m[1], { color: C.black, shape: '+', r: 7 });
    plot.text(plot.xlim[0] + 0.15, plot.ylim[1] - 0.3, NAMES[k], { size: 13 });
    ui.readout.innerHTML = `sample covariance at this stage: ${m2(SY)}<br>` +
      `Σ̂ = U D Uᵀ with d₁₁ = ${fmt(dv[0])}, d₂₂ = ${fmt(dv[1])};  det Σ̂ = d₁₁·d₂₂ = ${fmt(dv[0] * dv[1])};  ` +
      `u₁ = (${fmt(U[0][0])}, ${fmt(U[0][1])})`;
  }
  draw();
}
