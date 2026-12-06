// Adaptive segmentation of a synthetic 2-D image (checkerboard of two tissues under a smooth bias field)
// (slides: "Introduction (cont.)" synthetic example (a)-(d), "Results", "EM-Algorithm", Geek Breaks "Markov random fields").
// E-step: W_iG ∝ p(G) exp(lambda n_iG) N(Y_i; mu_G + beta_i, psi) (mean-field MRF, lambda = 0: Wells);
// M-step: beta = [F R] / [F psi^-1] with a separable Gaussian low-pass F.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, checkbox, select, rng, fmt, trace } = PR;
  const ui = layout(el, {
    title: 'EM segmentation of an image with a bias field',
    caption: 'Left: the image (log intensities Y, or the corrected Y − β̂). Middle: the segmentation argmax_Γ W_iΓ ' +
      '(blue tissue 1, orange tissue 2), red pixels are errors. Right: the estimated bias field β̂ (blue negative, orange positive). ' +
      'Below: the wrong pixels (%) and the mean bias error mean|β̂ − β| after every EM iteration. ' +
      'Iteration 0 is plain ML segmentation. The MRF strength λ lets the 4 neighbours vote (mean field).',
  });
  const N = 40, PX = 5, sz = N * PX + 12;
  const mk = () => new Plot(ui.stage, { width: sz, height: sz, xlim: [0, N], ylim: [0, N], margin: 6 });
  const pImg = mk(), pSeg = mk(), pBias = mk();
  const tErr = trace(ui.stage, { width: 320, height: 170, xlabel: 'iteration', ylabel: 'wrong pixels (%)' });
  const tBias = trace(ui.stage, { width: 320, height: 170, xlabel: 'iteration', ylabel: 'mean |β̂ − β|' });
  const MU = [0, 0.4], PSI = 0.06 ** 2;
  const truthLab = (x, y) => ((Math.floor(x / 10) + Math.floor(y / 10)) % 2);
  const sa = slider(ui.controls, 'bias amplitude', { min: 0, max: 0.5, step: 0.01, value: 0.3 }, reset);
  const sn = slider(ui.controls, 'noise std', { min: 0.01, max: 0.15, step: 0.005, value: 0.06 }, reset);
  const sf = slider(ui.controls, 'filter width σ_F', { min: 1, max: 15, step: 0.5, value: 5 }, () => {});
  const sl = slider(ui.controls, 'MRF strength λ', { min: 0, max: 3, step: 0.1, value: 0 }, () => {});
  const est = checkbox(ui.controls, 'estimate the bias', true, reset);
  const view = select(ui.controls, 'left image', [['y', 'observed Y'], ['c', 'corrected Y − β̂']], 'y', draw);
  let seed = 1, Y, B, beta, W, it, errs, maes;
  const idx = (x, y) => y * N + x;
  function eStep() {
    const lam = sl.get(), Wold = W;
    W = new Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const i = idx(x, y), a = [0, 1].map((k) => -((Y[i] - MU[k] - beta[i]) ** 2) / (2 * PSI));
      if (lam > 0 && Wold) for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const u = x + dx, v = y + dy;
        if (u >= 0 && u < N && v >= 0 && v < N) { const w = Wold[idx(u, v)]; a[0] += lam * w[0]; a[1] += lam * w[1]; }
      }
      const M = Math.max(a[0], a[1]), e0 = Math.exp(a[0] - M), e1 = Math.exp(a[1] - M);
      W[i] = [e0 / (e0 + e1), e1 / (e0 + e1)];
    }
    let c = 0; for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if ((W[idx(x, y)][1] > 0.5 ? 1 : 0) !== truthLab(x, y)) c++;
    errs.push(c);
    let mae = 0; for (let i = 0; i < N * N; i++) mae += Math.abs(beta[i] - B[i]);
    maes.push(mae / (N * N));
  }
  function blur(img, sig) {   // separable Gaussian, truncated at 3 sigma (normalization cancels in the ratio)
    const r = Math.ceil(3 * sig), k = Array.from({ length: 2 * r + 1 }, (_, j) => Math.exp(-((j - r) ** 2) / (2 * sig * sig)));
    const tmp = new Float64Array(N * N), out = new Float64Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let s = 0; for (let j = -r; j <= r; j++) { const u = x + j; if (u >= 0 && u < N) s += k[j + r] * img[idx(u, y)]; } tmp[idx(x, y)] = s; }
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let s = 0; for (let j = -r; j <= r; j++) { const v = y + j; if (v >= 0 && v < N) s += k[j + r] * tmp[idx(x, v)]; } out[idx(x, y)] = s; }
    return out;
  }
  function mStep() {
    if (!est.get()) return;
    const R = W.map((w, i) => (w[0] * (Y[i] - MU[0]) + w[1] * (Y[i] - MU[1])) / PSI), P = W.map(() => 1 / PSI);
    const fR = blur(R, sf.get()), fP = blur(P, sf.get());
    beta = Array.from(fR, (v, i) => v / fP[i]);
  }
  function reset() {
    const r = rng(seed), A = sa.get();
    B = []; Y = [];
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const b = A * (0.8 * (x / (N - 1) - 0.5) * 2 * Math.cos(0.8 * (y / (N - 1) - 0.4)) + 0.4 * Math.sin(Math.PI * y / (N - 1)) - 0.2);
      B.push(b); Y.push(MU[truthLab(x, y)] + b + sn.get() * r.normal());
    }
    beta = new Array(N * N).fill(0); W = null; it = 0; errs = []; maes = [];
    eStep(); draw();
  }
  function step() {
    mStep(); eStep(); it++; draw();
    const k = errs.length;
    return it < 40 && !(k > 3 && errs[k - 1] === errs[k - 2] && errs[k - 2] === errs[k - 3]);
  }
  const gray = (v) => { const g = Math.round(255 * Math.max(0, Math.min(1, (v + 0.5) / 1.4))); return `rgb(${g},${g},${g})`; };
  const div = (v) => { const t = Math.max(-1, Math.min(1, v / 0.5)), a = Math.abs(t); const c = t < 0 ? [0, 47, 108] : [232, 119, 34]; return `rgb(${c.map((q) => Math.round(255 + (q - 255) * a)).join(',')})`; };
  function paint(plot, col) {
    plot.clear(); const c = plot.ctx;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { c.fillStyle = col(x, y, idx(x, y)); c.fillRect(plot.X(x), plot.Y(y + 1), PX + 0.5, PX + 0.5); }
  }
  function draw() {
    const corr = view.get() === 'c';
    paint(pImg, (x, y, i) => gray(Y[i] - (corr ? beta[i] : 0)));
    paint(pSeg, (x, y, i) => { const l = W[i][1] > 0.5 ? 1 : 0; return l !== truthLab(x, y) ? C.red : CLASS[l]; });
    paint(pBias, (x, y, i) => div(beta[i]));
    const pct = errs.map((e) => 100 * e / (N * N)), xl = [0, Math.max(8, it)], mae = maes[maes.length - 1];
    tErr.update([{ values: pct, color: C.red }], { mark: it, xlim: xl, ylim: [0, Math.max(2, ...pct) * 1.3] });
    tErr.plot.tag(xl[1], tErr.plot.ylim[1], `${fmt(pct[pct.length - 1], 3)} %`, { align: 'right', baseline: 'top', size: 10, color: C.red });
    tBias.update([{ values: maes, color: C.orange }], { mark: it, xlim: xl, ylim: [0, Math.max(0.05, ...maes) * 1.3] });
    tBias.plot.tag(xl[1], tBias.plot.ylim[1], fmt(mae, 3), { align: 'right', baseline: 'top', size: 10, color: C.orange });
    ui.readout.textContent = `iteration ${it}: ${errs[errs.length - 1]} wrong pixels of ${N * N}`;
  }
  const anim = PR.animator(step, 400);
  button(ui.controls, 'EM iteration', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  button(ui.controls, 'New noise', () => { anim.stop(); seed++; reset(); });
  reset();
}
