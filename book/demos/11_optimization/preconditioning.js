// Preconditioning = gradient descent after whitening (slides "L_P-Norm (cont.)", "Preconditioning in Pictures",
// "Preconditioning Is Not Free"). f(x) = 1/2 x^T P x, P = [[3, 1], [1, 1]], x = (1, -1)^T.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, la, bars } = PR;
  const ui = layout(el, {
    title: 'Steepest descent in the L_P norm = gradient descent in whitened coordinates',
    caption: 'Left: x-space with the level sets of f(x) = ½xᵀHx (H: the Hessian). Right: the whitened space x′ = P^½x. Drag x in ' +
      'either plot. Blue: the gradient step −t∇f; orange: the preconditioned step −tP⁻¹∇f, which is the gradient step −t∇f′ of ' +
      'the right plot mapped back. With P = H the level sets on the right are circles and t = 1 reaches the minimum. ' +
      'Bottom: f before and after the two steps, and the condition number κ before and after whitening.',
  });
  const left = new Plot(ui.stage, { width: 340, height: 280, xlim: [-2, 2], ylim: [-2, 2], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const right = new Plot(ui.stage, { width: 340, height: 280, xlim: [-2, 2], ylim: [-2, 2], equal: true, xlabel: 'x′₁', ylabel: 'x′₂' });
  const fB = bars(ui.stage, { width: 340, height: 170, ylabel: 'f' });
  const kB = bars(ui.stage, { width: 340, height: 170, ylabel: 'condition number κ' });
  const Hs = { slide: [[3, 1], [1, 1]], valley: [[1, 0], [0, 10]], rot: [[5.5, 4.5], [4.5, 5.5]] };
  const hs = select(ui.controls, 'Hessian H', [['slide', '[[3, 1], [1, 1]] (slide)'], ['valley', 'diag(1, 10)'], ['rot', '[[5.5, 4.5], [4.5, 5.5]]']], 'slide', draw); hs.set('slide');
  const ps = select(ui.controls, 'preconditioner P', [['H', 'P = H'], ['diag', 'P = diag(H)'], ['I', 'P = I (plain gradient)']], 'H', draw); ps.set('H');
  const t = slider(ui.controls, 'step t', { min: 0, max: 1.5, step: 0.05, value: 1 }, draw);
  let x = [1, -1];
  const sqrtm = (P, p) => { const { values, vectors } = la.eigSym(P); const M = [[0, 0], [0, 0]]; values.forEach((v, i) => { const s = Math.pow(v, p); for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) M[a][b] += s * vectors[i][a] * vectors[i][b]; }); return M; };
  const getP = () => { const H = Hs[hs.get()]; return { H, P: ps.get() === 'H' ? H : ps.get() === 'diag' ? [[H[0][0], 0], [0, H[1][1]]] : [[1, 0], [0, 1]] }; };
  left.draggable(() => x, (a, b) => { x = [a, b]; draw(); });
  right.draggable(() => la.matvec(sqrtm(getP().P, 0.5), x), (a, b) => { x = la.matvec(sqrtm(getP().P, -0.5), [a, b]); draw(); });
  function draw() {
    const { H, P } = getP(), S = sqrtm(P, 0.5), Si = sqrtm(P, -0.5), tt = t.get();
    const f = (p) => 0.5 * la.dot(p, la.matvec(H, p));
    const g = la.matvec(H, x), pg = la.solve(P, g);
    const xg = la.sub(x, la.scale(g, tt)), xp = la.sub(x, la.scale(pg, tt));
    left.clear().axes({ origin: true, grid: false });
    for (const c of [0.25, 0.5, 1, 2, 3]) left.ellipse([0, 0], la.inv(H), Math.sqrt(2 * c), { color: C.lightgray, width: 1 });
    left.point(0, 0, { color: C.green, r: 5 });
    left.arrow(x, xg, { color: C.base, label: '−t∇f' });
    left.arrow(x, xp, { color: C.orange, label: '−tP⁻¹∇f' });
    left.point(x[0], x[1], { color: C.black, r: 5, label: 'x' });
    // whitened space: f'(x') = f(P^-1/2 x'), Hessian P^-1/2 H P^-1/2
    const H2 = la.matmul(la.matmul(Si, H), Si), x2 = la.matvec(S, x), g2 = la.matvec(H2, x2);
    right.clear().axes({ origin: true, grid: false });
    for (const c of [0.25, 0.5, 1, 2, 3]) right.ellipse([0, 0], la.inv(H2), Math.sqrt(2 * c), { color: C.lightgray, width: 1 });
    right.point(0, 0, { color: C.green, r: 5 });
    right.arrow(x2, la.sub(x2, la.scale(g2, tt)), { color: C.orange, label: '−t∇f′' });
    right.point(x2[0], x2[1], { color: C.black, r: 5, label: 'x′' });
    const ev = la.eigSym(H2).values, ev0 = la.eigSym(H).values;
    fB.update([{ label: 'at x', value: f(x), color: C.gray }, { label: 'gradient step', value: f(xg), color: C.base },
      { label: 'preconditioned', value: f(xp), color: C.orange, highlight: true }]);
    kB.update([{ label: 'before (H)', value: ev0[0] / ev0[1], color: C.gray }, { label: 'after whitening', value: ev[0] / ev[1], color: C.orange, highlight: true }]);
    ui.readout.textContent = `∇f = (${fmt(g[0])}, ${fmt(g[1])}),  P⁻¹∇f = (${fmt(pg[0])}, ${fmt(pg[1])})`;
  }
  draw();
}
